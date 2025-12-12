"""
Federated Learning with Proximal Term and Personalization (FedProx+Personalized) for SIAT Model

This script implements FedProx with personalized layers - combining the best of both approaches:

1. FedProx Benefits:
   - Proximal regularization term for handling non-IID data
   - Better convergence on heterogeneous data distributions
   - Faster than standard FedAvg

2. Personalization Benefits:
   - Client-specific personalization layers for local adaptation
   - Personal layers NOT sent to server (privacy-preserving)
   - Better performance on each client's unique data distribution

Combined Algorithm:
- Shared Backbone: Aggregated on server (with proximal regularization during training)
- Personal Layer: Kept locally on each client (trained but not shared)
- Local Loss: MSE + Proximal Term + Personal Layer Training
- Server Aggregation: Only shared backbone parameters

This allows handling both non-IID data (via FedProx) AND client-specific variations
(via personalization layers).
"""

import os
import sys
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import OrderedDict
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
import json
from typing import Dict, List, Tuple
from datetime import datetime

# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import personalized SIAT model and related components
from src.models.light_siat_personalized import SIATPersonalized
from src.data.dataset import TrajectoryDataset, collate_fn


def ade_fde(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    """Calculate Average Displacement Error (ADE) and Final Displacement Error (FDE)."""
    diff = pred - target
    dist = torch.norm(diff, dim=-1)
    ade = torch.mean(dist).item()
    fde = torch.mean(dist[:, -1]).item()
    return ade, fde


def compute_proximal_term(model: nn.Module, 
                         global_model: nn.Module, 
                         mu: float,
                         exclude_personalization: bool = True) -> torch.Tensor:
    """
    Compute the proximal regularization term.
    
    Args:
        model: Local model
        global_model: Global model
        mu: Proximal coefficient (regularization strength)
        exclude_personalization: If True, don't include personalization layer in proximal term
        
    Returns:
        Scalar tensor representing the proximal term
    """
    proximal_term = torch.tensor(0.0, device=next(model.parameters()).device)
    
    for (local_name, local_param), (global_name, global_param) in zip(
        model.named_parameters(), global_model.named_parameters()
    ):
        # Skip personalization layer if requested
        if exclude_personalization and 'personalization' in local_name:
            continue
        
        proximal_term += torch.sum((local_param - global_param) ** 2)
    
    return (mu / 2.0) * proximal_term


def train_one_epoch_fedprox_personalized(model: nn.Module, 
                                        global_model: nn.Module,
                                        optimizer, 
                                        loader: DataLoader, 
                                        device: torch.device, 
                                        mu: float = 0.01,
                                        clip: float = 1.0,
                                        freeze_backbone: bool = False) -> float:
    """
    Train the model for one epoch with FedProx + Personalization.
    
    Args:
        model: Local model with personalization layer
        global_model: Global model (for proximal term)
        optimizer: Optimizer for training
        loader: Training data loader
        device: Device to run training on
        mu: Proximal coefficient (regularization strength)
        clip: Gradient clipping value
        freeze_backbone: If True, only train personalization layer
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc="Training", leave=False, ncols=80, dynamic_ncols=True)
    
    for batch in pbar:
        obs = batch['obs'].to(device)
        fut = batch['fut'].to(device)
        window = batch['window'].to(device)
        agent_mask = batch['agent_mask'].to(device)

        optimizer.zero_grad()
        
        # Forward pass with personalization enabled
        pred = model(obs, window, agent_mask, use_personalization=True)
        
        # Main loss (trajectory prediction)
        loss = F.mse_loss(pred, fut)
        
        # Add proximal regularization term (only for shared backbone, not personalization)
        proximal_loss = compute_proximal_term(model, global_model, mu, 
                                             exclude_personalization=True)
        
        total_loss_batch = loss + proximal_loss
        total_loss_batch.backward()
        
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            
        optimizer.step()
        
        batch_loss = total_loss_batch.item()
        total_loss += batch_loss * obs.size(0)
        pbar.set_postfix({'loss': f'{batch_loss:.6f}'})
        
    return total_loss / len(loader.dataset)


def evaluate_model(model: nn.Module, 
                  loader: DataLoader, 
                  device: torch.device,
                  use_personalization: bool = True) -> Tuple[float, float]:
    """Evaluate the model on validation/test data."""
    model.eval()
    total_ade = 0.0
    total_fde = 0.0
    
    pbar = tqdm(loader, desc="Evaluating", leave=False, ncols=80, dynamic_ncols=True)
    
    with torch.no_grad():
        for batch in pbar:
            obs = batch['obs'].to(device)
            fut = batch['fut'].to(device)
            window = batch['window'].to(device)
            agent_mask = batch['agent_mask'].to(device)
            
            pred = model(obs, window, agent_mask, use_personalization=use_personalization)
            ade, fde = ade_fde(pred, fut)
            total_ade += ade * obs.size(0)
            total_fde += fde * obs.size(0)
            pbar.set_postfix({'ADE': f'{ade:.4f}', 'FDE': f'{fde:.4f}'})
            
    n = len(loader.dataset)
    return total_ade / n, total_fde / n


class ModelConfig:
    """Configuration for Personalized SIAT model architecture."""
    def __init__(self):
        self.obs_len = 8
        self.pred_len = 12
        self.in_size = 2
        self.embed_size = 32
        self.enc_layers = 1  
        self.dec_layers = 1  
        self.nhead = 4
        self.gcn_hidden = 32
        self.gcn_layers = 1
        self.dropout = 0.1
        self.personalization_hidden = 32


class TrainingConfig:
    """Configuration for training parameters."""
    def __init__(self):
        self.epochs = 50
        self.batch_size = 32
        self.learning_rate = 0.001
        self.weight_decay = 0.0
        self.grad_clip = 1.0
        self.device = 'cuda'


class DataConfig:
    """Configuration for data loading and preprocessing."""
    def __init__(self):
        self.data_dir = './data_npz'
        self.obs_len = 8
        self.pred_len = 12


class FedProxConfig:
    """Configuration for FedProx specific parameters."""
    def __init__(self):
        self.mu = 0.01  # Proximal coefficient


class Config:
    """Main configuration class combining all config components."""
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.fedprox = FedProxConfig()


class FederatedServerProxPersonalized:
    """
    Federated Learning Server with FedProx + Personalization.
    Aggregates ONLY shared backbone parameters (personalization layers stay local).
    """
    
    def __init__(self, model_config):
        """Initialize the server with a global model."""
        self.model_config = model_config
        self.global_model = SIATPersonalized(
            obs_len=model_config.obs_len,
            pred_len=model_config.pred_len,
            in_size=model_config.in_size,
            embed_size=model_config.embed_size,
            enc_layers=model_config.enc_layers,
            dec_layers=model_config.dec_layers,
            nhead=model_config.nhead,
            gcn_hidden=model_config.gcn_hidden,
            gcn_layers=model_config.gcn_layers,
            dropout=model_config.dropout,
            personalization_hidden=model_config.personalization_hidden
        )
        self.client_models = {}
        self.aggregation_weights = {}
        
    def initialize_clients(self, client_names: List[str]):
        """Initialize client models with the global model parameters."""
        for client_name in client_names:
            client_model = SIATPersonalized(
                obs_len=self.model_config.obs_len,
                pred_len=self.model_config.pred_len,
                in_size=self.model_config.in_size,
                embed_size=self.model_config.embed_size,
                enc_layers=self.model_config.enc_layers,
                dec_layers=self.model_config.dec_layers,
                nhead=self.model_config.nhead,
                gcn_hidden=self.model_config.gcn_hidden,
                gcn_layers=self.model_config.gcn_layers,
                dropout=self.model_config.dropout,
                personalization_hidden=self.model_config.personalization_hidden
            )
            client_model.load_state_dict(self.global_model.state_dict())
            self.client_models[client_name] = client_model
            
    def distribute_model(self, client_name: str) -> nn.Module:
        """Send the global model to a specific client."""
        client_model = self.client_models[client_name]
        # Update only shared backbone, preserve personal layer
        shared_dict = self.global_model.state_dict()
        client_model.load_state_dict(shared_dict, strict=False)
        return client_model
    
    def aggregate_models(self, client_updates: Dict[str, nn.Module], client_data_sizes: Dict[str, int]):
        """
        Aggregate ONLY the shared backbone parameters from clients.
        Personal layer parameters are ignored (never sent to server).
        
        Args:
            client_updates: Dict mapping client names to their updated models
            client_data_sizes: Dict mapping client names to their dataset sizes
        """
        # Calculate weights based on data sizes
        total_data = sum(client_data_sizes.values())
        weights = {client: size / total_data for client, size in client_data_sizes.items()}
        
        # Get global model state dict
        global_dict = self.global_model.state_dict()
        
        # Initialize aggregated parameters (only for shared backbone)
        for key in global_dict.keys():
            if 'personalization' not in key:
                global_dict[key] = torch.zeros_like(global_dict[key])
        
        # Weighted aggregation - ONLY shared parameters
        for client_name, model in client_updates.items():
            client_dict = model.state_dict()
            weight = weights[client_name]
            
            for key in global_dict.keys():
                if 'personalization' not in key:  # Only aggregate shared parameters
                    global_dict[key] += weight * client_dict[key]
        
        # Update global model (preserving personal layer structure)
        self.global_model.load_state_dict(global_dict, strict=False)
        
        # Store weights for logging
        self.aggregation_weights = weights
        
    def get_global_model(self) -> nn.Module:
        """Return the current global model."""
        return self.global_model


class FederatedClientProxPersonalized:
    """
    Federated Learning Client with FedProx + Personalization.
    
    Training Strategy:
    1. Receive global model with shared backbone
    2. Train BOTH shared backbone and personal layer on local data
    3. During training: loss = MSE + proximal_term (shared backbone only)
    4. Send back ONLY shared backbone parameters to server
    5. Keep personal layer frozen locally
    """
    
    def __init__(self, client_name: str, train_files: List[str], val_files: List[str], 
                 config: Config, device: torch.device):
        """Initialize a federated client."""
        self.name = client_name
        self.device = device
        self.config = config
        
        # Create datasets
        self.train_dataset = TrajectoryDataset(
            train_files, 
            obs_len=config.data.obs_len, 
            pred_len=config.data.pred_len
        )
        self.val_dataset = TrajectoryDataset(
            val_files, 
            obs_len=config.data.obs_len, 
            pred_len=config.data.pred_len
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            collate_fn=collate_fn
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )
        
        self.local_model = None
        self.global_model_ref = None
        
    def receive_model(self, global_model: nn.Module):
        """Receive the global model from server."""
        self.local_model = copy.deepcopy(global_model)
        self.local_model.to(self.device)
        
        # Store reference for proximal term
        self.global_model_ref = copy.deepcopy(global_model)
        self.global_model_ref.to(self.device)
        
    def local_train(self, local_epochs: int = 1, 
                   freeze_personalization: bool = False) -> Tuple[nn.Module, Dict]:
        """
        Train the local model with FedProx + Personalization.
        
        Args:
            local_epochs: Number of local training epochs
            freeze_personalization: If True, only train shared backbone in early rounds
            
        Returns:
            Tuple of (updated_model, training_stats)
        """
        if self.local_model is None or self.global_model_ref is None:
            raise ValueError("Client must receive global model before training")
        
        # Setup optimizer for all parameters (backbone + personalization)
        optimizer = torch.optim.Adam(
            self.local_model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Optional: freeze personalization in early rounds for stability
        if freeze_personalization:
            self.local_model.freeze_personalization()
        else:
            self.local_model.unfreeze_personalization()
        
        # Training loop with FedProx + personalization
        train_losses = []
        for epoch in range(local_epochs):
            loss = train_one_epoch_fedprox_personalized(
                self.local_model, 
                self.global_model_ref,
                optimizer, 
                self.train_loader, 
                self.device, 
                mu=self.config.fedprox.mu,
                clip=self.config.training.grad_clip
            )
            train_losses.append(loss)
        
        # Validation with personalization
        val_ade, val_fde = evaluate_model(
            self.local_model, 
            self.val_loader, 
            self.device,
            use_personalization=True
        )
        
        # Validation without personalization (shared backbone only)
        val_ade_shared, val_fde_shared = evaluate_model(
            self.local_model, 
            self.val_loader, 
            self.device,
            use_personalization=False
        )
        
        stats = {
            'train_losses': train_losses,
            'val_ade': val_ade,
            'val_fde': val_fde,
            'val_ade_shared': val_ade_shared,
            'val_fde_shared': val_fde_shared,
            'data_size': len(self.train_dataset),
            'mu': self.config.fedprox.mu
        }
        
        return self.local_model, stats
    
    def get_data_size(self) -> int:
        """Return the size of training dataset."""
        return len(self.train_dataset)


def setup_clients(data_dir: str, config: Config, device: torch.device) -> Dict[str, FederatedClientProxPersonalized]:
    """Setup federated clients for each dataset."""
    client_datasets = {
        'eth': {
            'train': ['eth_train.npz'],
            'val': ['eth_val.npz']
        },
        'hotel': {
            'train': ['hotel_train.npz'],
            'val': ['hotel_val.npz']
        },
        'univ': {
            'train': ['univ_train.npz'],
            'val': ['univ_val.npz']
        },
        'zara1': {
            'train': ['zara1_train.npz'],
            'val': ['zara1_val.npz']
        },
        'zara2': {
            'train': ['zara2_train.npz'],
            'val': ['zara2_val.npz']
        }
    }
    
    clients = {}
    for client_name, files in client_datasets.items():
        train_files = [os.path.join(data_dir, f) for f in files['train']]
        val_files = [os.path.join(data_dir, f) for f in files['val']]
        
        train_files = [f for f in train_files if os.path.exists(f)]
        val_files = [f for f in val_files if os.path.exists(f)]
        
        if train_files:
            clients[client_name] = FederatedClientProxPersonalized(client_name, train_files, val_files, config, device)
            print(f"Client '{client_name}': {len(train_files)} train files, {len(val_files)} val files")
        
    return clients


def federated_learning_fedprox_personalized(clients: Dict[str, FederatedClientProxPersonalized], 
                                            server: FederatedServerProxPersonalized,
                                            global_rounds: int,
                                            local_epochs: int,
                                            save_dir: str) -> Dict:
    """
    Main federated learning loop with FedProx + Personalization.
    
    Combines:
    - FedProx: Proximal term for handling non-IID data
    - Personalization: Client-specific layers for local adaptation
    """
    history = {
        'global_rounds': [],
        'clients': {name: {
            'train_losses': [], 
            'val_ade': [],
            'val_fde': [],
            'val_ade_shared': [],
            'val_fde_shared': []
        } for name in clients.keys()},
        'aggregation_weights': [],
        'algorithm': 'FedProx+Personalized'
    }
    
    # Initialize clients with global model
    server.initialize_clients(list(clients.keys()))
    
    print(f"Starting Federated Learning with FedProx + Personalization")
    print(f"Clients: {len(clients)}, Global rounds: {global_rounds}, Local epochs: {local_epochs}")
    print(f"Proximal coefficient (mu): {clients[list(clients.keys())[0]].config.fedprox.mu}")
    
    # Create log file
    log_file = os.path.join(save_dir, 'logs', 'training_log_fedprox_personalized.txt')
    with open(log_file, 'w') as f:
        f.write(f"FEDERATED LEARNING WITH FEDPROX + PERSONALIZATION - TRAINING LOG\n")
        f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Clients: {list(clients.keys())}\n")
        f.write(f"Global rounds: {global_rounds}, Local epochs: {local_epochs}\n")
        f.write(f"Algorithm: FedProx + Personalization\n")
        f.write("=" * 80 + "\n\n")
    
    for round_num in range(global_rounds):
        print(f"\n=== Global Round {round_num + 1}/{global_rounds} ===")
        
        client_updates = {}
        client_data_sizes = {}
        round_stats = {}
        
        # Freeze personalization in early rounds for stability
        freeze_personal = (round_num < 2)
        
        with open(log_file, 'a') as f:
            f.write(f"ROUND {round_num + 1}/{global_rounds}\n")
            f.write(f"Personalization frozen: {freeze_personal}\n")
            f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 40 + "\n")
        
        # Train each client
        for client_name, client in clients.items():
            print(f"\n  Training client: {client_name}")
            
            # Send global model to client
            client.receive_model(server.get_global_model())
            
            # Local training with FedProx + Personalization
            updated_model, stats = client.local_train(
                local_epochs, 
                freeze_personalization=freeze_personal
            )
            
            # Collect updates (only shared backbone will be aggregated)
            client_updates[client_name] = updated_model
            client_data_sizes[client_name] = stats['data_size']
            round_stats[client_name] = stats
            
            print(f"    Train loss: {stats['train_losses'][-1]:.6f}")
            print(f"    Val ADE (with personalization): {stats['val_ade']:.4f}")
            print(f"    Val ADE (shared only): {stats['val_ade_shared']:.4f}")
            print(f"    Data size: {stats['data_size']}")
            
            # Update history
            history['clients'][client_name]['train_losses'].append(stats['train_losses'][-1])
            history['clients'][client_name]['val_ade'].append(stats['val_ade'])
            history['clients'][client_name]['val_fde'].append(stats['val_fde'])
            history['clients'][client_name]['val_ade_shared'].append(stats['val_ade_shared'])
            history['clients'][client_name]['val_fde_shared'].append(stats['val_fde_shared'])
            
            # Log to file
            with open(log_file, 'a') as f:
                f.write(f"Client {client_name}:\n")
                f.write(f"  Train Loss: {stats['train_losses'][-1]:.6f}\n")
                f.write(f"  Val ADE (personalized): {stats['val_ade']:.4f}\n")
                f.write(f"  Val ADE (shared only): {stats['val_ade_shared']:.4f}\n")
                f.write(f"  Val FDE (personalized): {stats['val_fde']:.4f}\n")
                f.write(f"  Proximal coefficient (mu): {stats['mu']}\n")
                f.write(f"  Data Size: {stats['data_size']}\n\n")
            
            # Save individual client model
            if (round_num + 1) % 10 == 0:
                client_model_path = os.path.join(save_dir, 'client_models', 
                                               f'{client_name}_round_{round_num + 1}.pth')
                torch.save({
                    'round': round_num + 1,
                    'client': client_name,
                    'model_state_dict': updated_model.state_dict(),
                    'stats': stats
                }, client_model_path)
        
        # Server aggregation (only shared backbone)
        print(f"\n  Aggregating models (shared backbone only)...")
        server.aggregate_models(client_updates, client_data_sizes)
        
        weights = server.aggregation_weights
        print("  Aggregation weights:")
        for client_name, weight in weights.items():
            print(f"    {client_name}: {weight:.4f}")
        
        history['global_rounds'].append(round_num + 1)
        history['aggregation_weights'].append(weights.copy())
        
        # Log aggregation
        with open(log_file, 'a') as f:
            f.write("Aggregation weights (shared backbone only):\n")
            for client_name, weight in weights.items():
                f.write(f"  {client_name}: {weight:.4f}\n")
            f.write(f"Round completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
        
        # Save global model checkpoint
        if (round_num + 1) % 5 == 0 or round_num == global_rounds - 1:
            checkpoint_path = os.path.join(save_dir, 'checkpoints', 
                                         f'global_model_round_{round_num + 1}.pth')
            torch.save({
                'round': round_num + 1,
                'model_state_dict': server.get_global_model().state_dict(),
                'history': history,
                'aggregation_weights': weights,
                'algorithm': 'FedProx+Personalized'
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")
    
    return history


def evaluate_global_model(server: FederatedServerProxPersonalized, clients: Dict[str, FederatedClientProxPersonalized], 
                         device: torch.device) -> Dict:
    """
    Evaluate the global model (without personalization) on all client validation sets.
    """
    global_model = server.get_global_model()
    global_model.to(device)
    
    results = {}
    overall_ade = 0.0
    overall_fde = 0.0
    total_samples = 0
    
    print("\n=== Global Model Evaluation (Shared Backbone Only) ===")
    
    for client_name, client in clients.items():
        # Evaluate without personalization to see shared backbone performance
        ade, fde = evaluate_model(global_model, client.val_loader, device, use_personalization=False)
        results[client_name] = {'ade': ade, 'fde': fde, 'samples': len(client.val_dataset)}
        
        print(f"{client_name}: ADE={ade:.4f}, FDE={fde:.4f} ({len(client.val_dataset)} samples)")
        
        overall_ade += ade * len(client.val_dataset)
        overall_fde += fde * len(client.val_dataset)
        total_samples += len(client.val_dataset)
    
    overall_ade /= total_samples
    overall_fde /= total_samples
    
    results['overall'] = {'ade': overall_ade, 'fde': overall_fde, 'samples': total_samples}
    print(f"\nOverall: ADE={overall_ade:.4f}, FDE={overall_fde:.4f} ({total_samples} total samples)")
    
    return results


def plot_fedprox_personalization_analysis(history: Dict, save_dir: str):
    """Plot comparison of personalized vs shared backbone performance with FedProx."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Compare personalized vs shared ADE
    ax = axes[0, 0]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_ade'], 
                marker='o', label=f"{client_name} (personal)", linewidth=2, markersize=4)
        ax.plot(history['global_rounds'], client_data['val_ade_shared'], 
                marker='s', label=f"{client_name} (shared)", linewidth=1, linestyle='--', markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation ADE')
    ax.set_title('ADE: Personalized vs Shared Backbone (FedProx)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Compare personalized vs shared FDE
    ax = axes[0, 1]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_fde'], 
                marker='o', label=f"{client_name} (personal)", linewidth=2, markersize=4)
        ax.plot(history['global_rounds'], client_data['val_fde_shared'], 
                marker='s', label=f"{client_name} (shared)", linewidth=1, linestyle='--', markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation FDE')
    ax.set_title('FDE: Personalized vs Shared Backbone (FedProx)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Personalization benefit (improvement from personalization)
    ax = axes[1, 0]
    for client_name, client_data in history['clients'].items():
        ade_improvement = [(shared - personal) / shared * 100 
                          for shared, personal in zip(client_data['val_ade_shared'], 
                                                     client_data['val_ade'])]
        ax.plot(history['global_rounds'], ade_improvement, 
                marker='o', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('ADE Improvement (%)')
    ax.set_title('Personalization Benefit (FedProx): ADE Reduction')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # Training loss
    ax = axes[1, 1]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['train_losses'], 
                marker='o', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss per Client (FedProx)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    curves_path = os.path.join(save_dir, 'plots', 'fedprox_personalization_analysis.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"FedProx + Personalization analysis saved to: {curves_path}")


def create_organized_results_dir(base_dir: str) -> str:
    """Create an organized results directory structure."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"federated_fedprox_personalized_{timestamp}")
    
    subdirs = [
        'checkpoints',
        'logs',
        'plots',
        'config',
        'client_models',
        'evaluation',
        'data_analysis'
    ]
    
    for subdir in subdirs:
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)
    
    print(f"Created results directory: {exp_dir}")
    return exp_dir


def main():
    parser = argparse.ArgumentParser(description='Federated Learning with FedProx + Personalization for SIAT')
    parser.add_argument('--data_dir', type=str, default='./data_npz',
                       help='Directory containing data files')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='Base directory to save results')
    parser.add_argument('--global_rounds', type=int, default=15,
                       help='Number of global communication rounds')
    parser.add_argument('--local_epochs', type=int, default=15,
                       help='Number of local epochs per round')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--mu', type=float, default=0.01,
                       help='Proximal coefficient (regularization strength)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create results directory
    exp_dir = create_organized_results_dir(args.save_dir)
    
    # Setup configuration
    config = Config()
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.data.data_dir = args.data_dir
    config.fedprox.mu = args.mu
    
    # Setup clients and server
    print("Setting up federated clients...")
    clients = setup_clients(args.data_dir, config, device)
    
    if not clients:
        print("No clients created! Check data directory and files.")
        return
    
    print(f"Created {len(clients)} clients: {list(clients.keys())}")
    
    # Initialize server
    server = FederatedServerProxPersonalized(config.model)
    
    # Run federated learning with FedProx + Personalization
    print("\nStarting federated learning with FedProx + Personalization...")
    history = federated_learning_fedprox_personalized(
        clients=clients,
        server=server, 
        global_rounds=args.global_rounds,
        local_epochs=args.local_epochs,
        save_dir=exp_dir
    )
    
    # Final evaluation
    eval_results = evaluate_global_model(server, clients, device)
    
    # Plot analysis
    plot_fedprox_personalization_analysis(history, exp_dir)
    
    # Save results
    final_results = {
        'history': history,
        'final_evaluation': eval_results,
        'algorithm': 'FedProx+Personalized',
        'hyperparameters': {
            'mu': args.mu,
            'global_rounds': args.global_rounds,
            'local_epochs': args.local_epochs,
            'learning_rate': args.lr,
            'batch_size': args.batch_size
        },
        'completed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    results_path = os.path.join(exp_dir, 'evaluation', 'final_evaluation.json')
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    # Save final global model
    final_model_path = os.path.join(exp_dir, 'checkpoints', 'final_global_model.pth')
    torch.save({
        'model_state_dict': server.get_global_model().state_dict(),
        'algorithm': 'FedProx+Personalized',
        'mu': args.mu,
        'results': eval_results,
        'global_rounds_completed': args.global_rounds
    }, final_model_path)
    
    print(f"\n{'='*60}")
    print(f"FEDERATED LEARNING WITH FEDPROX + PERSONALIZATION COMPLETED!")
    print(f"{'='*60}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Algorithm: FedProx + Personalization (mu={args.mu})")
    print(f"Final Global Model ADE (shared only): {eval_results['overall']['ade']:.4f}")
    print(f"Final Global Model FDE (shared only): {eval_results['overall']['fde']:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
