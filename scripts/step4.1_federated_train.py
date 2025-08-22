"""
Federated Learning for SIAT model - Simplified version with inline training functions.

This script implements federated learning with 5 clients corresponding to the 5 datasets:
- ETH, Hotel, Univ, Zara1, Zara2
Each client trains on their own data and the server aggregates the models.
"""

import os
import sys
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset
from collections import OrderedDict
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
import json
from typing import Dict, List, Tuple
from datetime import datetime

# Add project root to path for imports
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, project_root)

# Import SIAT model and related components
from src.models.siat import SIAT
from src.data.dataset import TrajectoryDataset, collate_fn


def ade_fde(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    """
    Calculate Average Displacement Error (ADE) and Final Displacement Error (FDE).
    
    Args:
        pred: Predicted trajectories of shape (B, pred_len, 2)
        target: Ground truth trajectories of shape (B, pred_len, 2)
        
    Returns:
        Tuple of (ADE, FDE)
    """
    # Calculate displacement errors
    diff = pred - target  # (B, pred_len, 2)
    dist = torch.norm(diff, dim=-1)  # (B, pred_len)
    
    # ADE: Average displacement error across all time steps
    ade = torch.mean(dist).item()
    
    # FDE: Final displacement error (last time step)
    fde = torch.mean(dist[:, -1]).item()
    
    return ade, fde


def train_one_epoch(model: nn.Module, 
                   optimizer, 
                   loader: DataLoader, 
                   device: torch.device, 
                   clip: float = 1.0) -> float:
    """
    Train the model for one epoch.
    
    Args:
        model: The SIAT model to train
        optimizer: Optimizer for training
        loader: Training data loader
        device: Device to run training on
        clip: Gradient clipping value
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    # Create progress bar for training batches
    pbar = tqdm(loader, desc="Training", leave=False, ncols=80, dynamic_ncols=True)
    
    for batch in pbar:
        obs = batch['obs'].to(device)               # (B, obs_len, 2)
        fut = batch['fut'].to(device)               # (B, pred_len, 2)
        
        window = batch['window'].to(device)         # (B, N, obs+pred, 2)
        agent_mask = batch['agent_mask'].to(device) # (B, N)

        optimizer.zero_grad()
        pred = model(obs, window, agent_mask)
        loss = F.mse_loss(pred, fut)
        loss.backward()
        
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            
        optimizer.step()
        batch_loss = loss.item()
        total_loss += batch_loss * obs.size(0)
        
        # Update progress bar with current loss
        pbar.set_postfix({'loss': f'{batch_loss:.6f}'})
        
    return total_loss / len(loader.dataset)


def evaluate_model(model: nn.Module, 
                  loader: DataLoader, 
                  device: torch.device) -> Tuple[float, float]:
    """
    Evaluate the model on validation/test data.
    
    Args:
        model: The SIAT model to evaluate
        loader: Evaluation data loader
        device: Device to run evaluation on
        
    Returns:
        Tuple of (ADE, FDE) metrics
    """
    model.eval()
    total_ade = 0.0
    total_fde = 0.0
    
    # Create progress bar for evaluation batches
    pbar = tqdm(loader, desc="Evaluating", leave=False, ncols=80, dynamic_ncols=True)
    
    with torch.no_grad():
        for batch in pbar:
            obs = batch['obs'].to(device)
            fut = batch['fut'].to(device)
            window = batch['window'].to(device)
            agent_mask = batch['agent_mask'].to(device)
            
            pred = model(obs, window, agent_mask)
            ade, fde = ade_fde(pred, fut)
            total_ade += ade * obs.size(0)
            total_fde += fde * obs.size(0)
            
            # Update progress bar with current metrics
            pbar.set_postfix({'ADE': f'{ade:.4f}', 'FDE': f'{fde:.4f}'})
            
    n = len(loader.dataset)
    return total_ade / n, total_fde / n


class ModelConfig:
    """Configuration for SIAT model architecture."""
    def __init__(self):
        self.obs_len = 8
        self.pred_len = 12
        self.in_size = 2
        self.embed_size = 64
        self.enc_layers = 1
        self.dec_layers = 1
        self.nhead = 4
        self.gcn_hidden = 64
        self.gcn_layers = 1
        self.dropout = 0.1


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


class Config:
    """Main configuration class combining all config components."""
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()


class FederatedServer:
    """
    Federated Learning Server that aggregates client models using FedAvg.
    """
    
    def __init__(self, model_config):
        """Initialize the server with a global model."""
        self.model_config = model_config  # Store config separately
        self.global_model = SIAT(
            obs_len=model_config.obs_len,
            pred_len=model_config.pred_len,
            in_size=model_config.in_size,
            embed_size=model_config.embed_size,
            enc_layers=model_config.enc_layers,
            dec_layers=model_config.dec_layers,
            nhead=model_config.nhead,
            gcn_hidden=model_config.gcn_hidden,
            gcn_layers=model_config.gcn_layers,
            dropout=model_config.dropout
        )
        self.client_models = {}
        self.aggregation_weights = {}
        
    def initialize_clients(self, client_names: List[str]):
        """Initialize client models with the global model parameters."""
        for client_name in client_names:
            self.client_models[client_name] = SIAT(
                obs_len=self.model_config.obs_len,
                pred_len=self.model_config.pred_len,
                in_size=self.model_config.in_size,
                embed_size=self.model_config.embed_size,
                enc_layers=self.model_config.enc_layers,
                dec_layers=self.model_config.dec_layers,
                nhead=self.model_config.nhead,
                gcn_hidden=self.model_config.gcn_hidden,
                gcn_layers=self.model_config.gcn_layers,
                dropout=self.model_config.dropout
            )
            self.client_models[client_name].load_state_dict(self.global_model.state_dict())
            
    def distribute_model(self, client_name: str) -> nn.Module:
        """Send the global model to a specific client."""
        client_model = self.client_models[client_name]
        client_model.load_state_dict(self.global_model.state_dict())
        return client_model
    
    def aggregate_models(self, client_updates: Dict[str, nn.Module], client_data_sizes: Dict[str, int]):
        """
        Aggregate client models using weighted FedAvg based on data sizes.
        
        Args:
            client_updates: Dict mapping client names to their updated models
            client_data_sizes: Dict mapping client names to their dataset sizes
        """
        # Calculate weights based on data sizes
        total_data = sum(client_data_sizes.values())
        weights = {client: size / total_data for client, size in client_data_sizes.items()}
        
        # Get global model state dict
        global_dict = self.global_model.state_dict()
        
        # Initialize aggregated parameters
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key])
        
        # Weighted aggregation
        for client_name, model in client_updates.items():
            client_dict = model.state_dict()
            weight = weights[client_name]
            
            for key in global_dict.keys():
                global_dict[key] += weight * client_dict[key]
        
        # Update global model
        self.global_model.load_state_dict(global_dict)
        
        # Store weights for logging
        self.aggregation_weights = weights
        
    def get_global_model(self) -> nn.Module:
        """Return the current global model."""
        return self.global_model


class FederatedClient:
    """
    Federated Learning Client that trains on local data.
    """
    
    def __init__(self, client_name: str, train_files: List[str], val_files: List[str], 
                 config: Config, device: torch.device):
        """
        Initialize a federated client.
        
        Args:
            client_name: Name of the client (e.g., 'eth', 'hotel')
            train_files: List of training data files for this client
            val_files: List of validation data files for this client
            config: Configuration object
            device: Device to train on
        """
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
        
    def receive_model(self, global_model: nn.Module):
        """Receive the global model from server."""
        self.local_model = copy.deepcopy(global_model)
        self.local_model.to(self.device)
        
    def local_train(self, local_epochs: int = 1) -> Tuple[nn.Module, Dict]:
        """
        Train the local model on client data.
        
        Args:
            local_epochs: Number of local training epochs
            
        Returns:
            Tuple of (updated_model, training_stats)
        """
        if self.local_model is None:
            raise ValueError("Client must receive global model before training")
            
        # Setup optimizer
        optimizer = torch.optim.Adam(
            self.local_model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Training loop
        train_losses = []
        for epoch in range(local_epochs):
            loss = train_one_epoch(
                self.local_model, 
                optimizer, 
                self.train_loader, 
                self.device, 
                clip=self.config.training.grad_clip
            )
            train_losses.append(loss)
            
        # Validation
        val_ade, val_fde = evaluate_model(self.local_model, self.val_loader, self.device)
        
        stats = {
            'train_losses': train_losses,
            'val_ade': val_ade,
            'val_fde': val_fde,
            'data_size': len(self.train_dataset)
        }
        
        return self.local_model, stats
    
    def get_data_size(self) -> int:
        """Return the size of training dataset."""
        return len(self.train_dataset)


def setup_clients(data_dir: str, config: Config, device: torch.device) -> Dict[str, FederatedClient]:
    """
    Setup federated clients for each dataset.
    
    Args:
        data_dir: Directory containing data files
        config: Configuration object
        device: Device to use for training
        
    Returns:
        Dictionary mapping client names to FederatedClient objects
    """
    # Define client datasets mapping
    client_datasets = {
        'eth': {
            'train': ['eth_train_biwi_hotel_train.npz', 'eth_train_crowds_zara01_train.npz', 
                     'eth_train_crowds_zara02_train.npz', 'eth_train_crowds_zara03_train.npz',
                     'eth_train_students001_train.npz', 'eth_train_students003_train.npz',
                     'eth_train_uni_examples_train.npz'],
            'val': ['eth_val_biwi_hotel_val.npz', 'eth_val_crowds_zara01_val.npz',
                   'eth_val_crowds_zara02_val.npz', 'eth_val_crowds_zara03_val.npz',
                   'eth_val_students001_val.npz', 'eth_val_students003_val.npz',
                   'eth_val_uni_examples_val.npz']
        },
        'hotel': {
            'train': ['hotel_train_biwi_eth_train.npz', 'hotel_train_crowds_zara01_train.npz',
                     'hotel_train_crowds_zara02_train.npz', 'hotel_train_crowds_zara03_train.npz',
                     'hotel_train_students001_train.npz', 'hotel_train_students003_train.npz',
                     'hotel_train_uni_examples_train.npz'],
            'val': ['hotel_val_biwi_eth_val.npz', 'hotel_val_crowds_zara01_val.npz',
                   'hotel_val_crowds_zara02_val.npz', 'hotel_val_crowds_zara03_val.npz',
                   'hotel_val_students001_val.npz', 'hotel_val_students003_val.npz',
                   'hotel_val_uni_examples_val.npz']
        },
        'univ': {
            'train': ['univ_train_biwi_eth_train.npz', 'univ_train_biwi_hotel_train.npz',
                     'univ_train_crowds_zara01_train.npz', 'univ_train_crowds_zara02_train.npz',
                     'univ_train_crowds_zara03_train.npz', 'univ_train_uni_examples_train.npz'],
            'val': ['univ_val_biwi_eth_val.npz', 'univ_val_biwi_hotel_val.npz',
                   'univ_val_crowds_zara01_val.npz', 'univ_val_crowds_zara02_val.npz',
                   'univ_val_crowds_zara03_val.npz', 'univ_val_uni_examples_val.npz']
        },
        'zara1': {
            'train': ['zara1_train_biwi_eth_train.npz', 'zara1_train_biwi_hotel_train.npz',
                     'zara1_train_crowds_zara02_train.npz', 'zara1_train_crowds_zara03_train.npz',
                     'zara1_train_students001_train.npz', 'zara1_train_students003_train.npz',
                     'zara1_train_uni_examples_train.npz'],
            'val': ['zara1_val_biwi_eth_val.npz', 'zara1_val_biwi_hotel_val.npz',
                   'zara1_val_crowds_zara02_val.npz', 'zara1_val_crowds_zara03_val.npz',
                   'zara1_val_students001_val.npz', 'zara1_val_students003_val.npz',
                   'zara1_val_uni_examples_val.npz']
        },
        'zara2': {
            'train': ['zara2_train_biwi_eth_train.npz', 'zara2_train_biwi_hotel_train.npz',
                     'zara2_train_crowds_zara01_train.npz', 'zara2_train_crowds_zara03_train.npz',
                     'zara2_train_students001_train.npz', 'zara2_train_students003_train.npz',
                     'zara2_train_uni_examples_train.npz'],
            'val': ['zara2_val_biwi_eth_val.npz', 'zara2_val_biwi_hotel_val.npz',
                   'zara2_val_crowds_zara01_val.npz', 'zara2_val_crowds_zara03_val.npz',
                   'zara2_val_students001_val.npz', 'zara2_val_students003_val.npz',
                   'zara2_val_uni_examples_val.npz']
        }
    }
    
    clients = {}
    for client_name, files in client_datasets.items():
        # Create full paths
        train_files = [os.path.join(data_dir, f) for f in files['train']]
        val_files = [os.path.join(data_dir, f) for f in files['val']]
        
        # Filter existing files only
        train_files = [f for f in train_files if os.path.exists(f)]
        val_files = [f for f in val_files if os.path.exists(f)]
        
        if train_files:  # Only create client if has training data
            clients[client_name] = FederatedClient(client_name, train_files, val_files, config, device)
            print(f"Client '{client_name}': {len(train_files)} train files, {len(val_files)} val files")
        
    return clients


def federated_learning(clients: Dict[str, FederatedClient], 
                      server: FederatedServer,
                      global_rounds: int,
                      local_epochs: int,
                      save_dir: str) -> Dict:
    """
    Main federated learning loop.
    
    Args:
        clients: Dictionary of federated clients
        server: Federated server
        global_rounds: Number of global communication rounds
        local_epochs: Number of local epochs per round
        save_dir: Directory to save results
        
    Returns:
        Dictionary containing training history
    """
    # Initialize tracking
    history = {
        'global_rounds': [],
        'clients': {name: {'train_losses': [], 'val_ade': [], 'val_fde': []} 
                   for name in clients.keys()},
        'aggregation_weights': []
    }
    
    # Initialize clients with global model
    server.initialize_clients(list(clients.keys()))
    
    print(f"Starting Federated Learning with {len(clients)} clients")
    print(f"Global rounds: {global_rounds}, Local epochs per round: {local_epochs}")
    
    # Create detailed log file
    log_file = os.path.join(save_dir, 'logs', 'training_log.txt')
    with open(log_file, 'w') as f:
        f.write(f"FEDERATED LEARNING TRAINING LOG\n")
        f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Clients: {list(clients.keys())}\n")
        f.write(f"Global rounds: {global_rounds}, Local epochs: {local_epochs}\n")
        f.write("=" * 80 + "\n\n")
    
    for round_num in range(global_rounds):
        print(f"\n=== Global Round {round_num + 1}/{global_rounds} ===")
        
        client_updates = {}
        client_data_sizes = {}
        round_stats = {}
        
        # Log round start
        with open(log_file, 'a') as f:
            f.write(f"ROUND {round_num + 1}/{global_rounds}\n")
            f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 40 + "\n")
        
        # Train each client
        for client_name, client in clients.items():
            print(f"\nTraining client: {client_name}")
            
            # Send global model to client
            client.receive_model(server.get_global_model())
            
            # Local training
            updated_model, stats = client.local_train(local_epochs)
            
            # Collect updates
            client_updates[client_name] = updated_model
            client_data_sizes[client_name] = stats['data_size']
            round_stats[client_name] = stats
            
            # Log client stats
            print(f"  Train loss: {stats['train_losses'][-1]:.6f}")
            print(f"  Val ADE: {stats['val_ade']:.4f}, Val FDE: {stats['val_fde']:.4f}")
            print(f"  Data size: {stats['data_size']}")
            
            # Update history
            history['clients'][client_name]['train_losses'].append(stats['train_losses'][-1])
            history['clients'][client_name]['val_ade'].append(stats['val_ade'])
            history['clients'][client_name]['val_fde'].append(stats['val_fde'])
            
            # Log to file
            with open(log_file, 'a') as f:
                f.write(f"Client {client_name}:\n")
                f.write(f"  Train Loss: {stats['train_losses'][-1]:.6f}\n")
                f.write(f"  Val ADE: {stats['val_ade']:.4f}\n")
                f.write(f"  Val FDE: {stats['val_fde']:.4f}\n")
                f.write(f"  Data Size: {stats['data_size']}\n\n")
            
            # Save individual client model if needed
            if (round_num + 1) % 10 == 0:  # Save every 10 rounds
                client_model_path = os.path.join(save_dir, 'client_models', 
                                               f'{client_name}_round_{round_num + 1}.pth')
                torch.save({
                    'round': round_num + 1,
                    'client': client_name,
                    'model_state_dict': updated_model.state_dict(),
                    'stats': stats
                }, client_model_path)
        
        # Server aggregation
        print(f"\nAggregating models...")
        server.aggregate_models(client_updates, client_data_sizes)
        
        # Log aggregation weights
        weights = server.aggregation_weights
        print("Aggregation weights:")
        for client_name, weight in weights.items():
            print(f"  {client_name}: {weight:.4f}")
        
        history['global_rounds'].append(round_num + 1)
        history['aggregation_weights'].append(weights.copy())
        
        # Log aggregation to file
        with open(log_file, 'a') as f:
            f.write("Aggregation weights:\n")
            for client_name, weight in weights.items():
                f.write(f"  {client_name}: {weight:.4f}\n")
            f.write(f"Round completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
        
        # Save global model checkpoint
        if (round_num + 1) % 5 == 0 or round_num == global_rounds - 1:
            checkpoint_path = os.path.join(save_dir, 'checkpoints', f'global_model_round_{round_num + 1}.pth')
            torch.save({
                'round': round_num + 1,
                'model_state_dict': server.get_global_model().state_dict(),
                'history': history,
                'aggregation_weights': weights
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save intermediate history
        history_path = os.path.join(save_dir, 'logs', f'history_round_{round_num + 1}.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2, default=str)
    
    return history


def evaluate_global_model(server: FederatedServer, clients: Dict[str, FederatedClient], 
                         device: torch.device) -> Dict:
    """
    Evaluate the global model on all client validation sets.
    
    Args:
        server: Federated server with global model
        clients: Dictionary of clients for evaluation
        device: Device to run evaluation on
        
    Returns:
        Dictionary containing evaluation results
    """
    global_model = server.get_global_model()
    global_model.to(device)
    
    results = {}
    overall_ade = 0.0
    overall_fde = 0.0
    total_samples = 0
    
    print("\n=== Global Model Evaluation ===")
    
    for client_name, client in clients.items():
        ade, fde = evaluate_model(global_model, client.val_loader, device)
        results[client_name] = {'ade': ade, 'fde': fde, 'samples': len(client.val_dataset)}
        
        print(f"{client_name}: ADE={ade:.4f}, FDE={fde:.4f} ({len(client.val_dataset)} samples)")
        
        # Weighted average
        overall_ade += ade * len(client.val_dataset)
        overall_fde += fde * len(client.val_dataset)
        total_samples += len(client.val_dataset)
    
    overall_ade /= total_samples
    overall_fde /= total_samples
    
    results['overall'] = {'ade': overall_ade, 'fde': overall_fde, 'samples': total_samples}
    print(f"\nOverall: ADE={overall_ade:.4f}, FDE={overall_fde:.4f} ({total_samples} total samples)")
    
    return results


def plot_training_curves(history: Dict, save_dir: str):
    """Plot and save training curves."""
    plt.style.use('default')
    
    # Training loss curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training losses
    ax = axes[0, 0]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['train_losses'], 
                marker='o', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss per Client')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Validation ADE
    ax = axes[0, 1]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_ade'], 
                marker='s', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation ADE')
    ax.set_title('Validation ADE per Client')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Validation FDE
    ax = axes[1, 0]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_fde'], 
                marker='^', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation FDE')
    ax.set_title('Validation FDE per Client')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Aggregation weights
    ax = axes[1, 1]
    clients = list(history['clients'].keys())
    rounds = history['global_rounds']
    
    for i, client_name in enumerate(clients):
        weights = [w[client_name] for w in history['aggregation_weights']]
        ax.plot(rounds, weights, marker='d', label=client_name, linewidth=2, markersize=4)
    
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Aggregation Weight')
    ax.set_title('Client Aggregation Weights')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    curves_path = os.path.join(save_dir, 'plots', 'federated_training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create individual metric plots
    create_individual_metric_plots(history, save_dir)
    
    print(f"Training curves saved to: {os.path.join(save_dir, 'plots')}")


def create_individual_metric_plots(history: Dict, save_dir: str):
    """Create individual plots for each metric."""
    
    # 1. Training Loss Only
    plt.figure(figsize=(10, 6))
    for client_name, client_data in history['clients'].items():
        plt.plot(history['global_rounds'], client_data['train_losses'], 
                marker='o', label=client_name, linewidth=2, markersize=4)
    plt.xlabel('Global Round')
    plt.ylabel('Training Loss')
    plt.title('Federated Learning - Training Loss per Client')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'plots', 'training_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. ADE Comparison
    plt.figure(figsize=(10, 6))
    for client_name, client_data in history['clients'].items():
        plt.plot(history['global_rounds'], client_data['val_ade'], 
                marker='s', label=client_name, linewidth=2, markersize=4)
    plt.xlabel('Global Round')
    plt.ylabel('Average Displacement Error (ADE)')
    plt.title('Federated Learning - Validation ADE per Client')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'plots', 'validation_ade.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. FDE Comparison
    plt.figure(figsize=(10, 6))
    for client_name, client_data in history['clients'].items():
        plt.plot(history['global_rounds'], client_data['val_fde'], 
                marker='^', label=client_name, linewidth=2, markersize=4)
    plt.xlabel('Global Round')
    plt.ylabel('Final Displacement Error (FDE)')
    plt.title('Federated Learning - Validation FDE per Client')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'plots', 'validation_fde.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Aggregation Weights Over Time
    plt.figure(figsize=(10, 6))
    clients = list(history['clients'].keys())
    rounds = history['global_rounds']
    
    for client_name in clients:
        weights = [w[client_name] for w in history['aggregation_weights']]
        plt.plot(rounds, weights, marker='d', label=client_name, linewidth=2, markersize=4)
    
    plt.xlabel('Global Round')
    plt.ylabel('Aggregation Weight')
    plt.title('Federated Learning - Client Aggregation Weights Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'plots', 'aggregation_weights.png'), dpi=300, bbox_inches='tight')
    plt.close()


def save_experiment_summary(history: Dict, eval_results: Dict, config_dict: Dict, save_dir: str):
    """Save a comprehensive experiment summary."""
    summary_path = os.path.join(save_dir, 'EXPERIMENT_SUMMARY.txt')
    
    with open(summary_path, 'w') as f:
        f.write("FEDERATED LEARNING EXPERIMENT SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        
        # Experiment Info
        f.write("EXPERIMENT INFORMATION\n")
        f.write("-" * 30 + "\n")
        f.write(f"Experiment Name: {config_dict['experiment']['name']}\n")
        f.write(f"Description: {config_dict['experiment']['description']}\n")
        f.write(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Device Used: {config_dict['experiment']['device']}\n\n")
        
        # Configuration
        f.write("CONFIGURATION\n")
        f.write("-" * 15 + "\n")
        f.write(f"Global Rounds: {config_dict['federated']['global_rounds']}\n")
        f.write(f"Local Epochs: {config_dict['federated']['local_epochs']}\n")
        f.write(f"Batch Size: {config_dict['training']['batch_size']}\n")
        f.write(f"Learning Rate: {config_dict['training']['learning_rate']}\n")
        f.write(f"Model Architecture: SIAT\n")
        f.write(f"  - Observation Length: {config_dict['model']['obs_len']}\n")
        f.write(f"  - Prediction Length: {config_dict['model']['pred_len']}\n")
        f.write(f"  - Embedding Size: {config_dict['model']['embed_size']}\n")
        f.write(f"  - Attention Heads: {config_dict['model']['nhead']}\n\n")
        
        # Clients and Data
        f.write("CLIENT INFORMATION\n")
        f.write("-" * 20 + "\n")
        clients = list(history['clients'].keys())
        f.write(f"Number of Clients: {len(clients)}\n")
        f.write(f"Clients: {', '.join(clients)}\n\n")
        
        # Final Results
        f.write("FINAL EVALUATION RESULTS\n")
        f.write("-" * 25 + "\n")
        f.write(f"Overall ADE: {eval_results['overall']['ade']:.4f}\n")
        f.write(f"Overall FDE: {eval_results['overall']['fde']:.4f}\n")
        f.write(f"Total Validation Samples: {eval_results['overall']['samples']:,}\n\n")
        
        f.write("Per-Client Results:\n")
        for client_name in clients:
            client_result = eval_results[client_name]
            f.write(f"  {client_name.upper()}:\n")
            f.write(f"    ADE: {client_result['ade']:.4f}\n")
            f.write(f"    FDE: {client_result['fde']:.4f}\n")
            f.write(f"    Samples: {client_result['samples']:,}\n\n")
        
        # Training Progress
        f.write("TRAINING PROGRESS SUMMARY\n")
        f.write("-" * 27 + "\n")
        for client_name in clients:
            client_data = history['clients'][client_name]
            initial_loss = client_data['train_losses'][0]
            final_loss = client_data['train_losses'][-1]
            initial_ade = client_data['val_ade'][0]
            final_ade = client_data['val_ade'][-1]
            
            f.write(f"{client_name.upper()}:\n")
            f.write(f"  Training Loss: {initial_loss:.6f} → {final_loss:.6f} "
                   f"({((final_loss - initial_loss) / initial_loss * 100):+.1f}%)\n")
            f.write(f"  Validation ADE: {initial_ade:.4f} → {final_ade:.4f} "
                   f"({((final_ade - initial_ade) / initial_ade * 100):+.1f}%)\n\n")
        
        # File Locations
        f.write("GENERATED FILES\n")
        f.write("-" * 15 + "\n")
        f.write(f"Configuration: config/experiment_config.json\n")
        f.write(f"Final Model: checkpoints/final_global_model.pth\n")
        f.write(f"Training Logs: logs/training_log.txt\n")
        f.write(f"Training Curves: plots/federated_training_curves.png\n")
        f.write(f"Evaluation Results: evaluation/final_evaluation.json\n")
        f.write(f"Data Analysis: data_analysis/client_data_distribution.json\n")
    
    print(f"Experiment summary saved to: {summary_path}")


def create_organized_results_dir(base_dir: str) -> str:
    """
    Create an organized results directory structure.
    
    Args:
        base_dir: Base directory for results
        
    Returns:
        Path to the experiment directory
    """
    from datetime import datetime
    
    # Create timestamped experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"federated_exp_{timestamp}")
    
    # Create subdirectories
    subdirs = [
        'checkpoints',           # Model checkpoints per round
        'logs',                 # Training logs and metrics
        'plots',                # Training curves and visualizations
        'config',               # Configuration files
        'client_models',        # Individual client model checkpoints
        'evaluation',           # Evaluation results and analysis
        'data_analysis'         # Data distribution analysis
    ]
    
    for subdir in subdirs:
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)
    
    print(f"Created organized results directory: {exp_dir}")
    return exp_dir


def save_data_analysis(clients: Dict[str, FederatedClient], save_dir: str):
    """Save analysis of data distribution across clients."""
    analysis = {
        'clients': {},
        'total_samples': 0,
        'data_distribution': {}
    }
    
    total_train = 0
    total_val = 0
    
    for client_name, client in clients.items():
        train_size = len(client.train_dataset)
        val_size = len(client.val_dataset)
        
        analysis['clients'][client_name] = {
            'train_samples': train_size,
            'val_samples': val_size,
            'total_samples': train_size + val_size
        }
        
        total_train += train_size
        total_val += val_size
    
    analysis['total_samples'] = total_train + total_val
    analysis['total_train'] = total_train
    analysis['total_val'] = total_val
    
    # Calculate distribution percentages
    for client_name, client_data in analysis['clients'].items():
        train_pct = (client_data['train_samples'] / total_train) * 100
        val_pct = (client_data['val_samples'] / total_val) * 100
        
        analysis['data_distribution'][client_name] = {
            'train_percentage': train_pct,
            'val_percentage': val_pct
        }
    
    # Save analysis
    analysis_path = os.path.join(save_dir, 'data_analysis', 'client_data_distribution.json')
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    
    # Create summary text
    summary_path = os.path.join(save_dir, 'data_analysis', 'SUMMARY.txt')
    with open(summary_path, 'w') as f:
        f.write("FEDERATED LEARNING DATA DISTRIBUTION ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total Training Samples: {total_train:,}\n")
        f.write(f"Total Validation Samples: {total_val:,}\n")
        f.write(f"Total Samples: {total_train + total_val:,}\n\n")
        
        f.write("Client Data Distribution:\n")
        f.write("-" * 30 + "\n")
        
        for client_name, client_data in analysis['clients'].items():
            train_pct = analysis['data_distribution'][client_name]['train_percentage']
            val_pct = analysis['data_distribution'][client_name]['val_percentage']
            
            f.write(f"{client_name.upper()}:\n")
            f.write(f"  Train: {client_data['train_samples']:,} samples ({train_pct:.1f}%)\n")
            f.write(f"  Val:   {client_data['val_samples']:,} samples ({val_pct:.1f}%)\n")
            f.write(f"  Total: {client_data['total_samples']:,} samples\n\n")
    
    print(f"Data analysis saved to: {os.path.join(save_dir, 'data_analysis')}")


def main():
    parser = argparse.ArgumentParser(description='Federated Learning for SIAT')
    parser.add_argument('--data_dir', type=str, default='./data_npz',
                       help='Directory containing data files')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='Base directory to save results')
    parser.add_argument('--global_rounds', type=int, default=10,
                       help='Number of global communication rounds')
    parser.add_argument('--local_epochs', type=int, default=3,
                       help='Number of local epochs per round')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create organized results directory
    exp_dir = create_organized_results_dir(args.save_dir)
    
    # Setup configuration
    config = Config()
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.data.data_dir = args.data_dir
    
    # Save configuration
    config_dict = {
        'experiment': {
            'name': f'federated_siat_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'description': 'Federated Learning for SIAT model with 5 clients (ETH, Hotel, Univ, Zara1, Zara2)',
            'device': str(device),
            'global_rounds': args.global_rounds,
            'local_epochs': args.local_epochs
        },
        'model': {
            'obs_len': config.model.obs_len,
            'pred_len': config.model.pred_len,
            'in_size': config.model.in_size,
            'embed_size': config.model.embed_size,
            'enc_layers': config.model.enc_layers,
            'dec_layers': config.model.dec_layers,
            'nhead': config.model.nhead,
            'gcn_hidden': config.model.gcn_hidden,
            'gcn_layers': config.model.gcn_layers,
            'dropout': config.model.dropout
        },
        'training': {
            'batch_size': config.training.batch_size,
            'learning_rate': config.training.learning_rate,
            'weight_decay': config.training.weight_decay,
            'grad_clip': config.training.grad_clip
        },
        'data': {
            'data_dir': config.data.data_dir,
            'obs_len': config.data.obs_len,
            'pred_len': config.data.pred_len
        },
        'federated': {
            'global_rounds': args.global_rounds,
            'local_epochs': args.local_epochs,
            'aggregation_method': 'FedAvg',
            'client_selection': 'all'
        }
    }
    
    config_path = os.path.join(exp_dir, 'config', 'experiment_config.json')
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    # Setup clients and server
    print("Setting up federated clients...")
    clients = setup_clients(args.data_dir, config, device)
    
    if not clients:
        print("No clients created! Check data directory and files.")
        return
    
    print(f"Created {len(clients)} clients: {list(clients.keys())}")
    
    # Save data analysis
    save_data_analysis(clients, exp_dir)
    
    # Initialize server
    server = FederatedServer(config.model)
    
    # Run federated learning
    print("\nStarting federated learning...")
    history = federated_learning(
        clients=clients,
        server=server, 
        global_rounds=args.global_rounds,
        local_epochs=args.local_epochs,
        save_dir=exp_dir
    )
    
    # Final evaluation
    eval_results = evaluate_global_model(server, clients, device)
    
    # Save final results in organized structure
    final_results = {
        'history': history,
        'final_evaluation': eval_results,
        'config': config_dict,
        'completed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Save to evaluation directory
    results_path = os.path.join(exp_dir, 'evaluation', 'final_evaluation.json')
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    # Save final global model to checkpoints
    final_model_path = os.path.join(exp_dir, 'checkpoints', 'final_global_model.pth')
    torch.save({
        'model_state_dict': server.get_global_model().state_dict(),
        'config': config_dict['model'],
        'results': eval_results,
        'training_completed': True,
        'global_rounds_completed': args.global_rounds
    }, final_model_path)
    
    # Plot training curves
    plot_training_curves(history, exp_dir)
    
    # Save comprehensive experiment summary
    save_experiment_summary(history, eval_results, config_dict, exp_dir)
    
    # Create a README for the experiment
    readme_path = os.path.join(exp_dir, 'README.md')
    with open(readme_path, 'w') as f:
        f.write(f"# Federated Learning Experiment\n\n")
        f.write(f"**Experiment Name:** {config_dict['experiment']['name']}\n\n")
        f.write(f"**Description:** {config_dict['experiment']['description']}\n\n")
        f.write(f"**Completed:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Quick Results\n\n")
        f.write(f"- **Final ADE:** {eval_results['overall']['ade']:.4f}\n")
        f.write(f"- **Final FDE:** {eval_results['overall']['fde']:.4f}\n")
        f.write(f"- **Global Rounds:** {args.global_rounds}\n")
        f.write(f"- **Clients:** {len(clients)}\n\n")
        
        f.write("## Directory Structure\n\n")
        f.write("```\n")
        f.write("├── checkpoints/          # Model checkpoints\n")
        f.write("├── logs/                 # Training logs and metrics\n")
        f.write("├── plots/                # Training curves and visualizations\n")
        f.write("├── config/               # Configuration files\n")
        f.write("├── client_models/        # Individual client model checkpoints\n")
        f.write("├── evaluation/           # Evaluation results and analysis\n")
        f.write("├── data_analysis/        # Data distribution analysis\n")
        f.write("├── EXPERIMENT_SUMMARY.txt\n")
        f.write("└── README.md\n")
        f.write("```\n\n")
        
        f.write("## Key Files\n\n")
        f.write("- `EXPERIMENT_SUMMARY.txt` - Comprehensive experiment summary\n")
        f.write("- `checkpoints/final_global_model.pth` - Final trained model\n")
        f.write("- `plots/federated_training_curves.png` - Training progress visualization\n")
        f.write("- `evaluation/final_evaluation.json` - Detailed evaluation results\n")
        f.write("- `logs/training_log.txt` - Detailed training logs\n")
    
    print(f"\n{'='*60}")
    print(f"FEDERATED LEARNING COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Final Global Model ADE: {eval_results['overall']['ade']:.4f}")
    print(f"Final Global Model FDE: {eval_results['overall']['fde']:.4f}")
    print(f"Total Validation Samples: {eval_results['overall']['samples']:,}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
