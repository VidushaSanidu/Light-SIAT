"""
Federated Learning with Proximal Term (FedProx) for SIAT Model

This script implements FedProx - a federated learning algorithm that handles
non-IID data better by adding a proximal regularization term to the local
objective function.

Key Differences from Standard FedAvg:
- Proximal term prevents local models from drifting too far from global model
- Better convergence on non-IID (non-independent and identically distributed) data
- Reduces communication rounds needed
- Formula: local_loss + (mu/2) * ||w_local - w_global||^2

Algorithm Overview:
1. Server distributes global model to clients
2. Each client performs local training with proximal regularization
3. Proximal term = (mu/2) * sum((w_local - w_global)^2)
4. Server aggregates client updates using weighted averaging
5. Process repeats for specified number of rounds

Advantages:
- Handles heterogeneous data distributions (non-IID)
- Faster convergence than standard FedAvg
- Better generalization when data is not uniformly distributed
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

# Import SIAT model and related components
from src.models.light_siat import SIAT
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
                         mu: float) -> torch.Tensor:
    """
    Compute the proximal regularization term.
    
    Args:
        model: Local model
        global_model: Global model
        mu: Proximal coefficient (regularization strength)
        
    Returns:
        Scalar tensor representing the proximal term
    """
    proximal_term = torch.tensor(0.0, device=next(model.parameters()).device)
    
    for local_param, global_param in zip(model.parameters(), global_model.parameters()):
        proximal_term += torch.sum((local_param - global_param) ** 2)
    
    return (mu / 2.0) * proximal_term


def train_one_epoch_fedprox(model: nn.Module, 
                            global_model: nn.Module,
                            optimizer, 
                            loader: DataLoader, 
                            device: torch.device, 
                            mu: float = 0.01,
                            clip: float = 1.0) -> float:
    """
    Train the model for one epoch with FedProx (proximal) regularization.
    
    Args:
        model: Local model to train
        global_model: Global model (for proximal term)
        optimizer: Optimizer for training
        loader: Training data loader
        device: Device to run training on
        mu: Proximal coefficient (regularization strength)
        clip: Gradient clipping value
        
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
        pred = model(obs, window, agent_mask)
        
        # Main loss
        loss = F.mse_loss(pred, fut)
        
        # Add proximal regularization term
        proximal_loss = compute_proximal_term(model, global_model, mu)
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
                  device: torch.device) -> Tuple[float, float]:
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
            
            pred = model(obs, window, agent_mask)
            ade, fde = ade_fde(pred, fut)
            total_ade += ade * obs.size(0)
            total_fde += fde * obs.size(0)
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


class FedProxConfig:
    """Configuration for FedProx specific parameters."""
    def __init__(self):
        self.mu = 0.01  # Proximal coefficient (regularization strength)
        # Higher mu = stronger regularization (more stable but less local adaptation)
        # Lower mu = weaker regularization (more local adaptation but less stable)


class Config:
    """Main configuration class combining all config components."""
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.fedprox = FedProxConfig()


class FederatedServerProx:
    """
    Federated Learning Server with Proximal term (FedProx).
    Aggregates client models using weighted averaging.
    """
    
    def __init__(self, model_config):
        """Initialize the server with a global model."""
        self.model_config = model_config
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
        Aggregate client models using weighted averaging (FedAvg style).
        FedProx uses standard aggregation - the proximal term is in local training.
        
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


class FederatedClientProx:
    """
    Federated Learning Client with FedProx (Proximal term).
    
    Training with FedProx:
    1. Receive global model from server
    2. Train with proximal regularization: loss + (mu/2) * ||w_local - w_global||^2
    3. Send updated model back to server
    
    The proximal term prevents local models from drifting too far from the global model,
    which helps with non-IID data.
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
        self.global_model_ref = None  # Reference to global model for proximal term
        
    def receive_model(self, global_model: nn.Module):
        """Receive the global model from server."""
        self.local_model = copy.deepcopy(global_model)
        self.local_model.to(self.device)
        
        # Store a reference to global model for proximal term computation
        self.global_model_ref = copy.deepcopy(global_model)
        self.global_model_ref.to(self.device)
        
    def local_train(self, local_epochs: int = 1) -> Tuple[nn.Module, Dict]:
        """
        Train the local model on client data with FedProx regularization.
        
        Args:
            local_epochs: Number of local training epochs
            
        Returns:
            Tuple of (updated_model, training_stats)
        """
        if self.local_model is None or self.global_model_ref is None:
            raise ValueError("Client must receive global model before training")
        
        # Setup optimizer
        optimizer = torch.optim.Adam(
            self.local_model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Training loop with FedProx
        train_losses = []
        for epoch in range(local_epochs):
            loss = train_one_epoch_fedprox(
                self.local_model, 
                self.global_model_ref,  # Pass global model for proximal term
                optimizer, 
                self.train_loader, 
                self.device, 
                mu=self.config.fedprox.mu,
                clip=self.config.training.grad_clip
            )
            train_losses.append(loss)
            
        # Validation
        val_ade, val_fde = evaluate_model(self.local_model, self.val_loader, self.device)
        
        stats = {
            'train_losses': train_losses,
            'val_ade': val_ade,
            'val_fde': val_fde,
            'data_size': len(self.train_dataset),
            'mu': self.config.fedprox.mu  # Log the proximal coefficient used
        }
        
        return self.local_model, stats
    
    def get_data_size(self) -> int:
        """Return the size of training dataset."""
        return len(self.train_dataset)


def setup_clients(data_dir: str, config: Config, device: torch.device) -> Dict[str, FederatedClientProx]:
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
            clients[client_name] = FederatedClientProx(client_name, train_files, val_files, config, device)
            print(f"Client '{client_name}': {len(train_files)} train files, {len(val_files)} val files")
        
    return clients


def federated_learning_fedprox(clients: Dict[str, FederatedClientProx], 
                               server: FederatedServerProx,
                               global_rounds: int,
                               local_epochs: int,
                               save_dir: str) -> Dict:
    """
    Main federated learning loop with FedProx.
    
    FedProx Key Differences:
    - Each client adds proximal regularization term during local training
    - Server aggregates using standard weighted averaging (same as FedAvg)
    - Better convergence on non-IID data
    - Reduces communication rounds
    """
    history = {
        'global_rounds': [],
        'clients': {name: {
            'train_losses': [], 
            'val_ade': [],
            'val_fde': []
        } for name in clients.keys()},
        'aggregation_weights': [],
        'algorithm': 'FedProx'
    }
    
    # Initialize clients with global model
    server.initialize_clients(list(clients.keys()))
    
    print(f"Starting Federated Learning with FedProx")
    print(f"Clients: {len(clients)}, Global rounds: {global_rounds}, Local epochs: {local_epochs}")
    print(f"Proximal coefficient (mu): {server.model_config.fedprox.mu if hasattr(server.model_config, 'fedprox') else 'N/A'}")
    
    # Create log file
    log_file = os.path.join(save_dir, 'logs', 'training_log_fedprox.txt')
    with open(log_file, 'w') as f:
        f.write(f"FEDERATED LEARNING WITH FEDPROX - TRAINING LOG\n")
        f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Clients: {list(clients.keys())}\n")
        f.write(f"Global rounds: {global_rounds}, Local epochs: {local_epochs}\n")
        f.write(f"Algorithm: FedProx (Federated Proximal)\n")
        f.write("=" * 80 + "\n\n")
    
    for round_num in range(global_rounds):
        print(f"\n=== Global Round {round_num + 1}/{global_rounds} ===")
        
        client_updates = {}
        client_data_sizes = {}
        round_stats = {}
        
        with open(log_file, 'a') as f:
            f.write(f"ROUND {round_num + 1}/{global_rounds}\n")
            f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 40 + "\n")
        
        # Train each client
        for client_name, client in clients.items():
            print(f"\n  Training client: {client_name}")
            
            # Send global model to client
            client.receive_model(server.get_global_model())
            
            # Local training with FedProx
            updated_model, stats = client.local_train(local_epochs)
            
            # Collect updates
            client_updates[client_name] = updated_model
            client_data_sizes[client_name] = stats['data_size']
            round_stats[client_name] = stats
            
            print(f"    Train loss: {stats['train_losses'][-1]:.6f}")
            print(f"    Val ADE: {stats['val_ade']:.4f}, Val FDE: {stats['val_fde']:.4f}")
            print(f"    Data size: {stats['data_size']}")
            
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
        
        # Server aggregation
        print(f"\n  Aggregating models (FedProx)...")
        server.aggregate_models(client_updates, client_data_sizes)
        
        weights = server.aggregation_weights
        print("  Aggregation weights:")
        for client_name, weight in weights.items():
            print(f"    {client_name}: {weight:.4f}")
        
        history['global_rounds'].append(round_num + 1)
        history['aggregation_weights'].append(weights.copy())
        
        # Log aggregation
        with open(log_file, 'a') as f:
            f.write("Aggregation weights:\n")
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
                'algorithm': 'FedProx'
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")
    
    return history


def evaluate_global_model(server: FederatedServerProx, clients: Dict[str, FederatedClientProx], 
                         device: torch.device) -> Dict:
    """Evaluate the global model on all client validation sets."""
    global_model = server.get_global_model()
    global_model.to(device)
    
    results = {}
    overall_ade = 0.0
    overall_fde = 0.0
    total_samples = 0
    
    print("\n=== Global Model Evaluation (FedProx) ===")
    
    for client_name, client in clients.items():
        ade, fde = evaluate_model(global_model, client.val_loader, device)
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


def plot_fedprox_analysis(history: Dict, save_dir: str):
    """Plot FedProx training analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training loss
    ax = axes[0, 0]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['train_losses'], 
                marker='o', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Training Loss')
    ax.set_title('FedProx: Training Loss per Client')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Validation ADE
    ax = axes[0, 1]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_ade'], 
                marker='s', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation ADE')
    ax.set_title('FedProx: Validation ADE per Client')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Validation FDE
    ax = axes[1, 0]
    for client_name, client_data in history['clients'].items():
        ax.plot(history['global_rounds'], client_data['val_fde'], 
                marker='^', label=client_name, linewidth=2, markersize=4)
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation FDE')
    ax.set_title('FedProx: Validation FDE per Client')
    ax.legend(fontsize=8)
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
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    curves_path = os.path.join(save_dir, 'plots', 'fedprox_training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"FedProx analysis saved to: {curves_path}")


def create_organized_results_dir(base_dir: str) -> str:
    """Create an organized results directory structure."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"federated_proximal_{timestamp}")
    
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
    parser = argparse.ArgumentParser(description='Federated Learning with FedProx for SIAT')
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
                       help='Proximal coefficient (regularization strength). Higher = more stable, lower = more local adaptation')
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
    server = FederatedServerProx(config.model)
    # Attach fedprox config to model config
    server.model_config.fedprox = config.fedprox
    
    # Run federated learning with FedProx
    print("\nStarting federated learning with FedProx...")
    history = federated_learning_fedprox(
        clients=clients,
        server=server, 
        global_rounds=args.global_rounds,
        local_epochs=args.local_epochs,
        save_dir=exp_dir
    )
    
    # Final evaluation
    eval_results = evaluate_global_model(server, clients, device)
    
    # Plot analysis
    plot_fedprox_analysis(history, exp_dir)
    
    # Save results
    final_results = {
        'history': history,
        'final_evaluation': eval_results,
        'algorithm': 'FedProx',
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
        'algorithm': 'FedProx',
        'mu': args.mu,
        'results': eval_results,
        'global_rounds_completed': args.global_rounds
    }, final_model_path)
    
    print(f"\n{'='*60}")
    print(f"FEDERATED LEARNING WITH FEDPROX COMPLETED!")
    print(f"{'='*60}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Algorithm: FedProx (Proximal coefficient mu={args.mu})")
    print(f"Final Global Model ADE: {eval_results['overall']['ade']:.4f}")
    print(f"Final Global Model FDE: {eval_results['overall']['fde']:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
