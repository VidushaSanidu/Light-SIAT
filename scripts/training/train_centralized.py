#!/usr/bin/env python3
"""
Centralized Training for SIAT model

This script implements centralized training using all available data for comparison
with federated learning results. It can work with both the new privacy-preserving
data format and individual dataset evaluation.

MODES:
1. Centralized training on all data (centralized_train.npz)
2. Individual dataset evaluation (eth_test.npz, hotel_test.npz, etc.)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
    """Train the model for one epoch."""
    model.train()
    total_loss = 0.0
    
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
        
        pbar.set_postfix({'loss': f'{batch_loss:.6f}'})
        
    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, 
            loader: DataLoader, 
            device: torch.device) -> Tuple[float, float]:
    """Evaluate the model and return ADE and FDE."""
    model.eval()
    total_ade = 0.0
    total_fde = 0.0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False, ncols=80):
            obs = batch['obs'].to(device)
            fut = batch['fut'].to(device)
            window = batch['window'].to(device)
            agent_mask = batch['agent_mask'].to(device)

            pred = model(obs, window, agent_mask)
            ade, fde = ade_fde(pred, fut)
            
            total_ade += ade * obs.size(0)
            total_fde += fde * obs.size(0)
    
    avg_ade = total_ade / len(loader.dataset)
    avg_fde = total_fde / len(loader.dataset)
    
    return avg_ade, avg_fde


def setup_data(data_dir: str, batch_size: int) -> Tuple[DataLoader, Dict[str, DataLoader]]:
    """
    Setup data loaders for centralized training with federated comparison.
    
    Args:
        data_dir: Directory containing preprocessed npz files
        batch_size: Batch size for training
    
    Returns:
        train_loader, val_loaders_dict (per client validation)
    """
    # Use centralized training file
    train_file = os.path.join(data_dir, 'centralized_train.npz')
    
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"Centralized training file not found: {train_file}")
    
    train_dataset = TrajectoryDataset([train_file])
    
    # Create training data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    
    # Setup validation loaders for each client (for comparison with federated)
    val_loaders = {}
    datasets = ['eth', 'hotel', 'univ', 'zara1', 'zara2']
    
    for dataset in datasets:
        val_file = os.path.join(data_dir, f'{dataset}_val.npz')
        if os.path.exists(val_file):
            val_dataset = TrajectoryDataset([val_file])
            val_loaders[dataset] = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                collate_fn=collate_fn,
                pin_memory=torch.cuda.is_available()
            )
    
    return train_loader, val_loaders


def main():
    """Main centralized training function."""
    parser = argparse.ArgumentParser(description='Centralized SIAT Training')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='./data_npz',
                       help='Directory containing preprocessed npz files')
    parser.add_argument('--mode', type=str, default='centralized',
                       choices=['centralized', 'individual'],
                       help='Training mode: centralized (all data) or individual (separate datasets)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                       help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                       help='Gradient clipping value')
    
    # Model arguments
    parser.add_argument('--obs_len', type=int, default=8,
                       help='Observation length')
    parser.add_argument('--pred_len', type=int, default=12,
                       help='Prediction length')
    parser.add_argument('--embed_size', type=int, default=64,
                       help='Embedding size')
    parser.add_argument('--nhead', type=int, default=4,
                       help='Number of attention heads')
    
    # Output arguments
    parser.add_argument('--save_dir', type=str, default='./results/centralized',
                       help='Directory to save results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print("🏢 CENTRALIZED SIAT TRAINING")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Training mode: {args.mode}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"centralized_{args.mode}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup data
    print(f"\n📊 Setting up data loaders...")
    train_loader, val_loaders = setup_data(args.data_dir, args.batch_size)
    
    print(f"Training samples: {len(train_loader.dataset):,}")
    print(f"Validation datasets: {list(val_loaders.keys())}")
    for dataset, loader in val_loaders.items():
        print(f"  {dataset}: {len(loader.dataset):,} samples")
    
    # Initialize model
    print(f"\n🤖 Initializing SIAT model...")
    model = SIAT(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        in_size=2,
        embed_size=args.embed_size,
        enc_layers=1,
        dec_layers=1,
        nhead=args.nhead,
        gcn_hidden=64,
        gcn_layers=1,
        dropout=0.1
    ).to(device)
    
    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Training loop
    print(f"\n🚀 Starting centralized training...")
    
    history = {
        'train_losses': [],
        'val_metrics': {dataset: {'ade': [], 'fde': []} for dataset in val_loaders.keys()}
    }
    
    best_val_ade = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 30)
        
        # Training
        train_loss = train_one_epoch(model, optimizer, train_loader, device, args.grad_clip)
        history['train_losses'].append(train_loss)
        
        print(f"Train Loss: {train_loss:.6f}")
        
        # Validation on each client's validation set
        epoch_val_metrics = {}
        for dataset, val_loader in val_loaders.items():
            val_ade, val_fde = evaluate(model, val_loader, device)
            epoch_val_metrics[dataset] = {'ade': val_ade, 'fde': val_fde}
            history['val_metrics'][dataset]['ade'].append(val_ade)
            history['val_metrics'][dataset]['fde'].append(val_fde)
            
            print(f"{dataset.upper()} Val - ADE: {val_ade:.6f}, FDE: {val_fde:.6f}")
        
        # Calculate average validation ADE across all clients
        avg_val_ade = sum(metrics['ade'] for metrics in epoch_val_metrics.values()) / len(epoch_val_metrics)
        
        # Save best model based on average validation ADE
        if avg_val_ade < best_val_ade:
            best_val_ade = avg_val_ade
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            print(f"✅ Saved best model (avg val ADE: {avg_val_ade:.6f})")
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    
    # Final evaluation on validation sets (used as test for comparison)
    print(f"\n🔍 Final Evaluation on Validation Sets:")
    print("=" * 50)
    
    test_results = {}
    for dataset_name, val_loader in val_loaders.items():
        test_ade, test_fde = evaluate(model, val_loader, device)
        test_results[dataset_name] = {
            'ade': test_ade,
            'fde': test_fde,
            'samples': len(val_loader.dataset)
        }
        print(f"{dataset_name.upper():12}: ADE: {test_ade:.6f}, FDE: {test_fde:.6f} ({len(val_loader.dataset):,} samples)")
    
    # Save results
    results = {
        'config': vars(args),
        'device': str(device),
        'training_history': history,
        'test_results': test_results,
        'best_val_ade': best_val_ade,
        'timestamp': timestamp
    }
    
    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    # Training loss
    plt.subplot(1, 3, 1)
    plt.plot(history['train_losses'], label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)
    
    # Validation ADE for each client
    plt.subplot(1, 3, 2)
    for dataset in val_loaders.keys():
        plt.plot(history['val_metrics'][dataset]['ade'], label=f'{dataset.upper()} ADE')
    plt.xlabel('Epoch')
    plt.ylabel('ADE')
    plt.title('Validation ADE by Client')
    plt.legend()
    plt.grid(True)
    
    # Validation FDE for each client  
    plt.subplot(1, 3, 3)
    for dataset in val_loaders.keys():
        plt.plot(history['val_metrics'][dataset]['fde'], label=f'{dataset.upper()} FDE')
    plt.xlabel('Epoch')
    plt.ylabel('FDE')
    plt.title('Validation FDE by Client')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Centralized training complete!")
    print(f"📁 Results saved to: {save_dir}")
    print(f"🏆 Best validation ADE: {best_val_ade:.6f}")


if __name__ == '__main__':
    main()
