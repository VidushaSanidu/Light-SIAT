"""
Simple weight change analysis for federated learning global model.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import json

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import argparse


def load_checkpoint(checkpoint_path):
    """Load a model checkpoint."""
    return torch.load(checkpoint_path, map_location='cpu')


def analyze_all_rounds_weight_changes(experiment_dir):
    """Analyze weight changes across all available checkpoints."""
    checkpoints_dir = os.path.join(experiment_dir, 'checkpoints')
    
    # Find all checkpoint files
    checkpoint_files = []
    for file in os.listdir(checkpoints_dir):
        if file.startswith('global_model_round_') and file.endswith('.pth'):
            round_num = int(file.split('_')[-1].split('.')[0])
            checkpoint_files.append((round_num, os.path.join(checkpoints_dir, file)))
    
    # Add final model
    final_model_path = os.path.join(checkpoints_dir, 'final_global_model.pth')
    if os.path.exists(final_model_path):
        checkpoint_files.append((10, final_model_path))  # Assume round 10 for final
    
    # Sort by round number
    checkpoint_files.sort(key=lambda x: x[0])
    
    print(f"Found {len(checkpoint_files)} checkpoints:")
    for round_num, path in checkpoint_files:
        print(f"  Round {round_num}: {os.path.basename(path)}")
    
    if len(checkpoint_files) < 2:
        print("Need at least 2 checkpoints for comparison")
        return None
    
    # Load checkpoints
    checkpoints = {}
    for round_num, path in checkpoint_files:
        checkpoints[round_num] = load_checkpoint(path)
    
    return checkpoints


def create_comprehensive_weight_analysis(experiment_dir):
    """Create comprehensive weight change analysis."""
    
    # Load training history
    eval_path = os.path.join(experiment_dir, 'evaluation', 'final_evaluation.json')
    with open(eval_path, 'r') as f:
        results = json.load(f)
    history = results['history']
    
    # Load checkpoints
    checkpoints = analyze_all_rounds_weight_changes(experiment_dir)
    if checkpoints is None:
        return
    
    rounds = sorted(checkpoints.keys())
    
    # Create comprehensive figure
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle('Global Model Weight Change Analysis\nFederated Learning SIAT Model', fontsize=16, fontweight='bold')
    
    # 1. Weight changes between available checkpoints
    ax = axes[0, 0]
    
    if len(rounds) >= 2:
        # Compare first and last available checkpoints
        first_round, last_round = rounds[0], rounds[-1]
        first_state = checkpoints[first_round]['model_state_dict']
        last_state = checkpoints[last_round]['model_state_dict']
        
        # Calculate differences
        param_changes = {}
        for key in first_state.keys():
            if key in last_state:
                diff = torch.norm(first_state[key] - last_state[key]).item()
                param_changes[key] = diff
        
        # Plot top changing parameters
        top_params = sorted(param_changes.items(), key=lambda x: x[1], reverse=True)[:15]
        param_names = [name.split('.')[-1][:20] for name, _ in top_params]
        param_values = [value for _, value in top_params]
        
        bars = ax.barh(range(len(param_names)), param_values)
        ax.set_yticks(range(len(param_names)))
        ax.set_yticklabels(param_names)
        ax.set_xlabel('Weight Change Magnitude')
        ax.set_title(f'Top Parameter Changes (Round {first_round} → {last_round})')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Color bars by magnitude
        max_change = max(param_values)
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.viridis(param_values[i] / max_change))
    
    # 2. Training Loss Evolution
    ax = axes[0, 1]
    
    clients = list(history['clients'].keys())
    rounds_history = history['global_rounds']
    
    for client in clients:
        losses = history['clients'][client]['train_losses']
        ax.plot(rounds_history, losses, marker='o', label=client, linewidth=2, markersize=4)
    
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss Evolution per Client')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # 3. Validation ADE Evolution
    ax = axes[1, 0]
    
    for client in clients:
        ades = history['clients'][client]['val_ade']
        ax.plot(rounds_history, ades, marker='s', label=client, linewidth=2, markersize=4)
    
    ax.set_xlabel('Global Round')
    ax.set_ylabel('Validation ADE')
    ax.set_title('Validation ADE Evolution per Client')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Aggregation Weights
    ax = axes[1, 1]
    
    # Since weights are constant, show as pie chart
    weights = history['aggregation_weights'][0]  # All rounds have same weights
    
    sizes = list(weights.values())
    labels = [f"{client}\n({weight:.1%})" for client, weight in weights.items()]
    colors = plt.cm.Set3(np.linspace(0, 1, len(weights)))
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='', colors=colors, startangle=90)
    ax.set_title('Client Aggregation Weights\n(Data-size based)')
    
    # 5. Weight Distribution Analysis
    ax = axes[2, 0]
    
    if len(rounds) >= 2:
        # Get weight magnitudes for each checkpoint
        weight_magnitudes = {}
        for round_num in rounds:
            state = checkpoints[round_num]['model_state_dict']
            magnitudes = []
            for key, tensor in state.items():
                magnitudes.append(torch.norm(tensor).item())
            weight_magnitudes[round_num] = magnitudes
        
        # Plot distributions
        for round_num in rounds:
            ax.hist(weight_magnitudes[round_num], bins=30, alpha=0.6, 
                   label=f'Round {round_num}', density=True)
        
        ax.set_xlabel('Parameter Magnitude')
        ax.set_ylabel('Density')
        ax.set_title('Parameter Magnitude Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
    
    # 6. Learning Progress Summary
    ax = axes[2, 1]
    
    # Create summary metrics
    metrics = ['Training Loss Reduction', 'Validation ADE Improvement', 'Final Performance']
    client_performance = {}
    
    for client in clients:
        losses = history['clients'][client]['train_losses']
        ades = history['clients'][client]['val_ade']
        
        loss_reduction = (losses[0] - losses[-1]) / losses[0] * 100
        ade_improvement = (ades[0] - ades[-1]) / ades[0] * 100
        final_ade = ades[-1]
        
        client_performance[client] = [loss_reduction, ade_improvement, 1/final_ade]  # Higher is better for final
    
    # Create grouped bar chart
    x = np.arange(len(clients))
    width = 0.25
    
    for i, metric in enumerate(['Loss Reduction %', 'ADE Improvement %']):
        values = [client_performance[client][i] for client in clients]
        ax.bar(x + i*width, values, width, label=metric, alpha=0.8)
    
    ax.set_xlabel('Clients')
    ax.set_ylabel('Improvement Percentage')
    ax.set_title('Learning Progress Summary')
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(clients)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save plot
    save_path = os.path.join(experiment_dir, 'plots', 'comprehensive_weight_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comprehensive weight analysis saved to: {save_path}")
    
    # Print detailed statistics
    print_detailed_statistics(checkpoints, history, experiment_dir)


def print_detailed_statistics(checkpoints, history, experiment_dir):
    """Print detailed statistics about weight changes and training."""
    
    print("\n" + "="*80)
    print("DETAILED WEIGHT CHANGE AND TRAINING ANALYSIS")
    print("="*80)
    
    rounds = sorted(checkpoints.keys())
    
    if len(rounds) >= 2:
        # Compare first and last checkpoints
        first_round, last_round = rounds[0], rounds[-1]
        first_state = checkpoints[first_round]['model_state_dict']
        last_state = checkpoints[last_round]['model_state_dict']
        
        print(f"Comparing Round {first_round} vs Round {last_round}:")
        print("-" * 50)
        
        total_params = 0
        total_change = 0
        layer_changes = defaultdict(list)
        
        for key in first_state.keys():
            if key in last_state:
                diff = torch.norm(first_state[key] - last_state[key]).item()
                param_count = first_state[key].numel()
                
                total_params += param_count
                total_change += diff
                
                # Categorize by layer type
                if 'embedding' in key.lower():
                    layer_changes['Embedding'].append(diff)
                elif 'transformer' in key.lower():
                    layer_changes['Transformer'].append(diff)
                elif 'gcn' in key.lower():
                    layer_changes['GCN'].append(diff)
                elif 'attention' in key.lower() or 'attn' in key.lower():
                    layer_changes['Attention'].append(diff)
                else:
                    layer_changes['Other'].append(diff)
        
        print(f"Total Parameters: {total_params:,}")
        print(f"Total Weight Change: {total_change:.6f}")
        print(f"Average Change per Parameter: {total_change/len(first_state):.6f}")
        
        print(f"\nWeight Changes by Layer Type:")
        for layer_type, changes in layer_changes.items():
            if changes:
                avg_change = np.mean(changes)
                max_change = np.max(changes)
                print(f"  {layer_type}: Avg={avg_change:.6f}, Max={max_change:.6f}, Count={len(changes)}")
    
    # Training progress analysis
    print(f"\nTraining Progress Analysis:")
    print("-" * 30)
    
    clients = list(history['clients'].keys())
    
    for client in clients:
        losses = history['clients'][client]['train_losses']
        ades = history['clients'][client]['val_ade']
        
        loss_reduction = (losses[0] - losses[-1]) / losses[0] * 100
        ade_improvement = (ades[0] - ades[-1]) / ades[0] * 100
        
        print(f"{client.upper()}:")
        print(f"  Loss: {losses[0]:.6f} → {losses[-1]:.6f} ({loss_reduction:+.1f}%)")
        print(f"  ADE:  {ades[0]:.4f} → {ades[-1]:.4f} ({ade_improvement:+.1f}%)")
    
    # Data distribution impact
    print(f"\nData Distribution Impact:")
    print("-" * 25)
    
    weights = history['aggregation_weights'][0]
    print("Aggregation weights (data-size based):")
    for client, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        print(f"  {client}: {weight:.1%}")
    
    print(f"\nNote: UNIV dominates with {weights['univ']:.1%} of aggregation weight")
    print("This may explain why smaller clients show limited improvement.")
    
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Analyze model weight changes across federated rounds")
    parser.add_argument("--exp_dir", type=str, default="results/federated_exp_20250824_003533",
                        help="Path to experiment result directory")
    args = parser.parse_args()

    experiment_dir = args.exp_dir
    if not os.path.isabs(experiment_dir) and not os.path.exists(experiment_dir):
        alt_path = os.path.join(project_root, experiment_dir)
        if os.path.exists(alt_path):
            experiment_dir = alt_path

    if not os.path.exists(experiment_dir):
        print(f"❌ Experiment directory not found: {experiment_dir}")
        return
    
    print(f"Creating comprehensive weight change analysis for: {experiment_dir}")
    create_comprehensive_weight_analysis(experiment_dir)


if __name__ == '__main__':
    main()
