#!/usr/bin/env python3
"""
Script to generate ADE and FDE graphs from the centralized training report.
"""

import os
import sys
import re
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def parse_report_file(file_path):
    """Parse the training report file and extract ADE and FDE values."""
    
    data = {
        'epochs': [],
        'ETH': {'ADE': [], 'FDE': []},
        'HOTEL': {'ADE': [], 'FDE': []},
        'UNIV': {'ADE': [], 'FDE': []},
        'ZARA1': {'ADE': [], 'FDE': []},
        'ZARA2': {'ADE': [], 'FDE': []},
        'avg_ADE': [],
        'avg_FDE': []
    }
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Split by epochs
    epoch_pattern = r'Epoch (\d+)/\d+'
    epochs = re.split(epoch_pattern, content)
    
    # Process each epoch
    for i in range(1, len(epochs), 2):
        epoch_num = int(epochs[i])
        epoch_content = epochs[i + 1]
        
        data['epochs'].append(epoch_num)
        
        # Extract metrics for each dataset
        datasets = ['ETH', 'HOTEL', 'UNIV', 'ZARA1', 'ZARA2']
        epoch_ade_values = []
        epoch_fde_values = []
        
        for dataset in datasets:
            # Pattern to match: DATASET Val - ADE: value, FDE: value
            pattern = f'{dataset} Val - ADE: ([0-9.]+), FDE: ([0-9.]+)'
            match = re.search(pattern, epoch_content)
            
            if match:
                ade_val = float(match.group(1))
                fde_val = float(match.group(2))
                data[dataset]['ADE'].append(ade_val)
                data[dataset]['FDE'].append(fde_val)
                epoch_ade_values.append(ade_val)
                epoch_fde_values.append(fde_val)
            else:
                # If dataset not found, append NaN
                data[dataset]['ADE'].append(np.nan)
                data[dataset]['FDE'].append(np.nan)
        
        # Calculate average ADE and FDE for this epoch
        if epoch_ade_values and epoch_fde_values:
            data['avg_ADE'].append(np.mean(epoch_ade_values))
            data['avg_FDE'].append(np.mean(epoch_fde_values))
        else:
            data['avg_ADE'].append(np.nan)
            data['avg_FDE'].append(np.nan)
    
    return data

def plot_ade_fde_graphs(data, output_dir):
    """Create and save ADE and FDE graphs."""
    
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    epochs = data['epochs']
    datasets = ['ETH', 'HOTEL', 'UNIV', 'ZARA1', 'ZARA2']
    
    # Set up the plotting style
    plt.style.use('default')
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot ADE
    ax1.set_title('Average Displacement Error (ADE) per Dataset', fontsize=14, fontweight='bold')
    for i, dataset in enumerate(datasets):
        ade_values = data[dataset]['ADE']
        # Filter out NaN values
        valid_epochs = [e for e, v in zip(epochs, ade_values) if not np.isnan(v)]
        valid_ade = [v for v in ade_values if not np.isnan(v)]
        
        if valid_ade:
            ax1.plot(valid_epochs, valid_ade, marker='o', linewidth=2, markersize=4,
                    label=dataset, color=colors[i], alpha=0.8)
    
    # Plot average ADE
    valid_avg_epochs = [e for e, v in zip(epochs, data['avg_ADE']) if not np.isnan(v)]
    valid_avg_ade = [v for v in data['avg_ADE'] if not np.isnan(v)]
    if valid_avg_ade:
        ax1.plot(valid_avg_epochs, valid_avg_ade, marker='s', linewidth=3, markersize=6,
                label='Average', color='black', alpha=0.9, linestyle='--')
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('ADE Value', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(left=0)
    ax1.set_ylim(bottom=0)
    
    # Plot FDE
    ax2.set_title('Final Displacement Error (FDE) per Dataset', fontsize=14, fontweight='bold')
    for i, dataset in enumerate(datasets):
        fde_values = data[dataset]['FDE']
        # Filter out NaN values
        valid_epochs = [e for e, v in zip(epochs, fde_values) if not np.isnan(v)]
        valid_fde = [v for v in fde_values if not np.isnan(v)]
        
        if valid_fde:
            ax2.plot(valid_epochs, valid_fde, marker='o', linewidth=2, markersize=4,
                    label=dataset, color=colors[i], alpha=0.8)
    
    # Plot average FDE
    valid_avg_fde = [v for v in data['avg_FDE'] if not np.isnan(v)]
    if valid_avg_fde:
        ax2.plot(valid_avg_epochs, valid_avg_fde, marker='s', linewidth=3, markersize=6,
                label='Average', color='black', alpha=0.9, linestyle='--')
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('FDE Value', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(left=0)
    ax2.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    # Save the plot
    output_file = output_dir / 'ade_fde_training_curves.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph saved to: {output_file}")
    
    # Show summary statistics
    print("\n=== SUMMARY STATISTICS ===")
    print(f"Training completed epochs: {len(epochs)}")
    print(f"Final epoch: {max(epochs)}")
    
    if valid_avg_ade and valid_avg_fde:
        print(f"\nFinal Average ADE: {valid_avg_ade[-1]:.6f}")
        print(f"Final Average FDE: {valid_avg_fde[-1]:.6f}")
        print(f"Best Average ADE: {min(valid_avg_ade):.6f} (Epoch {valid_avg_epochs[np.argmin(valid_avg_ade)]})")
        print(f"Best Average FDE: {min(valid_avg_fde):.6f} (Epoch {valid_avg_epochs[np.argmin(valid_avg_fde)]})")
    
    print("\nFinal ADE per dataset:")
    for dataset in datasets:
        ade_values = data[dataset]['ADE']
        valid_ade = [v for v in ade_values if not np.isnan(v)]
        if valid_ade:
            print(f"  {dataset}: {valid_ade[-1]:.6f}")
    
    print("\nFinal FDE per dataset:")
    for dataset in datasets:
        fde_values = data[dataset]['FDE']
        valid_fde = [v for v in fde_values if not np.isnan(v)]
        if valid_fde:
            print(f"  {dataset}: {valid_fde[-1]:.6f}")
    
    plt.show()
    
    return output_file

def main():
    default_report = project_root / "results/centralized/centralized_centralized_20250824_192436/report.txt"
    default_out = project_root / "results/centralized/centralized_centralized_20250824_192436/"

    parser = argparse.ArgumentParser(description="Generate ADE and FDE graphs from training report")
    parser.add_argument("--report_file", type=str, default=str(default_report),
                        help="Path to centralized training report.txt")
    parser.add_argument("--output_dir", type=str, default=str(default_out),
                        help="Output directory to save generated plots")
    args = parser.parse_args()

    report_file = Path(args.report_file)
    output_dir = Path(args.output_dir)
    
    if not report_file.is_file():
        print(f"❌ Report file not found: {report_file}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Parsing report file: {report_file}")
    
    # Parse the data
    data = parse_report_file(str(report_file))
    
    # Create and save the graphs
    output_file = plot_ade_fde_graphs(data, str(output_dir))
    
    print(f"\nGraphs successfully generated and saved to: {output_file}")

if __name__ == "__main__":
    main()
