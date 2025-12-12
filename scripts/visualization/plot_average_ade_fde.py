#!/usr/bin/env python3
"""
Script to generate a focused Average ADE and FDE graph from the centralized training report.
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

def plot_average_ade_fde(data, output_dir):
    """Create and save a focused average ADE and FDE graph."""
    
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    epochs = data['epochs']
    
    # Filter out NaN values
    valid_avg_epochs = [e for e, v in zip(epochs, data['avg_ADE']) if not np.isnan(v)]
    valid_avg_ade = [v for v in data['avg_ADE'] if not np.isnan(v)]
    valid_avg_fde = [v for v in data['avg_FDE'] if not np.isnan(v)]
    
    # Set up the plotting style
    plt.style.use('default')
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Plot average ADE and FDE
    plt.plot(valid_avg_epochs, valid_avg_ade, marker='o', linewidth=3, markersize=8,
             label='Average ADE', color='#2E86AB', alpha=0.9)
    plt.plot(valid_avg_epochs, valid_avg_fde, marker='s', linewidth=3, markersize=8,
             label='Average FDE', color='#A23B72', alpha=0.9)
    
    # Customize the plot
    plt.title('Average ADE and FDE Training Curves\nCentralized Training Results', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Error Value', fontsize=14)
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Set axis limits
    plt.xlim(0.5, max(valid_avg_epochs) + 0.5)
    plt.ylim(0, max(max(valid_avg_ade), max(valid_avg_fde)) * 1.1)
    
    # Add annotations for best values
    best_ade_idx = np.argmin(valid_avg_ade)
    best_fde_idx = np.argmin(valid_avg_fde)
    
    # Annotate best ADE
    plt.annotate(f'Best ADE: {valid_avg_ade[best_ade_idx]:.4f}\nEpoch {valid_avg_epochs[best_ade_idx]}',
                xy=(valid_avg_epochs[best_ade_idx], valid_avg_ade[best_ade_idx]),
                xytext=(valid_avg_epochs[best_ade_idx] + 1.5, valid_avg_ade[best_ade_idx] + 0.05),
                arrowprops=dict(arrowstyle='->', color='#2E86AB', alpha=0.7),
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='#2E86AB', alpha=0.1))
    
    # Annotate best FDE
    plt.annotate(f'Best FDE: {valid_avg_fde[best_fde_idx]:.4f}\nEpoch {valid_avg_epochs[best_fde_idx]}',
                xy=(valid_avg_epochs[best_fde_idx], valid_avg_fde[best_fde_idx]),
                xytext=(valid_avg_epochs[best_fde_idx] + 1.5, valid_avg_fde[best_fde_idx] + 0.08),
                arrowprops=dict(arrowstyle='->', color='#A23B72', alpha=0.7),
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='#A23B72', alpha=0.1))
    
    plt.tight_layout()
    
    # Save the plot
    output_file = output_dir / 'average_ade_fde_curves.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Average ADE/FDE graph saved to: {output_file}")
    
    plt.show()
    
    return output_file

def main():
    default_report = project_root / "results/centralized/centralized_centralized_20250824_192436/report.txt"
    default_out = project_root / "results/centralized/centralized_centralized_20250824_192436/"

    parser = argparse.ArgumentParser(description="Generate Average ADE/FDE graph from training report")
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
    
    # Create and save the average graph
    output_file = plot_average_ade_fde(data, output_dir)
    
    print(f"\nAverage ADE/FDE graph successfully generated!")

if __name__ == "__main__":
    main()
