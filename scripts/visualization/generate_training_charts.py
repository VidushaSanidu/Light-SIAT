#!/usr/bin/env python3
"""
Generate table and charts for ADE and FDE from federated training log
"""

import os
import sys
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def parse_training_log(log_file_path):
    """Parse the training log file and extract ADE and FDE values"""
    
    with open(log_file_path, 'r') as file:
        content = file.read()
    
    # Extract rounds data using regex
    rounds_data = []
    
    # Split content by rounds
    round_sections = re.split(r'ROUND (\d+)/\d+', content)[1:]  # Skip first empty element
    
    for i in range(0, len(round_sections), 2):
        if i + 1 < len(round_sections):
            round_num = int(round_sections[i])
            round_content = round_sections[i + 1]
            
            # Extract client data from each round - more flexible pattern
            client_blocks = re.split(r'Client (\w+):', round_content)[1:]  # Skip first empty element
            
            for j in range(0, len(client_blocks), 2):
                if j + 1 < len(client_blocks):
                    client_name = client_blocks[j]
                    client_data = client_blocks[j + 1]
                    
                    # Extract metrics with more flexible patterns
                    train_loss_match = re.search(r'Train Loss:\s*([\d.]+)', client_data)
                    val_ade_match = re.search(r'Val ADE:\s*([\d.]+)', client_data)
                    val_fde_match = re.search(r'Val FDE:\s*([\d.]+)', client_data)
                    data_size_match = re.search(r'Data Size:\s*(\d+)', client_data)
                    
                    if all([train_loss_match, val_ade_match, val_fde_match, data_size_match]):
                        rounds_data.append({
                            'Round': round_num,
                            'Client': client_name,
                            'Train_Loss': float(train_loss_match.group(1)),
                            'Val_ADE': float(val_ade_match.group(1)),
                            'Val_FDE': float(val_fde_match.group(1)),
                            'Data_Size': int(data_size_match.group(1))
                        })
    
    df = pd.DataFrame(rounds_data)
    print(f"Parsed {len(df)} records for {df['Client'].nunique() if not df.empty else 0} clients across {df['Round'].nunique() if not df.empty else 0} rounds")
    if df.empty:
        print("Warning: No data was parsed. Check the log file format.")
    else:
        print("Sample data:")
        print(df.head())
    
    return df

def create_summary_table(df):
    """Create a summary table with statistics"""
    
    if df.empty:
        print("Cannot create summary table - no data available")
        return pd.DataFrame()
    
    # Calculate summary statistics for each client
    summary_stats = df.groupby('Client').agg({
        'Val_ADE': ['mean', 'std', 'min', 'max'],
        'Val_FDE': ['mean', 'std', 'min', 'max'],
        'Train_Loss': ['mean', 'std', 'min', 'max'],
        'Data_Size': 'first'
    }).round(4)
    
    # Flatten column names
    summary_stats.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary_stats.columns]
    
    # Final round performance
    final_round = df[df['Round'] == df['Round'].max()]
    final_performance = final_round.set_index('Client')[['Val_ADE', 'Val_FDE', 'Train_Loss']]
    final_performance.columns = ['Final_ADE', 'Final_FDE', 'Final_Loss']
    
    # Combine tables
    combined_table = pd.concat([summary_stats, final_performance], axis=1)
    
    return combined_table

def plot_ade_fde_charts(df, output_dir):
    """Generate ADE and FDE charts"""
    
    if df.empty:
        print("Cannot create charts - no data available")
        return
    
    # Set style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Federated Training: ADE and FDE Performance', fontsize=16, fontweight='bold')
    
    # ADE over rounds by client
    ax1 = axes[0, 0]
    for client in df['Client'].unique():
        client_data = df[df['Client'] == client]
        ax1.plot(client_data['Round'], client_data['Val_ADE'], 
                marker='o', linewidth=2, markersize=6, label=client)
    
    ax1.set_title('Average Displacement Error (ADE) by Round', fontweight='bold')
    ax1.set_xlabel('Round')
    ax1.set_ylabel('ADE')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # FDE over rounds by client
    ax2 = axes[0, 1]
    for client in df['Client'].unique():
        client_data = df[df['Client'] == client]
        ax2.plot(client_data['Round'], client_data['Val_FDE'], 
                marker='s', linewidth=2, markersize=6, label=client)
    
    ax2.set_title('Final Displacement Error (FDE) by Round', fontweight='bold')
    ax2.set_xlabel('Round')
    ax2.set_ylabel('FDE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Box plot for ADE distribution by client
    ax3 = axes[1, 0]
    ade_data = [df[df['Client'] == client]['Val_ADE'].values for client in df['Client'].unique()]
    box_plot = ax3.boxplot(ade_data, labels=df['Client'].unique(), patch_artist=True)
    
    # Color the boxes
    colors = sns.color_palette("husl", len(box_plot['boxes']))
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_title('ADE Distribution by Client', fontweight='bold')
    ax3.set_ylabel('ADE')
    ax3.grid(True, alpha=0.3)
    
    # Box plot for FDE distribution by client
    ax4 = axes[1, 1]
    fde_data = [df[df['Client'] == client]['Val_FDE'].values for client in df['Client'].unique()]
    box_plot2 = ax4.boxplot(fde_data, labels=df['Client'].unique(), patch_artist=True)
    
    # Color the boxes
    for patch, color in zip(box_plot2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax4.set_title('FDE Distribution by Client', fontweight='bold')
    ax4.set_ylabel('FDE')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_path = Path(output_dir) / 'ade_fde_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Charts saved to: {output_path}")
    
    # Create additional detailed charts
    create_detailed_charts(df, output_dir)
    
    plt.show()

def create_detailed_charts(df, output_dir):
    """Create additional detailed charts"""
    
    if df.empty:
        print("Cannot create detailed charts - no data available")
        return
    
    # Chart 1: Training Loss vs Performance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Training Loss over rounds
    for client in df['Client'].unique():
        client_data = df[df['Client'] == client]
        ax1.semilogy(client_data['Round'], client_data['Train_Loss'], 
                    marker='o', linewidth=2, markersize=6, label=client)
    
    ax1.set_title('Training Loss by Round (Log Scale)', fontweight='bold')
    ax1.set_xlabel('Round')
    ax1.set_ylabel('Training Loss (log scale)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Correlation between ADE and FDE
    for client in df['Client'].unique():
        client_data = df[df['Client'] == client]
        ax2.scatter(client_data['Val_ADE'], client_data['Val_FDE'], 
                   s=60, alpha=0.7, label=client)
    
    ax2.set_title('ADE vs FDE Correlation', fontweight='bold')
    ax2.set_xlabel('ADE')
    ax2.set_ylabel('FDE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add correlation line
    ax2.plot([df['Val_ADE'].min(), df['Val_ADE'].max()], 
             [df['Val_FDE'].min(), df['Val_FDE'].max()], 
             'k--', alpha=0.5, label='y=x reference')
    
    plt.tight_layout()
    
    # Save the detailed plot
    detailed_path = Path(output_dir) / 'detailed_analysis.png'
    plt.savefig(detailed_path, dpi=300, bbox_inches='tight')
    print(f"Detailed charts saved to: {detailed_path}")
    plt.show()

def main():
    """Main function to run the analysis"""
    default_log = project_root / "results/federated_exp_20250824_003533/logs/training_log.txt"
    default_out = project_root / "results/federated_exp_20250824_003533/analysis"

    parser = argparse.ArgumentParser(description="Generate ADE/FDE tables and charts from training log")
    parser.add_argument("--log_file", type=str, default=str(default_log),
                        help="Path to training_log.txt")
    parser.add_argument("--output_dir", type=str, default=str(default_out),
                        help="Output directory for generated charts and csv tables")
    args = parser.parse_args()

    log_file = Path(args.log_file)
    output_dir = Path(args.output_dir)

    if not log_file.is_file():
        print(f"❌ Training log file not found: {log_file}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Parsing training log...")
    df = parse_training_log(str(log_file))
    
    print("\nCreating summary table...")
    summary_table = create_summary_table(df)
    
    if not summary_table.empty:
        # Save summary table
        table_path = Path(output_dir) / 'training_summary_table.csv'
        summary_table.to_csv(table_path)
        print(f"Summary table saved to: {table_path}")
        
        # Display the table
        print("\n" + "="*80)
        print("TRAINING SUMMARY TABLE")
        print("="*80)
        print(summary_table.to_string())
        print("="*80)
    
    # Save detailed data
    if not df.empty:
        detailed_data_path = Path(output_dir) / 'detailed_training_data.csv'
        df.to_csv(detailed_data_path, index=False)
        print(f"Detailed data saved to: {detailed_data_path}")
    
    print("\nGenerating charts...")
    plot_ade_fde_charts(df, output_dir)
    
    if not df.empty:
        # Performance summary by round
        print("\n" + "="*60)
        print("FINAL ROUND PERFORMANCE")
        print("="*60)
        final_round = df[df['Round'] == df['Round'].max()]
        final_summary = final_round[['Client', 'Val_ADE', 'Val_FDE', 'Train_Loss']].round(4)
        print(final_summary.to_string(index=False))
        
        # Best performing clients
        print("\n" + "="*60)
        print("BEST PERFORMING CLIENTS")
        print("="*60)
        best_ade = df.loc[df.groupby('Client')['Val_ADE'].idxmin()]
        best_fde = df.loc[df.groupby('Client')['Val_FDE'].idxmin()]
        
        print("Best ADE per client:")
        print(best_ade[['Client', 'Round', 'Val_ADE']].to_string(index=False))
        print("\nBest FDE per client:")
        print(best_fde[['Client', 'Round', 'Val_FDE']].to_string(index=False))
    
    print(f"\nAnalysis complete! All outputs saved to: {output_dir}")

if __name__ == "__main__":
    main()
