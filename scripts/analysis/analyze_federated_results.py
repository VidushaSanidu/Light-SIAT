#!/usr/bin/env python3
"""
Federated Learning Results Analysis Script

This script provides utilities to analyze and visualize results from federated learning experiments.
It can load experiment results and generate additional analysis plots and summaries.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import argparse
from typing import Dict

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_experiment_results(exp_dir: str) -> Dict:
    """Load experiment results from directory."""
    results_path = os.path.join(exp_dir, 'evaluation', 'final_evaluation.json')
    
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    return results


def load_data_analysis(exp_dir: str) -> Dict:
    """Load data distribution analysis."""
    data_path = os.path.join(exp_dir, 'data_analysis', 'client_data_distribution.json')
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data analysis file not found: {data_path}")
    
    with open(data_path, 'r') as f:
        data_analysis = json.load(f)
    
    return data_analysis


def create_data_distribution_plots(data_analysis: Dict, save_dir: str):
    """Create plots showing data distribution across clients."""
    
    # Extract data for plotting
    clients = list(data_analysis['clients'].keys())
    train_samples = [data_analysis['clients'][c]['train_samples'] for c in clients]
    val_samples = [data_analysis['clients'][c]['val_samples'] for c in clients]
    train_percentages = [data_analysis['data_distribution'][c]['train_percentage'] for c in clients]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Training samples bar chart
    ax = axes[0, 0]
    bars = ax.bar(clients, train_samples, color='skyblue', edgecolor='navy', alpha=0.7)
    ax.set_title('Training Samples per Client', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples')
    ax.set_xlabel('Client')
    
    # Add value labels on bars
    for bar, val in zip(bars, train_samples):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(train_samples)*0.01,
                f'{val:,}', ha='center', va='bottom', fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    
    # 2. Validation samples bar chart
    ax = axes[0, 1]
    bars = ax.bar(clients, val_samples, color='lightcoral', edgecolor='darkred', alpha=0.7)
    ax.set_title('Validation Samples per Client', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples')
    ax.set_xlabel('Client')
    
    # Add value labels on bars
    for bar, val in zip(bars, val_samples):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(val_samples)*0.01,
                f'{val:,}', ha='center', va='bottom', fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    
    # 3. Training data distribution pie chart
    ax = axes[1, 0]
    colors = plt.cm.Set3(np.linspace(0, 1, len(clients)))
    wedges, texts, autotexts = ax.pie(train_percentages, labels=clients, autopct='%1.1f%%',
                                     colors=colors, startangle=90)
    ax.set_title('Training Data Distribution', fontsize=14, fontweight='bold')
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_fontweight('bold')
    
    # 4. Stacked bar chart (train + val)
    ax = axes[1, 1]
    width = 0.6
    x_pos = np.arange(len(clients))
    
    bars1 = ax.bar(x_pos, train_samples, width, label='Training', color='skyblue', alpha=0.8)
    bars2 = ax.bar(x_pos, val_samples, width, bottom=train_samples, label='Validation', 
                   color='lightcoral', alpha=0.8)
    
    ax.set_title('Total Samples per Client (Train + Val)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples')
    ax.set_xlabel('Client')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(clients)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add total labels
    for i, (train, val) in enumerate(zip(train_samples, val_samples)):
        total = train + val
        ax.text(i, total + max(train_samples)*0.02, f'{total:,}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Federated Learning - Client Data Distribution Analysis', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(save_dir, 'data_distribution_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Data distribution plots saved to: {plot_path}")


def create_performance_comparison_plots(results: Dict, save_dir: str):
    """Create plots comparing client performance."""
    
    # Extract final evaluation results
    clients = [k for k in results['final_evaluation'].keys() if k != 'overall']
    ade_values = [results['final_evaluation'][c]['ade'] for c in clients]
    fde_values = [results['final_evaluation'][c]['fde'] for c in clients]
    sample_counts = [results['final_evaluation'][c]['samples'] for c in clients]
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. ADE comparison
    ax = axes[0, 0]
    bars = ax.bar(clients, ade_values, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
    ax.set_title('Final ADE per Client', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Displacement Error (ADE)')
    ax.set_xlabel('Client')
    
    # Add value labels
    for bar, val in zip(bars, ade_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(ade_values)*0.01,
                f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Add overall average line
    overall_ade = results['final_evaluation']['overall']['ade']
    ax.axhline(y=overall_ade, color='red', linestyle='--', linewidth=2, 
               label=f'Overall: {overall_ade:.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. FDE comparison
    ax = axes[0, 1]
    bars = ax.bar(clients, fde_values, color='lightsalmon', edgecolor='darkred', alpha=0.7)
    ax.set_title('Final FDE per Client', fontsize=14, fontweight='bold')
    ax.set_ylabel('Final Displacement Error (FDE)')
    ax.set_xlabel('Client')
    
    # Add value labels
    for bar, val in zip(bars, fde_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(fde_values)*0.01,
                f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Add overall average line
    overall_fde = results['final_evaluation']['overall']['fde']
    ax.axhline(y=overall_fde, color='red', linestyle='--', linewidth=2, 
               label=f'Overall: {overall_fde:.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Performance vs Sample Size scatter plot
    ax = axes[1, 0]
    scatter = ax.scatter(sample_counts, ade_values, c=fde_values, s=100, 
                        alpha=0.7, cmap='viridis', edgecolors='black')
    
    # Add client labels
    for i, client in enumerate(clients):
        ax.annotate(client, (sample_counts[i], ade_values[i]), 
                   xytext=(5, 5), textcoords='offset points', fontweight='bold')
    
    ax.set_xlabel('Number of Validation Samples')
    ax.set_ylabel('ADE')
    ax.set_title('ADE vs Sample Size (colored by FDE)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('FDE', rotation=270, labelpad=15)
    
    # 4. Training progress comparison (if available)
    if 'history' in results:
        ax = axes[1, 1]
        history = results['history']
        rounds = history['global_rounds']
        
        for client in clients:
            if client in history['clients']:
                client_data = history['clients'][client]
                ax.plot(rounds, client_data['val_ade'], marker='o', label=client, linewidth=2)
        
        ax.set_xlabel('Global Round')
        ax.set_ylabel('Validation ADE')
        ax.set_title('ADE Progress During Training', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Training history\nnot available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('Training Progress', fontsize=14, fontweight='bold')
    
    plt.suptitle('Federated Learning - Client Performance Analysis', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(save_dir, 'performance_comparison.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Performance comparison plots saved to: {plot_path}")


def generate_analysis_report(exp_dir: str):
    """Generate a comprehensive analysis report."""
    
    # Load data
    results = load_experiment_results(exp_dir)
    data_analysis = load_data_analysis(exp_dir)
    
    # Create analysis directory
    analysis_dir = os.path.join(exp_dir, 'analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    
    # Create plots
    create_data_distribution_plots(data_analysis, analysis_dir)
    create_performance_comparison_plots(results, analysis_dir)
    
    # Generate summary statistics
    clients = [k for k in results['final_evaluation'].keys() if k != 'overall']
    ade_values = [results['final_evaluation'][c]['ade'] for c in clients]
    fde_values = [results['final_evaluation'][c]['fde'] for c in clients]
    
    stats_summary = {
        'performance_statistics': {
            'ade': {
                'mean': np.mean(ade_values),
                'std': np.std(ade_values),
                'min': np.min(ade_values),
                'max': np.max(ade_values),
                'range': np.max(ade_values) - np.min(ade_values)
            },
            'fde': {
                'mean': np.mean(fde_values),
                'std': np.std(fde_values),
                'min': np.min(fde_values),
                'max': np.max(fde_values),
                'range': np.max(fde_values) - np.min(fde_values)
            }
        },
        'client_rankings': {
            'by_ade': sorted(zip(clients, ade_values), key=lambda x: x[1]),
            'by_fde': sorted(zip(clients, fde_values), key=lambda x: x[1])
        }
    }
    
    # Save statistics
    stats_path = os.path.join(analysis_dir, 'performance_statistics.json')
    with open(stats_path, 'w') as f:
        json.dump(stats_summary, f, indent=2, default=str)
    
    # Create analysis report
    report_path = os.path.join(analysis_dir, 'ANALYSIS_REPORT.txt')
    with open(report_path, 'w') as f:
        f.write("FEDERATED LEARNING EXPERIMENT ANALYSIS REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        # Experiment overview
        f.write("EXPERIMENT OVERVIEW\n")
        f.write("-" * 20 + "\n")
        config = results['config']
        f.write(f"Experiment: {config['experiment']['name']}\n")
        f.write(f"Completed: {results['completed_at']}\n")
        f.write(f"Global Rounds: {config['federated']['global_rounds']}\n")
        f.write(f"Clients: {len(clients)}\n\n")
        
        # Overall performance
        f.write("OVERALL PERFORMANCE\n")
        f.write("-" * 20 + "\n")
        overall = results['final_evaluation']['overall']
        f.write(f"Overall ADE: {overall['ade']:.4f}\n")
        f.write(f"Overall FDE: {overall['fde']:.4f}\n")
        f.write(f"Total Samples: {overall['samples']:,}\n\n")
        
        # Performance statistics
        f.write("PERFORMANCE STATISTICS\n")
        f.write("-" * 22 + "\n")
        ade_stats = stats_summary['performance_statistics']['ade']
        fde_stats = stats_summary['performance_statistics']['fde']
        
        f.write(f"ADE Statistics:\n")
        f.write(f"  Mean: {ade_stats['mean']:.4f}\n")
        f.write(f"  Std:  {ade_stats['std']:.4f}\n")
        f.write(f"  Min:  {ade_stats['min']:.4f}\n")
        f.write(f"  Max:  {ade_stats['max']:.4f}\n")
        f.write(f"  Range: {ade_stats['range']:.4f}\n\n")
        
        f.write(f"FDE Statistics:\n")
        f.write(f"  Mean: {fde_stats['mean']:.4f}\n")
        f.write(f"  Std:  {fde_stats['std']:.4f}\n")
        f.write(f"  Min:  {fde_stats['min']:.4f}\n")
        f.write(f"  Max:  {fde_stats['max']:.4f}\n")
        f.write(f"  Range: {fde_stats['range']:.4f}\n\n")
        
        # Client rankings
        f.write("CLIENT RANKINGS\n")
        f.write("-" * 15 + "\n")
        f.write("Best to Worst by ADE:\n")
        for i, (client, ade) in enumerate(stats_summary['client_rankings']['by_ade'], 1):
            f.write(f"  {i}. {client.upper()}: {ade:.4f}\n")
        
        f.write("\nBest to Worst by FDE:\n")
        for i, (client, fde) in enumerate(stats_summary['client_rankings']['by_fde'], 1):
            f.write(f"  {i}. {client.upper()}: {fde:.4f}\n")
        
        f.write(f"\nGenerated Files:\n")
        f.write(f"- data_distribution_analysis.png\n")
        f.write(f"- performance_comparison.png\n")
        f.write(f"- performance_statistics.json\n")
        f.write(f"- ANALYSIS_REPORT.txt\n")
    
    print(f"\nAnalysis completed! Results saved to: {analysis_dir}")
    print(f"Key files:")
    print(f"  - Analysis Report: {report_path}")
    print(f"  - Data Distribution: {os.path.join(analysis_dir, 'data_distribution_analysis.png')}")
    print(f"  - Performance Comparison: {os.path.join(analysis_dir, 'performance_comparison.png')}")


def main():
    parser = argparse.ArgumentParser(description='Analyze Federated Learning Results')
    parser.add_argument('experiment_dir', type=str, 
                       help='Path to experiment directory')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for analysis (default: exp_dir/analysis)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.experiment_dir):
        print(f"Error: Experiment directory not found: {args.experiment_dir}")
        return
    
    print(f"Analyzing experiment: {args.experiment_dir}")
    
    try:
        generate_analysis_report(args.experiment_dir)
        print("\n✅ Analysis completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        raise


if __name__ == '__main__':
    main()
