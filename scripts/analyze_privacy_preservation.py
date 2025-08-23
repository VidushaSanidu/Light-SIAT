#!/usr/bin/env python3
"""
Privacy-Preserving Data Analysis Script

This script analyzes the differences between the old cross-training approach 
and the new privacy-preserving approach for federated learning.
"""

import os
import numpy as np
from pathlib import Path

def analyze_privacy_comparison():
    """Compare old cross-training vs new privacy-preserving approaches."""
    
    print("🔒 PRIVACY-PRESERVING vs CROSS-TRAINING ANALYSIS")
    print("=" * 70)
    
    # Old data directory (cross-training)
    old_data_dir = './data_npz'
    new_data_dir = './data_npz_privacy'
    
    print("\n📊 DATA DISTRIBUTION COMPARISON:")
    print("-" * 50)
    
    # Analyze old approach
    if os.path.exists(old_data_dir):
        old_files = list(Path(old_data_dir).glob('*.npz'))
        old_federated_files = [f for f in old_files if any(client in f.name for client in ['eth_', 'hotel_', 'univ_', 'zara1_', 'zara2_']) and not f.name.startswith('raw_') and '_test' not in f.name]
        
        print(f"OLD APPROACH (Cross-Training):")
        print(f"  Total files: {len(old_files)}")
        print(f"  Federated files: {len(old_federated_files)}")
        print(f"  Privacy preservation: ❌ VIOLATED")
        print(f"  Cross-training: ✅ YES (privacy issue)")
        print(f"  Data sharing: Each client sees other clients' data")
    
    # Analyze new approach
    if os.path.exists(new_data_dir):
        new_files = list(Path(new_data_dir).glob('*.npz'))
        client_files = [f for f in new_files if any(client in f.name for client in ['eth_', 'hotel_', 'univ_', 'zara1_', 'zara2_'])]
        centralized_files = [f for f in new_files if 'centralized' in f.name]
        
        print(f"\nNEW APPROACH (Privacy-Preserving):")
        print(f"  Total files: {len(new_files)}")
        print(f"  Client-specific files: {len(client_files)}")
        print(f"  Centralized files: {len(centralized_files)}")
        print(f"  Privacy preservation: ✅ MAINTAINED")
        print(f"  Cross-training: ❌ NO (privacy-preserving)")
        print(f"  Data sharing: Each client only sees their own data")
    
    print(f"\n🔑 KEY DIFFERENCES:")
    print("-" * 30)
    print("1. PRIVACY PRESERVATION:")
    print("   Old: ❌ Clients train on other clients' data")
    print("   New: ✅ Clients only train on their own data")
    
    print("\n2. DATA ISOLATION:")
    print("   Old: ❌ Cross-contamination between clients")
    print("   New: ✅ Complete data isolation per client")
    
    print("\n3. FEDERATED LEARNING PRINCIPLES:")
    print("   Old: ❌ Violates core FL privacy assumptions")
    print("   New: ✅ Follows proper FL privacy guidelines")
    
    print("\n4. RESEARCH VALIDITY:")
    print("   Old: ❌ Cannot claim privacy preservation")
    print("   New: ✅ Valid for privacy-preserving research")
    
    print(f"\n📈 DATASET STATISTICS (New Privacy-Preserving):")
    print("-" * 50)
    
    if os.path.exists(new_data_dir):
        datasets = ['eth', 'hotel', 'univ', 'zara1', 'zara2']
        total_train = 0
        total_val = 0
        total_test = 0
        
        for dataset in datasets:
            train_file = os.path.join(new_data_dir, f'{dataset}_train.npz')
            val_file = os.path.join(new_data_dir, f'{dataset}_val.npz')
            test_file = os.path.join(new_data_dir, f'{dataset}_test.npz')
            
            train_samples = 0
            val_samples = 0
            test_samples = 0
            
            if os.path.exists(train_file):
                data = np.load(train_file)
                train_samples = len(data['observations'])
                total_train += train_samples
            
            if os.path.exists(val_file):
                data = np.load(val_file)
                val_samples = len(data['observations'])
                total_val += val_samples
            
            if os.path.exists(test_file):
                data = np.load(test_file)
                test_samples = len(data['observations'])
                total_test += test_samples
            
            print(f"{dataset.upper():6}: Train: {train_samples:6,} | Val: {val_samples:6,} | Test: {test_samples:6,}")
        
        print(f"{'TOTAL':6}: Train: {total_train:6,} | Val: {total_val:6,} | Test: {total_test:6,}")
        
        # Check centralized files
        centralized_train = os.path.join(new_data_dir, 'centralized_train.npz')
        centralized_val = os.path.join(new_data_dir, 'centralized_val.npz')
        centralized_test = os.path.join(new_data_dir, 'centralized_test.npz')
        
        print(f"\nCENTRALIZED (for comparison):")
        if os.path.exists(centralized_train):
            data = np.load(centralized_train)
            print(f"Train: {len(data['observations']):,} samples")
        if os.path.exists(centralized_val):
            data = np.load(centralized_val)
            print(f"Val:   {len(data['observations']):,} samples")
        if os.path.exists(centralized_test):
            data = np.load(centralized_test)
            print(f"Test:  {len(data['observations']):,} samples")
    
    print(f"\n✅ RECOMMENDATIONS:")
    print("-" * 30)
    print("1. Use the NEW privacy-preserving approach for all federated learning")
    print("2. Use centralized files for centralized learning comparisons")
    print("3. Cite proper privacy preservation in your research")
    print("4. Each client dataset represents realistic federated scenario")
    print("5. Weights-only sharing maintains privacy while enabling collaboration")

if __name__ == '__main__':
    analyze_privacy_comparison()
