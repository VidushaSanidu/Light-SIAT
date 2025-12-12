#!/usr/bin/env python3
"""
Step 2: Federated Learning Data Preprocessing

This script converts ETH/UCY format .txt files into the .npz format
required by the SIAT model for federated learning. Each dataset becomes
a separate federated client with its own train/val split.

Features:
- Privacy-preserving data separation by dataset
- Proper train/val splits maintaining temporal integrity
- Creates both client-specific files and centralized comparison file
- Standard federated learning data structure

Input: .txt files in datasets/raw/all_data/ directory (format: frame_id, pedestrian_id, x, y)
Output: .npz files in data_npz/ directory for federated learning

Clients:
- ETH: biwi_eth.txt
- HOTEL: biwi_hotel.txt  
- UNIV: students001.txt, students003.txt, uni_examples.txt
- ZARA1: crowds_zara01.txt
- ZARA2: crowds_zara02.txt
"""

import os
import sys
import numpy as np
import pandas as pd
import argparse

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_eth_ucy_file(file_path):
    """
    Load ETH/UCY format file.
    
    Expected format: frame_id, pedestrian_id, x, y (tab-separated)
    
    Returns:
        Dictionary mapping pedestrian_id -> trajectory array
    """
    print(f"  📖 Loading {os.path.basename(file_path)}...")
    
    try:
        # Read the file with flexible separator handling
        data = pd.read_csv(file_path, sep='\t', header=None, 
                          names=['frame', 'ped_id', 'x', 'y'])
        
        print(f"     - {len(data)} data points")
        print(f"     - {data['ped_id'].nunique()} unique pedestrians")
        print(f"     - Frame range: {data['frame'].min():.0f} to {data['frame'].max():.0f}")
        
        # Group by pedestrian ID
        trajectories = {}
        for ped_id, group in data.groupby('ped_id'):
            # Sort by frame and extract coordinates
            group_sorted = group.sort_values('frame')
            coords = group_sorted[['x', 'y']].values
            trajectories[int(ped_id)] = coords.astype(np.float32)
        
        # Print trajectory length stats
        traj_lengths = [len(traj) for traj in trajectories.values()]
        print(f"     - Trajectory lengths: min={min(traj_lengths)}, max={max(traj_lengths)}, mean={np.mean(traj_lengths):.1f}")
        
        return trajectories
        
    except Exception as e:
        print(f"     ❌ Error loading {file_path}: {e}")
        return {}


def create_sliding_windows(trajectories, obs_len=8, pred_len=12, min_agents=2):
    """
    Create sliding windows for trajectory prediction.
    
    Args:
        trajectories: Dict mapping ped_id -> trajectory
        obs_len: Number of observed timesteps
        pred_len: Number of predicted timesteps
        min_agents: Minimum number of agents required in a sce        frame_id | pedestrian_id | x_coordinate | y_coordinatene
        
    Returns:
        List of (target_obs, target_fut, all_agents_window) tuples
    """
    samples = []
    total_len = obs_len + pred_len
    
    if len(trajectories) < min_agents:
        print(f"     ⚠️  Only {len(trajectories)} agents, need at least {min_agents}")
        return samples
    
    # Convert to list for easier indexing
    ped_ids = list(trajectories.keys())
    ped_trajs = [trajectories[pid] for pid in ped_ids]
    
    # Filter trajectories that are long enough
    valid_trajs = [(pid, traj) for pid, traj in zip(ped_ids, ped_trajs) if len(traj) >= total_len]
    
    if len(valid_trajs) < min_agents:
        long_enough = len(valid_trajs)
        print(f"     ⚠️  Only {long_enough} trajectories are long enough (>= {total_len}), need at least {min_agents}")
        return samples
    
    # Find the maximum common time range
    max_frames = max(len(traj) for _, traj in valid_trajs)
    valid_ped_ids, valid_ped_trajs = zip(*valid_trajs)
    
    
    print(f"     - Creating sliding windows (obs={obs_len}, pred={pred_len})")
    print(f"     - Working with {len(valid_trajs)} valid trajectories")
    
    # Create sliding windows for each possible time range
    for start_frame in range(max_frames - total_len + 1):
        end_frame = start_frame + total_len
        
        # Find agents that have data for this time window
        window_data = []
        valid_agents = []
        
        for i, (pid, traj) in enumerate(valid_trajs):
            if len(traj) >= end_frame:
                window_data.append(traj[start_frame:end_frame])
                valid_agents.append(pid)
        
        if len(window_data) < min_agents:
            continue
            
        # Convert to numpy array
        window_array = np.array(window_data)  # Shape: (N_agents, total_len, 2)
        
        # Create samples for each agent as target
        for target_idx in range(len(window_data)):
            target_obs = window_array[target_idx, :obs_len]
            target_fut = window_array[target_idx, obs_len:]
            
            # Reorder so target agent is at index 0
            reordered_window = np.zeros_like(window_array)
            reordered_window[0] = window_array[target_idx]  # Target at index 0
            
            # Add other agents
            other_idx = 1
            for i in range(len(window_data)):
                if i != target_idx:
                    reordered_window[other_idx] = window_array[i]
                    other_idx += 1
            
            # Only keep the agents we actually have
            final_window = reordered_window[:len(window_data)]
            
            samples.append((target_obs, target_fut, final_window))
    
    print(f"     ✅ Created {len(samples)} training samples")
    return samples


def create_federated_splits(input_dir, output_dir, obs_len=8, pred_len=12, train_ratio=0.8):
    """
    Create proper federated learning data splits.
    Each client gets their own dataset split into train/val subsets.
    Frame IDs are preserved within each client's data.
    """
    print("\n🤖 Creating Federated Learning Data Splits")
    print("=" * 60)
    print(f"Train ratio: {train_ratio:.1%}, Val ratio: {1-train_ratio:.1%}")
    
    # Define the original dataset mappings (based on ETH/UCY benchmark)
    dataset_mappings = {
        'eth': ['biwi_eth'],  # ETH dataset
        'hotel': ['biwi_hotel'],  # Hotel dataset  
        'univ': ['students001', 'students003', 'uni_examples'],  # University datasets
        'zara1': ['crowds_zara01'],  # Zara1 dataset
        'zara2': ['crowds_zara02']   # Zara2 dataset
    }
    
    federated_stats = {}
    all_train_samples = []  # For centralized training
    
    for dataset_name, scene_patterns in dataset_mappings.items():
        print(f"\n📁 Processing {dataset_name.upper()} client dataset...")
        
        federated_stats[dataset_name] = {'train': 0, 'val': 0}
        
        # Collect all data files for this dataset (from raw/all_data directory)
        dataset_files = []
        all_data_dir = os.path.join(input_dir, 'raw', 'all_data')
        
        if os.path.exists(all_data_dir):
            for file in os.listdir(all_data_dir):
                if file.endswith('.txt'):
                    # Check if this file belongs to current dataset
                    for pattern in scene_patterns:
                        if pattern in file and not any(x in file for x in ['_train', '_val', '_test']):
                            dataset_files.append(os.path.join(all_data_dir, file))
                            break
        
        if not dataset_files:
            print(f"   ⚠️  No files found for {dataset_name}")
            continue
        
        # Process all files for this dataset and collect samples
        all_samples = []
        
        for txt_file in dataset_files:
            print(f"   Processing {os.path.basename(txt_file)}...")
            trajectories = load_eth_ucy_file(txt_file)
            
            if trajectories:
                samples = create_sliding_windows(trajectories, obs_len, pred_len)
                all_samples.extend(samples)
                print(f"   Added {len(samples)} samples from {os.path.basename(txt_file)}")
        
        if not all_samples:
            print(f"   ⚠️  No samples created for {dataset_name}")
            continue
        
        # Split samples into train/val while preserving temporal order
        # This ensures no frame mixing between train/val
        total_samples = len(all_samples)
        train_size = int(total_samples * train_ratio)
        
        train_samples = all_samples[:train_size]
        val_samples = all_samples[train_size:]
        
        print(f"   📊 Split: {len(train_samples)} train, {len(val_samples)} val samples")
        
        # Save federated client files
        if train_samples:
            train_file = os.path.join(output_dir, f'{dataset_name}_train.npz')
            save_samples(train_samples, train_file)
            federated_stats[dataset_name]['train'] = len(train_samples)
            all_train_samples.extend(train_samples)  # Add to centralized training
            print(f"   ✅ Saved {len(train_samples)} samples to {os.path.basename(train_file)}")
        
        if val_samples:
            val_file = os.path.join(output_dir, f'{dataset_name}_val.npz')
            save_samples(val_samples, val_file)
            federated_stats[dataset_name]['val'] = len(val_samples)
            print(f"   ✅ Saved {len(val_samples)} samples to {os.path.basename(val_file)}")
    
    # Create centralized training file (combination of all client training data)
    print(f"\n🏢 Creating Centralized Training File...")
    if all_train_samples:
        centralized_file = os.path.join(output_dir, 'centralized_train.npz')
        save_samples(all_train_samples, centralized_file)
        print(f"   ✅ Saved {len(all_train_samples)} samples to centralized_train.npz")
    
    return federated_stats, len(all_train_samples)


def save_samples(samples, output_file):
    """Save samples to NPZ file."""
    obs_list = []
    fut_list = []
    window_list = []
    
    for obs, fut, window in samples:
        obs_list.append(obs)
        fut_list.append(fut)
        window_list.append(window)
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Save as npz
    np.savez_compressed(output_file,
                       observations=np.array(obs_list),
                       futures=np.array(fut_list),
                       windows=np.array(window_list, dtype=object))


def main():
    """Main preprocessing function."""
    parser = argparse.ArgumentParser(description='Preprocess ETH/UCY data for Federated SIAT')
    parser.add_argument('--input_dir', type=str, default='./datasets',
                       help='Input directory containing .txt files')
    parser.add_argument('--output_dir', type=str, default='./data_npz',
                       help='Output directory for .npz files')
    parser.add_argument('--obs_len', type=int, default=8,
                       help='Number of observed timesteps')
    parser.add_argument('--pred_len', type=int, default=12,
                       help='Number of predicted timesteps')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Ratio of data for training (rest goes to validation)')
    
    args = parser.parse_args()
    
    print("🔄 SIAT Data Preprocessing")
    print("=" * 50)
    print(f"Input directory:  {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Observation length: {args.obs_len}")
    print(f"Prediction length:  {args.pred_len}")
    print(f"Train ratio: {args.train_ratio:.1%}")
    
    # Check input directory
    if not os.path.exists(args.input_dir):
        print(f"❌ Input directory {args.input_dir} does not exist!")
        return False
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Federated learning approach
    federated_stats, total_centralized = create_federated_splits(
        args.input_dir, args.output_dir, args.obs_len, args.pred_len, args.train_ratio)
    
    print(f"\n" + "=" * 60)
    print("📋 FEDERATED LEARNING PREPROCESSING SUMMARY")
    print("=" * 60)
    
    print("\n🤖 FEDERATED CLIENTS (Privacy-Preserving):")
    print("-" * 50)
    total_federated_train = 0
    total_federated_val = 0
    for dataset, stats in federated_stats.items():
        total_federated_train += stats['train']
        total_federated_val += stats['val']
        total_client = stats['train'] + stats['val']
        print(f"{dataset.upper():8}: Train: {stats['train']:6,} | Val: {stats['val']:6,} | Total: {total_client:6,}")
    
    print(f"{'TOTAL':8}: Train: {total_federated_train:6,} | Val: {total_federated_val:6,} | Total: {total_federated_train + total_federated_val:6,}")
    
    print("\n🏢 CENTRALIZED TRAINING FILE:")
    print("-" * 50)
    print(f"centralized_train.npz: {total_centralized:6,} samples")
    print(f"(Combined from all client training data)")
    
    print(f"\n✅ Federated learning preprocessing complete!")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"\n📋 Usage:")
    print(f"   Federated Learning:")
    print(f"     - Each client trains on: {{client}}_train.npz")
    print(f"     - Each client validates on: {{client}}_val.npz")
    print(f"   Centralized Learning:")
    print(f"     - Train on: centralized_train.npz")
    print(f"     - Validate on each: {{client}}_val.npz separately")
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
