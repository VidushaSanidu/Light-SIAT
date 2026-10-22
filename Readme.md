# Light-SIAT: Social Interaction-Aware Transformer

A lightweight implementation of the **Social Interaction-Aware Transformer (SIAT)** architecture for pedestrian trajectory prediction, supporting both **Centralized** and **Federated Learning** paradigms (FedAvg, FedProx, and Personalized client heads) evaluated on standard ETH/UCY benchmark datasets.

---

## 📁 Repository Structure

```
Light-SIAT/
├── src/                                 
│   ├── config.py                         # Dataclass configurations (Model, Training, Data)
│   ├── data/                             # Dataset loader and batch collator
│   │   ├── __init__.py
│   │   └── dataset.py                    # TrajectoryDataset & collate_fn
│   ├── models/                           # Neural network architectures
│   │   ├── __init__.py
│   │   ├── gcn.py                        # Graph Convolutional Network layer
│   │   ├── light_siat.py                 # SIAT model
│   │   └── light_siat_personalized.py    # SIAT with shared backbone & personalized heads
│   ├── training/                         # Core training and evaluation loops
│   │   ├── __init__.py
│   │   └── trainer.py                    # train_one_epoch & evaluate routines
│   └── utils/                            # Metrics and helpers
│       ├── __init__.py
│       └── metrics.py                    # ADE (Average Displacement Error) & FDE
│
├── scripts/                              # Organized Execution Workflows
│   ├── setup/                            # Environment verification & data prep
│   │   ├── download_data.sh              # Fetch ETH/UCY datasets
│   │   ├── check_environment.py          # Verify Python, PyTorch, GPU, and directory layout
│   │   ├── preprocess_data.py            # Convert raw TXT files into .npz tensors
│   │   └── test_compatibility.py         # End-to-end model/data forward pass test
│   │
│   ├── training/                         # Model training pipelines
│   │   ├── train_centralized.py          # Centralized baseline (pooled data)
│   │   ├── train_fedavg.py               # Standard Federated Averaging (FedAvg)
│   │   ├── train_fedavg_personalized.py  # FedAvg + Client-Specific Personalized Heads
│   │   ├── train_fedprox.py              # FedProx (proximal term for non-IID drift)
│   │   └── train_fedprox_personalized.py # FedProx + Personalization
│   │
│   ├── evaluation/                       # Model evaluation
│   │   └── evaluate_model.py             # Benchmark checkpoints on test sets
│   │
│   ├── analysis/                         # Research & experiment analysis
│   │   ├── analyze_federated_results.py  # Comprehensive report & client ranking analysis
│   │   ├── analyze_privacy.py            # Verify client data isolation & zero data leakage
│   │   ├── analyze_weights.py            # Layer-wise weight change & aggregation analysis
│   │   └── analyze_weight_timeline.py    # Track weight divergence over communication rounds
│   │
│   └── visualization/                    # Publication-ready plots & charts
│       ├── generate_training_charts.py   # Parse training logs into CSVs & multi-panel plots
│       ├── plot_ade_fde_report.py        # Dataset-by-dataset ADE & FDE curves from reports
│       ├── plot_average_ade_fde.py       # Average ADE/FDE trend visualization
│       └── plot_separate_ade_fde.py      # High-res separate ADE and FDE figures
│
├── datasets/                             # Raw ETH/UCY text trajectory datasets
├── data_npz/                             # Preprocessed .npz files (ETH, Hotel, Univ, Zara1, Zara2)
├── checkpoints/                          # Model weight checkpoints (.pth)
├── results/                              # Experiment logs, JSON evaluations, and plots
├── requirements.txt                      # Python dependencies
└── README.md
```


---


## 🚀 Quick Start Guide


### 1. Environment Verification
Verify your Python version, PyTorch installation, GPU availability, and directory layout:
```bash
python scripts/setup/check_environment.py
```


### 2. Data Preparation
Download datasets (if not already present) and preprocess them into `.npz` files:
```bash
# Optional: Download dataset archive
bash scripts/setup/download_data.sh


# Preprocess ETH/UCY into train/val splits
python scripts/setup/preprocess_data.py --obs_len 8 --pred_len 12
```


### 3. Verify Compatibility
Run a quick sanity check forward and backward pass through the SIAT network:
```bash
python scripts/setup/test_compatibility.py
```


---


## 🏋️ Training Pipelines


All training scripts support flexible command-line arguments:


### Option A: Centralized Baseline
Trains on aggregated data across all 5 datasets:
```bash
python scripts/training/train_centralized.py \
   --epochs 50 \
   --batch_size 32 \
   --lr 0.001 \
   --save_dir ./results/centralized
```


### Option B: Standard Federated Learning (FedAvg)
Simulates 5 isolated clients (ETH, Hotel, Univ, Zara1, Zara2) coordinating with a central server:
```bash
python scripts/training/train_fedavg.py \
   --global_rounds 20 \
   --local_epochs 3 \
   --batch_size 32 \
   --lr 0.001 \
   --save_dir ./results/federated_fedavg
```


### Option C: Personalized Federated Learning
Maintains a shared global backbone while training client-specific personalization layers:
```bash
python scripts/training/train_fedavg_personalized.py \
   --global_rounds 20 \
   --local_epochs 3 \
   --batch_size 32 \
   --lr 0.001
```


### Option D: FedProx (for Non-IID Data Heterogeneity)
Applies a proximal regularization term ($\mu$) to prevent local model drift:
```bash
python scripts/training/train_fedprox.py \
   --global_rounds 20 \
   --local_epochs 3 \
   --mu 0.01 \
   --batch_size 32 \
   --lr 0.001
```


### Option E: FedProx + Personalization
Combines FedProx regularization on the shared backbone with personalized adaptation heads:
```bash
python scripts/training/train_fedprox_personalized.py \
   --global_rounds 20 \
   --local_epochs 3 \
   --mu 0.01 \
   --batch_size 32
```


---


## 📊 Evaluation & Analysis


### Benchmark Checkpoint Evaluation
Evaluate a trained model checkpoint across test datasets:
```bash
python scripts/evaluation/evaluate_model.py \
   --checkpoint checkpoints/best_model.pth \
   --data_dir ./data_npz \
   --visualize
```


### Experiment Results Analysis
Generate a detailed performance ranking and distribution summary from an experiment directory:
```bash
python scripts/analysis/analyze_federated_results.py results/federated_fedavg
```


### Privacy Isolation Verification
Verify that client data remains strictly isolated without cross-contamination:
```bash
python scripts/analysis/analyze_privacy.py
```


### Weight Dynamics & Timeline
Inspect layer-wise parameter updates and client weight divergence across rounds:
```bash
python scripts/analysis/analyze_weights.py --exp_dir results/federated_exp_20250824_003533
python scripts/analysis/analyze_weight_timeline.py --exp_dir results/federated_exp_20250824_003533
```


---


## 📈 Visualization & Reporting


Generate publication-ready figures from training logs or centralized reports:


```bash
# Generate multi-panel charts and summary CSV from federated training logs
python scripts/visualization/generate_training_charts.py \
   --log_file results/federated_exp_20250824_003533/logs/training_log.txt \
   --output_dir results/federated_exp_20250824_003533/analysis


# Plot ADE & FDE curves per dataset from centralized report
python scripts/visualization/plot_ade_fde_report.py \
   --report_file results/centralized/centralized_centralized_20250824_192436/report.txt


# Plot focused Average ADE/FDE trend
python scripts/visualization/plot_average_ade_fde.py


# Plot separate high-resolution figures for ADE and FDE
python scripts/visualization/plot_separate_ade_fde.py
```
---

## 📐 Benchmark Metrics


Trajectories are evaluated using standard pedestrian trajectory prediction metrics:
- **ADE (Average Displacement Error)**: Mean Euclidean distance between predicted and ground-truth coordinates over all predicted timesteps.
- **FDE (Final Displacement Error)**: Euclidean distance between predicted and ground-truth coordinates at the final destination timestep ($T_{pred}$).