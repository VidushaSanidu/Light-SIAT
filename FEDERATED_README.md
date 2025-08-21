# Federated Learning for SIAT Model

This implementation provides federated learning for the Social Interaction-Aware Transformer (SIAT) model using the ETH-UCY pedestrian trajectory datasets.

## Overview

The federated learning setup includes:
- **5 Clients**: Each representing a different dataset (ETH, Hotel, Univ, Zara1, Zara2)
- **1 Server**: Aggregates client models using Federated Averaging (FedAvg)
- **Local Training**: Each client trains on their own data
- **Global Aggregation**: Server combines models weighted by dataset sizes

## Architecture

### Federated Server (`FederatedServer`)
- Maintains the global SIAT model
- Distributes global model to clients
- Aggregates client updates using weighted FedAvg
- Weights are based on client dataset sizes

### Federated Client (`FederatedClient`)
- Receives global model from server
- Trains locally on client-specific data
- Returns updated model and training statistics

### Data Distribution
Each client has access to training/validation data from multiple scenes but focused on their primary dataset:

- **ETH Client**: Primarily ETH dataset + cross-training data
- **Hotel Client**: Primarily Hotel dataset + cross-training data  
- **Univ Client**: Primarily University dataset + cross-training data
- **Zara1 Client**: Primarily Zara1 dataset + cross-training data
- **Zara2 Client**: Primarily Zara2 dataset + cross-training data

## Usage

### Basic Training
```bash
python scripts/federated_training.py \
    --data_dir ./data_npz \
    --save_dir ./federated_results \
    --global_rounds 20 \
    --local_epochs 3 \
    --batch_size 32 \
    --lr 0.001
```

### Quick Test
```bash
python scripts/test_federated.py
```

### Parameters

- `--data_dir`: Directory containing preprocessed .npz data files
- `--save_dir`: Directory to save federated learning results
- `--global_rounds`: Number of global communication rounds (default: 20)
- `--local_epochs`: Number of local training epochs per round (default: 3)
- `--batch_size`: Batch size for training (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--device`: Device to use (cuda/cpu/auto, default: auto)

## Outputs

The script saves the following outputs to the specified save directory:

### Model Checkpoints
- `global_model_round_X.pth`: Global model checkpoints every 5 rounds
- `final_global_model.pth`: Final trained global model

### Results and Logs
- `federated_results.json`: Complete training history and final evaluation
- `federated_config.json`: Configuration used for training
- `federated_training_curves.png`: Training curves visualization

### Training Curves
The visualization includes:
1. Training loss per client over rounds
2. Validation ADE per client over rounds  
3. Validation FDE per client over rounds
4. Client aggregation weights over rounds

## Algorithm Details

### Federated Averaging (FedAvg)
1. **Initialize**: Server broadcasts global model to all clients
2. **Local Training**: Each client trains for `local_epochs` epochs on local data
3. **Aggregation**: Server aggregates client models using weighted average:
   ```
   w_global = Σ(w_i * |D_i|) / Σ|D_i|
   ```
   where `w_i` is client i's model weights and `|D_i|` is client i's dataset size
4. **Repeat**: Process repeats for `global_rounds` rounds

### Evaluation
- Each client evaluates on their local validation set
- Global model performance is reported as weighted average across all clients
- Metrics: Average Displacement Error (ADE) and Final Displacement Error (FDE)

## Expected Results

The federated learning should:
- Converge to similar performance as centralized training
- Show different convergence rates per client based on data complexity
- Demonstrate knowledge sharing across different trajectory scenarios
- Achieve good generalization across all datasets

## Comparison with Centralized Training

To compare with centralized training, you can run:
```bash
python scripts/step4_train_model.py  # Centralized training
python scripts/federated_training.py  # Federated training
```

Key differences:
- **Federated**: Privacy-preserving, distributed training
- **Centralized**: All data in one place, potentially better convergence
- **Communication**: Federated requires multiple rounds of communication

## Troubleshooting

### Common Issues
1. **Import Errors**: Ensure you're running from project root directory
2. **Missing Data**: Check that .npz files exist in data_npz directory
3. **CUDA Issues**: Use `--device cpu` if GPU memory is insufficient
4. **Memory Errors**: Reduce batch size or number of clients

### Debug Mode
For debugging, run with minimal settings:
```bash
python scripts/federated_training.py \
    --global_rounds 2 \
    --local_epochs 1 \
    --batch_size 8
```

## Extending the Implementation

### Adding More Clients
To add more clients, modify the `client_datasets` dictionary in `setup_clients()`:

```python
client_datasets['new_client'] = {
    'train': ['new_train_files.npz'],
    'val': ['new_val_files.npz']
}
```

### Different Aggregation Strategies
The current implementation uses FedAvg. You can implement other strategies by modifying the `aggregate_models()` method:

- **FedProx**: Add proximal term to local objective
- **FedNova**: Normalize by number of local steps
- **Custom**: Implement domain-specific aggregation

### Personalization
Add client-specific model personalization by maintaining separate model layers:

```python
# Keep global shared layers + client-specific layers
self.shared_layers = copy.deepcopy(global_model.shared_layers)
self.personal_layers = PersonalizedLayers()
```

## References

- FedAvg: [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629)
- SIAT Model: Based on Social Interaction-Aware Transformer architecture
- ETH-UCY Dataset: Standard benchmark for pedestrian trajectory prediction
