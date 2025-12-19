import os
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
import argparse
import wandb
from sampler import get_client_dataloaders
from fed_rdt import FeatureExtractor, Classifier # Imports your GroupNorm models
from utils import evaluate_model, fed_avg # We will create this file next

### --------------------------------------------------- ###
### 🔹 ARGUMENT PARSING & WANDB INIT 🔹 ###
### --------------------------------------------------- ###
parser = argparse.ArgumentParser(description="Run FedAvg Baseline Experiment")
parser.add_argument(
    '--lr', 
    type=float, 
    default=0.0001, 
    help='Initial learning rate'
)
parser.add_argument(
    '--run_name',
    type=str,
    default='FedAvg_run',
    help='Name for the wandb run'
)
args = parser.parse_args()

wandb.init(project="federated-learning-comparison", name=args.run_name, config=args)

# Define device (GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Hyperparameters
lr_initial = args.lr
NUM_CLASSES = 4
NUM_ROUNDS = 100
NUM_CLIENTS = 10
CLIENTS_PER_ROUND = 5
DATA_DIR = "data"

# Initialize models
sample_input_shape = (1, 1, 256, 256)
G_global = FeatureExtractor().to(device)
# --- CORRECTED CALL to get_output_size ---
input_size = G_global.get_output_size(sample_input_shape, device) 
Fg_global = Classifier(input_size, num_classes=NUM_CLASSES).to(device)

# Define Loss Function
criterion = nn.CrossEntropyLoss()

def train_local_step(data_loader, G, Fg, criterion, device):
    """
    This is the local training step for a single client.
    It runs for ONE local epoch.
    """
    # Create local model copies and optimizers
    local_G = copy.deepcopy(G).to(device)
    local_Fg = copy.deepcopy(Fg).to(device)
    local_G.train()
    local_Fg.train()
    
    all_params = list(local_G.parameters()) + list(local_Fg.parameters())
    optimizer = optim.Adam(all_params, lr=lr_initial, weight_decay=1e-5)

    for data, labels, _ in data_loader:
        data = data.to(device)
        
        # --- CORRECTED LABEL PROCESSING ---
        # Matches the logic from your working fed_rdt.py
        class_labels = labels[:, 0, 0].long().to(device)
        # --- END CORRECTION ---

        # Forward pass
        features = local_G(data)
        preds_fg = local_Fg(features)

        # Calculate the loss
        loss = criterion(preds_fg, class_labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Return the updated local model weights
    return local_G.state_dict(), local_Fg.state_dict()


def run_fed_avg(num_rounds, data_dir, num_clients, clients_per_round):
    
    # --- CORRECTED CALL to get_client_dataloaders ---
    client_dataloaders, test_loader = get_client_dataloaders(
        data_dir, 
        num_clients, 
        num_classes=NUM_CLASSES, 
        #alpha=0.5, # Use the same non-IID split
        alpha=100.0,
        batch_size=16 # Use a reasonable batch size
    )
    # --- END CORRECTION ---

    all_client_ids = list(client_dataloaders.keys())

    for round in range(num_rounds):
        print(f"\n--- Round {round + 1}/{num_rounds} ---")
        
        local_models_g = []
        local_models_fg = []
        data_sizes = []

        # --- CORRECTED CLIENT SELECTION ---
        # Randomly select a subset of clients, just like in FedRDT
        selected_client_ids = np.random.choice(
            all_client_ids, 
            size=clients_per_round, 
            replace=False
        )
        print(f"Selecting {len(selected_client_ids)} clients: {selected_client_ids}")
        # --- END CORRECTION ---

        for client_id in selected_client_ids:
            data_loader = client_dataloaders[client_id]
            
            # Client trains locally
            local_g_dict, local_fg_dict = train_local_step(
                data_loader, G_global, Fg_global, criterion, device
            )
            
            # Collect results
            local_models_g.append(local_g_dict)
            local_models_fg.append(local_fg_dict)
            data_sizes.append(len(data_loader.dataset))

        # Server aggregates (using weighted average)
        global_params_G = fed_avg(local_models_g, data_sizes)
        global_params_Fg = fed_avg(local_models_fg, data_sizes)

        # Load new global model
        G_global.load_state_dict(global_params_G)
        Fg_global.load_state_dict(global_params_Fg)

        # Log per-round metrics
        acc, f1, auc = evaluate_model(G_global, Fg_global, test_loader, device)
        print(f"✅ Round {round + 1} Complete: Test Acc={acc:.2f}%, F1={f1:.3f}, AUC={auc:.3f}")
        wandb.log({
            "Round": round + 1,
            "Test Accuracy": acc,
            "Test F1 (Macro)": f1,
            "Test AUC (Macro)": auc
        })

    # Final evaluation
    print("\n🔹 Final Results 🔹")
    accuracy, f1, auc = evaluate_model(G_global, Fg_global, test_loader, device)
    print(f"Final FedAvg: Acc={accuracy:.2f}%, F1={f1:.3f}, AUC={auc:.3f}")

    # Save final models
    torch.save(G_global.state_dict(), "fedavg_G.pth")
    torch.save(Fg_global.state_dict(), "fedavg_Fg.pth")
    wandb.finish()


if __name__ == "__main__":
    print("Starting FedAvg (baseline) training...")
    run_fed_avg(NUM_ROUNDS, DATA_DIR, NUM_CLIENTS, CLIENTS_PER_ROUND)