import os
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
import argparse
import wandb
from sampler import get_client_dataloaders
from fed_rdt import FeatureExtractor, Classifier
from utils import evaluate_model, fed_avg 
from models.adaptive_profiling import apply_dp_to_gradient

# --- HARDCODED VALUES ---
RUN_NAME = "DP-FedAvg_lr_5e-5_noise_0.001"
lr_initial = 0.00005
FIXED_NOISE_SIGMA = 0.001 # <-- The only difference
# -------------------------

wandb.init(project="federated-learning-comparison", name=RUN_NAME)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Hyperparameters
NUM_CLASSES = 4
NUM_ROUNDS = 100
NUM_CLIENTS = 10
CLIENTS_PER_ROUND = 5
DATA_DIR = "data"
MAX_NORM = 2.0

# Initialize models
sample_input_shape = (1, 1, 256, 256)
G_global = FeatureExtractor().to(device)
input_size = G_global.get_output_size(sample_input_shape, device) 
Fg_global = Classifier(input_size, num_classes=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()

def train_local_step(data_loader, G, Fg, criterion, device):
    local_G = copy.deepcopy(G).to(device)
    local_Fg = copy.deepcopy(Fg).to(device)
    local_G.train()
    local_Fg.train()
    all_params = list(local_G.parameters()) + list(local_Fg.parameters())
    optimizer = optim.Adam(all_params, lr=lr_initial, weight_decay=1e-5)
    for data, labels, _ in data_loader:
        data = data.to(device)
        class_labels = labels[:, 0, 0].long().to(device)
        features = local_G(data)
        preds_fg = local_Fg(features)
        loss = criterion(preds_fg, class_labels)
        optimizer.zero_grad()
        loss.backward()
        for param in all_params:
            if param.grad is not None:
                param.grad = apply_dp_to_gradient(param.grad, FIXED_NOISE_SIGMA, MAX_NORM)
        optimizer.step()
    return local_G.state_dict(), local_Fg.state_dict()

def run_dp_fed_avg(num_rounds, data_dir, num_clients, clients_per_round):
    client_dataloaders, test_loader = get_client_dataloaders(
        data_dir, num_clients, num_classes=NUM_CLASSES, alpha=0.5, batch_size=16 
    )
    all_client_ids = list(client_dataloaders.keys())
    for round in range(num_rounds):
        print(f"\n--- Round {round + 1}/{num_rounds} ---")
        local_models_g = []
        local_models_fg = []
        data_sizes = []
        selected_client_ids = np.random.choice(
            all_client_ids, size=clients_per_round, replace=False
        )
        print(f"Selecting {len(selected_client_ids)} clients: {selected_client_ids}")
        for client_id in selected_client_ids:
            data_loader = client_dataloaders[client_id]
            local_g_dict, local_fg_dict = train_local_step(
                data_loader, G_global, Fg_global, criterion, device
            )
            local_models_g.append(local_g_dict)
            local_models_fg.append(local_fg_dict)
            data_sizes.append(len(data_loader.dataset))
        global_params_G = fed_avg(local_models_g, data_sizes)
        global_params_Fg = fed_avg(local_models_fg, data_sizes)
        G_global.load_state_dict(global_params_G)
        Fg_global.load_state_dict(global_params_Fg)
        acc, f1, auc = evaluate_model(G_global, Fg_global, test_loader, device)
        print(f"✅ Round {round + 1} Complete: Test Acc={acc:.2f}%, F1={f1:.3f}, AUC={auc:.3f}")
        wandb.log({
            "Round": round + 1, "Test Accuracy": acc, "Test F1 (Macro)": f1, "Test AUC (Macro)": auc
        })
    print("\n�� Final Results 🔹")
    accuracy, f1, auc = evaluate_model(G_global, Fg_global, test_loader, device)
    print(f"Final DP-FedAvg: Acc={accuracy:.2f}%, F1={f1:.3f}, AUC={auc:.3f}")
    torch.save(G_global.state_dict(), "dp_fedavg_G.pth")
    torch.save(Fg_global.state_dict(), "dp_fedavg_Fg.pth")
    wandb.finish()

if __name__ == "__main__":
    print("Starting DP-FedAvg (baseline) training...")
    run_dp_fed_avg(NUM_ROUNDS, DATA_DIR, NUM_CLIENTS, CLIENTS_PER_ROUND)
