import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import wandb
import pandas as pd
import csv
from copy import deepcopy
from focal_loss.focal_loss import FocalLoss # <-- FOCAL LOSS IMPORT
import argparse # <-- ARGPARSE IMPORT

from models.adaptive_profiling import (
    apply_dp_to_gradient,
    calculate_noise_level,
    compute_distortion,
    compute_utility,
    update_client_rate,
    client_rates 
)

from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score 
import matplotlib.pyplot as plt

from models.sensitivity_classification import classify_sensitivity_with_reason, SENSITIVITY_LEVELS
from sampler import get_client_dataloaders

### --------------------------------------------------- ###
### 🔹 ARGUMENT PARSING & WANDB INIT 🔹 ###
### --------------------------------------------------- ###

# 1. Setup the argument parser
parser = argparse.ArgumentParser(description="Run FedRDT Experiment")
parser.add_argument(
    '--lr', 
    type=float, 
    default=0.0001, 
    help='Initial learning rate (default: 0.0001)'
)
parser.add_argument(
    '--run_name',
    type=str,
    default='FedRDT_focal_run',
    help='Name for the wandb run'
)
args = parser.parse_args()

# 2. Initialize WandB using the arguments
wandb.init(project="federated-learning", name=args.run_name, config=args)

# 3. Define other hyperparameters
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MAX_NORM = 2.0
lr_initial = args.lr # Use the learning rate from the parser
NUM_CLASSES = 4
MIXUP_ALPHA = 1.0
ALPHA_WEIGHT = 0.5 

# --- Model Definitions ---
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.GroupNorm(8, 32) # GroupNorm
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.GroupNorm(16, 64) # GroupNorm
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.GroupNorm(32, 128) # GroupNorm
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        return x

    def get_output_size(self, input_shape, device):
        with torch.no_grad():
            sample_input = torch.randn(*input_shape).to(device)
            output = self(sample_input)
            return output.numel()

class Classifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(Classifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.fc(x)

# --- Soft Label Loss for Mixup ---
def compute_loss_with_soft_labels(logits, soft_labels):
    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    loss = -torch.sum(log_probs * soft_labels, dim=1)
    return loss.mean()

# --- Server Aggregation ---
def federated_aggregate(global_model, client_models):
    if not client_models:
        return global_model 
    global_dict = global_model.state_dict()
    avg_dict = deepcopy(global_dict)
    for key in avg_dict:
        avg_dict[key] = torch.zeros_like(avg_dict[key])
    for model in client_models:
        client_dict = model.state_dict()
        for key in avg_dict:
            if key in client_dict:
                avg_dict[key] += client_dict[key]
    for key in avg_dict:
        avg_dict[key] = avg_dict[key] / len(client_models)
    global_model.load_state_dict(avg_dict)
    return global_model

# --- Client Training Step (FOCAL LOSS VERSION) ---
def client_train_step(client_id, data_loader, 
                      G_global, Fg_global, Fl_global, 
                      prev_rate, round, total_rounds):
    """
    This is the FOCAL LOSS + MIXUP version of the client trainer.
    """
    
    # --- A. Setup Local Models ---
    G_local = deepcopy(G_global).to(device)
    Fg_local = deepcopy(Fg_global).to(device)
    Fl_local = deepcopy(Fl_global).to(device)
    G_local.train()
    Fg_local.train()
    Fl_local.train()
    all_params = list(G_local.parameters()) + list(Fg_local.parameters()) + list(Fl_local.parameters())
    optimizer = optim.Adam(all_params, lr=lr_initial, weight_decay=1e-5)
    
    # --- Use FocalLoss ---
    criterion_hard = FocalLoss(gamma=2.0)
    
    # --- B. Calculate Client Sensitivity & DP Noise ---
    sensitivities = []
    try:
        for _, _, image_paths in data_loader:
            for image_path in image_paths:
                label_path = os.path.splitext(image_path)[0] + ".txt"
                if os.path.exists(label_path):
                    sensitivity, _ = classify_sensitivity_with_reason(image_path, label_path)
                    sensitivities.append(SENSITIVITY_LEVELS[sensitivity])
            if sensitivities: break 
    except Exception as e:
        print(f"Warning: Could not get image paths for sensitivity profiling. {e}")
    if not sensitivities:
        avg_sensitivity_level = 'Moderate' 
    else:
        avg_sensitivity_val = np.mean(sensitivities)
        if avg_sensitivity_val > 2.5: avg_sensitivity_level = 'High'
        elif avg_sensitivity_val > 1.5: avg_sensitivity_level = 'Moderate'
        else: avg_sensitivity_level = 'Low'
    noise_sigma = calculate_noise_level(avg_sensitivity_level, prev_rate, round, total_rounds)
    print(f"  Client {client_id}: Sensitivity={avg_sensitivity_level}, Rate={prev_rate:.3f}, Noise Sigma={noise_sigma:.3f}")

    # --- C. Local Training Loop (Batches) ---
    for batch_idx, batch in enumerate(data_loader):
        data, labels, _ = batch if len(batch) == 3 else (*batch, None)
        if data is None or labels is None or labels.numel() == 0:
            continue
        data = data.to(device)
        class_labels = labels[:, 0].long().to(device) if labels.dim() == 2 else labels[:, 0, 0].long().to(device)

        # === 1. Standard Loss (L_std) & Discrepancy Loss (L_disc) ===
        features = G_local(data)
        preds_fg_logits, preds_fl_logits = Fg_local(features), Fl_local(features) 
        
        # Apply softmax because FocalLoss requires probabilities
        preds_fg_probs = torch.nn.functional.softmax(preds_fg_logits, dim=1)
        preds_fl_probs = torch.nn.functional.softmax(preds_fl_logits, dim=1)
        
        loss_fg = criterion_hard(preds_fg_probs, class_labels)
        loss_fl = criterion_hard(preds_fl_probs, class_labels)
        
        loss_std = loss_fg + loss_fl 
        loss_disc = 0.001 * torch.mean(torch.abs(preds_fg_logits - preds_fl_logits))
        
        # === 2. Mixup Loss (L_mixup) ===
        
        ### START: RE-ENABLE MIXUP ###
        
        lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
        
        indices = torch.randperm(data.size(0)).to(device)
        data_shuffled = data[indices]
        labels_shuffled = class_labels[indices] 
        
        mixed_data = lam * data + (1 - lam) * data_shuffled
        
        labels_one_hot = torch.nn.functional.one_hot(class_labels, num_classes=NUM_CLASSES).float()
        labels_shuffled_one_hot = torch.nn.functional.one_hot(labels_shuffled, num_classes=NUM_CLASSES).float()
        
        mixed_labels = lam * labels_one_hot + (1 - lam) * labels_shuffled_one_hot
        
        features_mixed = G_local(mixed_data)
        preds_fg_mixed_logits = Fg_local(features_mixed)
        preds_fl_mixed_logits = Fl_local(features_mixed)
        
        # This function correctly uses soft labels
        loss_fg_mixed = compute_loss_with_soft_labels(preds_fg_mixed_logits, mixed_labels)
        loss_fl_mixed = compute_loss_with_soft_labels(preds_fl_mixed_logits, mixed_labels)
        
        loss_mixup = loss_fg_mixed + loss_fl_mixed
        
        ### END: RE-ENABLE MIXUP ###

        # === 3. Total Loss (as per Eq. 11) ===
        total_loss = loss_std + (ALPHA_WEIGHT * loss_mixup) + loss_disc 

        # --- D. Backward Pass & DP ---
        optimizer.zero_grad()
        total_loss.backward()
        for param in all_params:
            if param.grad is not None:
                param.grad = apply_dp_to_gradient(param.grad, noise_sigma, MAX_NORM)
        optimizer.step()

    # --- E. Calculate NEW RDT Metrics (Post-Training) ---
    utility = compute_utility(G_local, Fg_local, data_loader) 
    dist_g = compute_distortion(G_global.state_dict(), G_local.state_dict())
    dist_fg = compute_distortion(Fg_global.state_dict(), Fg_local.state_dict())
    dist_fl = compute_distortion(Fl_global.state_dict(), Fl_local.state_dict())
    total_distortion = dist_g + dist_fg + dist_fl
    new_rate = update_client_rate(client_id, utility, total_distortion)
    print(f"  Client {client_id}: Utility={utility:.3f}, Distortion={total_distortion:.3f}, New Rate={new_rate:.3f}")
    return G_local, Fg_local, Fl_local, new_rate

# --- Main Federated Learning Loop ---
def federated_learning_rdt(num_rounds, data_dir, num_clients, num_clients_to_select):
    
    # --- A. Initialization ---
    client_dataloaders, test_loader = get_client_dataloaders(data_dir, num_clients, batch_size=16)
    sample_input_shape = (1, 1, 256, 256)
    G_global = FeatureExtractor().to(device)
    input_size = G_global.get_output_size(sample_input_shape, device)
    Fg_global = Classifier(input_size, num_classes=NUM_CLASSES).to(device)
    Fl_global = Classifier(input_size, num_classes=NUM_CLASSES).to(device)
    for i in range(num_clients):
        client_rates[i] = 1.0 

    # --- B. Main Federated Learning Loop (Rounds) ---
    print(f"🚀 Starting FedRDT training for {num_rounds} rounds...")
    for round in range(num_rounds):
        print(f"\n--- Round {round+1} / {num_rounds} ---")
        
        # --- 1. Server: Select Clients ---
        sorted_clients = sorted(client_rates.items(), key=lambda item: item[1], reverse=True)
        selected_client_ids = [cid for cid, rate in sorted_clients[:num_clients_to_select]]
        print(f"Selecting {len(selected_client_ids)} clients: {selected_client_ids}")
        client_models_g = []
        client_models_fg = []
        client_models_fl = []
        
        # --- 2. Server: Dispatch to Clients ---
        for client_id in selected_client_ids:
            data_loader = client_dataloaders[client_id]
            prev_rate = client_rates[client_id]
            g_local, fg_local, fl_local, new_rate = client_train_step(
                client_id, data_loader,
                G_global, Fg_global, Fl_global,
                prev_rate, round, num_rounds
            )
            client_models_g.append(g_local)
            client_models_fg.append(fg_local)
            client_models_fl.append(fl_local)
            client_rates[client_id] = new_rate

        # --- 3. Server: Aggregate Models ---
        if selected_client_ids:
            G_global = federated_aggregate(G_global, client_models_g)
            Fg_global = federated_aggregate(Fg_global, client_models_fg)
            Fl_global = federated_aggregate(Fl_global, client_models_fl)
            print(f"Server: Aggregated models from {len(client_models_g)} clients.")
        else:
            print("Server: No clients selected, skipping aggregation.")

        # --- 4. Server: Evaluate New Global Model ---
        test_acc, test_f1, test_auc = compute_global_metrics(G_global, Fg_global, Fl_global, test_loader, device)
        print(f"✅ Round {round+1} Complete: Test Acc={test_acc:.2f}%, F1={test_f1:.3f}, AUC={test_auc:.3f}")
        wandb.log({
            "Round": round + 1,
            "Test Accuracy": test_acc,
            "Test F1 (Macro)": test_f1,
            "Test AUC (Macro)": test_auc,
            "Selected Clients": len(selected_client_ids),
            "Average RDT Rate": np.mean(list(client_rates.values()))
        })

    # --- C. Final Evaluation ---
    print("\n🔹 Final Results 🔹")
    labels, probs = compute_predictions_for_roc(G_global, Fg_global, Fl_global, test_loader, device)
    torch.save(G_global.state_dict(), 'G_model.pth')
    torch.save(Fg_global.state_dict(), 'Fg_model.pth')
    torch.save(Fl_global.state_dict(), 'Fl_model.pth')
    print("✅ Models saved as G_model.pth, Fg_model.pth, Fl_model.pth")
    return {'predictions': probs, 'labels': labels}

# --- Evaluation Functions ---
def compute_global_metrics(G, Fg, Fl, test_loader, device):
    G.eval()
    Fg.eval()
    Fl.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_idx, (data, labels, _) in enumerate(test_loader):
            if data is None or labels is None or labels.numel() == 0:
                continue
            data = data.to(device)
            class_labels = labels[:, 0, 0].long().to(device) if labels.dim() == 3 else labels[:, 0].long().to(device)
            logits = (Fg(G(data)) + Fl(G(data))) / 2
            probs = torch.softmax(logits, dim=1)
            predicted_classes = probs.argmax(dim=1)
            all_probs.append(probs.cpu().numpy())
            all_preds.extend(predicted_classes.cpu().numpy())
            all_labels.extend(class_labels.cpu().numpy())
    if not all_labels:
        print("Warning: No data in test loader for evaluation.")
        return 0.0, 0.0, 0.0
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.vstack(all_probs)
    accuracy = (all_preds == all_labels).mean() * 100
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    try:
        if len(np.unique(all_labels)) < NUM_CLASSES:
             print(f"Warning: Only {len(np.unique(all_labels))} classes present in test labels. AUC may be skewed.")
        auc = roc_auc_score(all_labels, all_probs, average='macro', multi_class='ovr')
    except ValueError as e:
        print(f"Warning: Could not compute AUC. {e}")
        auc = 0.0
    return accuracy, f1, auc

def compute_predictions_for_roc(G, Fg, Fl, test_loader, device):
    G.eval()
    Fg.eval()
    Fl.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch_idx, (data, labels, _) in enumerate(test_loader):
            if data is None or labels is None or labels.numel() == 0:
                continue
            data = data.to(device)
            class_labels = labels[:, 0, 0].long().to(device) if labels.dim() == 3 else labels[:, 0].long().to(device)
            logits = (Fg(G(data)) + Fl(G(data))) / 2
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.extend(class_labels.cpu().numpy())
    return np.array(all_labels), np.vstack(all_probs) if all_probs else (np.array([]), np.array([]))

# --- Main Execution ---
if __name__ == "__main__":
    NUM_ROUNDS = 100
    NUM_CLIENTS = 10
    CLIENTS_PER_ROUND = 5
    
    federated_learning_rdt(
        num_rounds=NUM_ROUNDS, 
        data_dir="data", 
        num_clients=NUM_CLIENTS, 
        num_clients_to_select=CLIENTS_PER_ROUND
    )
    wandb.finish()