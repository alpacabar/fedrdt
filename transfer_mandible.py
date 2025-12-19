import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
import wandb
# Import all necessary components
from fed_rdt import FeatureExtractor, Classifier 
from utils import evaluate_model
from sampler import get_mandible_dataloaders 

# === HARDCODED PARAMETER BYPASS ===
class HardcodedArgs:
    def __init__(self):
        self.lr = 0.0001
        # 💥 EDIT: Give it a new run name
        self.run_name = 'Transfer_Mandible_FedAVG_SaveHead' 
        self.model_type = 'FedAvg'
        self.g_weights = '/workspace/fed_rdt/fedavg_G.pth'
args = HardcodedArgs()
# ==================================

wandb.init(project="federated-transfer-test", name=f"{args.run_name}_{args.model_type}")

# --- HYPERPARAMETERS ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES_NEW = 2 # Binary classification: Mandible/Background
NUM_ROUNDS = 50     
LR_HEAD = 0.001     
# Loss function for binary classification
criterion = nn.CrossEntropyLoss()

# --- Model Definitions ---

# NOTE: The Classifier class from fed_rdt is typically for 4 classes.
# We redefine the head specifically for 2 classes here (Best Practice).
class BinaryClassifierHead(nn.Module):
    def __init__(self, input_size):
        super(BinaryClassifierHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES_NEW) # Output logits for 2 classes
        )
    def forward(self, x):
        return self.fc(x)

# --- 1. Setup Feature Extractor (G) ---
G_extractor = FeatureExtractor().to(device)

# Get G's output size
sample_input_shape = (1, 1, 256, 256)
input_size = G_extractor.get_output_size(sample_input_shape, device) 

# Load weights from the trained model
try:
    G_extractor.load_state_dict(torch.load(args.g_weights))
    print(f"Loaded Feature Extractor weights from: {args.g_weights}")
except FileNotFoundError:
    print(f"ERROR: Could not find weights at {args.g_weights}. Check paths.")
    wandb.finish()
    exit()

# Freeze G_extractor (Linear Probing setup)
for param in G_extractor.parameters():
    param.requires_grad = False
G_extractor.eval() 

# --- 2. Setup Classifier Head (Fg_new_head) ---
# Use the redefined binary head for the transfer task
Fg_new_head = BinaryClassifierHead(input_size).to(device)

# Define optimizer with ONLY the new head's parameters
optimizer_head = optim.Adam(Fg_new_head.parameters(), lr=LR_HEAD, weight_decay=1e-5)

# --- Training and Evaluation Functions ---

def train_head_local_step(data_loader, G_frozen, Fg_head, optimizer, criterion, device):
    Fg_head.train()
    G_frozen.eval() 

    for data, labels_binary, _ in data_loader:
        data = data.to(device)
        # Labels are 1D due to custom Mandible sampler
        class_labels = labels_binary.long().to(device) 

        with torch.no_grad():
            features = G_frozen(data) 

        preds = Fg_head(features)
        loss = criterion(preds, class_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def evaluate_transfer(G_frozen, Fg_head, test_loader, device):
    Fg_head.eval()
    G_frozen.eval()
    # Calls the fixed evaluate_model from utils.py
    acc, f1, auc = evaluate_model(G_frozen, Fg_head, test_loader, device) 
    return acc, f1, auc


# --- 3. Run Transfer Learning Training ---
def run_transfer_test(num_rounds, device):
    try:
        train_loader, test_loader = get_mandible_dataloaders()
    except Exception as e:
        print(f"\nERROR: Sampler function 'get_mandible_dataloaders' failed.")
        print(f"Details: {e}")
        wandb.finish()
        return

    # --- ZERO-SHOT EVALUATION (BEFORE TRAINING) ---
    print("\n--- Starting Zero-Shot Evaluation (Before Training Head) ---")
    zero_shot_acc, zero_shot_f1, zero_shot_auc = evaluate_transfer(
        G_extractor, 
        Fg_new_head, 
        test_loader, 
        device
    )
    print(f"Zero-Shot Results | F1={zero_shot_f1:.3f}, AUC={zero_shot_auc:.3f}")
    wandb.log({
        "Zero-Shot Test F1": zero_shot_f1,
        "Zero-Shot Test AUC": zero_shot_auc
    })
    # ----------------------------------------------


    print(f"\n🚀 Starting Transfer Test for {args.model_type} features...")

    # --- TRAINING LOOP ---
    for round in range(num_rounds):
        train_head_local_step(train_loader, G_extractor, Fg_new_head, optimizer_head, criterion, device)
        
        # Intermediate Evaluation (Optional, remove if too slow)
        # if (round + 1) % 10 == 0:
        #     acc, f1, auc = evaluate_transfer(G_extractor, Fg_new_head, test_loader, device)
        #     wandb.log({"Round": round + 1, "Test F1 (Mendeley)": f1, "Test AUC (Mendeley)": auc})


    # --- FINAL EVALUATION ---
    final_acc, final_f1, final_auc = evaluate_transfer(G_extractor, Fg_new_head, test_loader, device)

    torch.save(Fg_new_head.state_dict(), 'Fg_head_mandible.pth') 
    print("✅ Trained classifier head saved as Fg_head_mandible.pth")
    
    print("\n🔹 Final Transfer Results 🔹")
    print(f"Features: {args.model_type} | F1={final_f1:.3f}, AUC={final_auc:.3f}")

    wandb.finish()


if __name__ == "__main__":
    run_transfer_test(NUM_ROUNDS, device)