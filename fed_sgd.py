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
from utils import evaluate_model, fed_avg # We only need evaluate_model

### --------------------------------------------------- ###
### 🔹 ARGUMENT PARSING & WANDB INIT 🔹 ###
### --------------------------------------------------- ###
parser = argparse.ArgumentParser(description="Run FedSGD Baseline Experiment")
parser.add_argument(
    '--lr', 
    type=float, 
    default=0.0001, 
    help='Initial learning rate'
)
parser.add_argument(
    '--run_name',
    type=str,
    default='FedSGD_run',
    help='Name for the wandb run'
)
args = parser.parse_args()

# Initialize WandB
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
input_size = G_global.get_output_size(sample_input_shape, device) 
Fg_global = Classifier(input_size, num_classes=NUM_CLASSES).to(device)

# Define Loss Function
criterion = nn.CrossEntropyLoss()

def train_local_step(data_loader, G, Fg, criterion, device):
    """
    Perform a single-batch local training step and return gradients for FedSGD.
    """
    G.train()
    Fg.train()

    # Create zero-filled lists to store gradients
    local_gradients_g = [torch.zeros_like(p) for p in G.parameters()]
    local_gradients_fg = [torch.zeros_like(p) for p in Fg.parameters()]

    try:
        # ✅ One batch per client
        data, labels, _ = next(iter(data_loader)) 
    except StopIteration:
        # Client has no data
        return local_gradients_g, local_gradients_fg, 0

    data, labels = data.to(device), labels.to(device)
    
    # Correct label processing
    class_labels = labels[:, 0, 0].long().to(device)

    # Zero out gradients on the global model before this client's pass
    G.zero_grad()
    Fg.zero_grad()
    
    # Forward pass
    features = G(data)
    preds_fg = Fg(features)

    if preds_fg.size(0) != class_labels.size(0):
        print(f"Skipping: preds_fg={preds_fg.size(0)}, class_labels={class_labels.size(0)}")
        return local_gradients_g, local_gradients_fg, 0

    # Calculate the loss
    loss = criterion(preds_fg, class_labels)
    # Compute gradients
    loss.backward()

    # Copy gradients
    for local_grad, param in zip(local_gradients_g, G.parameters()):
        if param.grad is not None:
            local_grad.copy_(param.grad.detach())

    for local_grad, param in zip(local_gradients_fg, Fg.parameters()):
        if param.grad is not None:
            local_grad.copy_(param.grad.detach())

    return local_gradients_g, local_gradients_fg, len(data)


def train_fed_sgd(num_rounds, data_dir, num_clients, clients_per_round):
    
    client_dataloaders, test_loader = get_client_dataloaders(
        data_dir, 
        num_clients, 
        num_classes=NUM_CLASSES, 
        #alpha=0.5, # Use the same non-IID split
        alpha=100.0,
        batch_size=16 # Use a consistent batch size
    )

    all_client_ids = list(client_dataloaders.keys())
    
    # FedSGD uses a server-side optimizer
    # We apply the gradients to the global model directly
    optimizer_g = optim.SGD(G_global.parameters(), lr=lr_initial)
    optimizer_fg = optim.SGD(Fg_global.parameters(), lr=lr_initial)


    for round in range(num_rounds):
        print(f"\n--- Round {round + 1}/{num_rounds} ---")

        # Initialize global gradient accumulators
        global_gradients_g = [torch.zeros_like(p) for p in G_global.parameters()]
        global_gradients_fg = [torch.zeros_like(p) for p in Fg_global.parameters()]
        
        total_data_size = 0

        # Randomly select a subset of clients
        selected_client_ids = np.random.choice(
            all_client_ids, 
            size=clients_per_round, 
            replace=False
        )
        print(f"Selecting {len(selected_client_ids)} clients: {selected_client_ids}")

        for client_id in selected_client_ids:
            data_loader = client_dataloaders[client_id]
            
            # Client calculates gradients
            local_gradients_g, local_gradients_fg, data_size = train_local_step(
                data_loader, G_global, Fg_global, criterion, device
            )
            
            if data_size == 0:
                continue # Skip clients with no data

            # Weighted aggregation of gradients
            weight = data_size
            for global_g, local_g in zip(global_gradients_g, local_gradients_g):
                global_g += local_g * weight
            for global_fg, local_fg in zip(global_gradients_fg, local_gradients_fg):
                global_fg += local_fg * weight
                
            total_data_size += data_size

        if total_data_size == 0:
            print("No data from clients this round, skipping update.")
            continue
            
        # Average the gradients
        for global_g in global_gradients_g:
            global_g /= total_data_size
        for global_fg in global_gradients_fg:
            global_fg /= total_data_size

        # --- Update global model ---
        # 1. Zero out any existing grads on the global model
        optimizer_g.zero_grad()
        optimizer_fg.zero_grad()
        
        # 2. Manually set the .grad attribute of global params
        for param, grad in zip(G_global.parameters(), global_gradients_g):
            param.grad = grad
        for param, grad in zip(Fg_global.parameters(), global_gradients_fg):
            param.grad = grad
            
        # 3. Step the server-side optimizer
        optimizer_g.step()
        optimizer_fg.step()
        # --- End update ---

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
    print(f"Final FedSGD: Acc={accuracy:.2f}%, F1={f1:.3f}, AUC={auc:.3f}")

    # Save final models
    torch.save(G_global.state_dict(), "fedsgd_G.pth")
    torch.save(Fg_global.state_dict(), "fedsgd_Fg.pth")
    wandb.finish()


if __name__ == "__main__":
    print("Starting FedSGD (baseline) training...")
    train_fed_sgd(NUM_ROUNDS, DATA_DIR, NUM_CLIENTS, CLIENTS_PER_ROUND)