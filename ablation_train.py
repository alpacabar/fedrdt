import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import wandb
from models.sensitivity_classification import classify_sensitivity_with_reason, SENSITIVITY_LEVELS
from sampler import get_client_dataloaders
from models.adaptive_profiling import select_sensitive_clients
from fed_rdt import FeatureExtractor, Classifier, compute_predictions_for_roc

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters (default)
eta = 1e-5
lr_initial = 0.001

# Loss
criterion = nn.CrossEntropyLoss()

def set_batchnorm_tracking(model):
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.train()

def update_rate(previous_rate, utility, distortion, gamma, min_distortion=0.01):
    distortion = max(distortion, min_distortion)
    return gamma * previous_rate + (1 - gamma) * (utility / (distortion + eta))

def train_local_step(data_loader, G, Fg, Fl, optimizer_fg, optimizer_fl, lambda_val, gamma_val, epoch, rate, device):
    G.train()
    Fg.train()
    Fl.train()

    set_batchnorm_tracking(G)
    set_batchnorm_tracking(Fg)
    set_batchnorm_tracking(Fl)

    total_loss_epoch = 0.0
    correct = 0
    total_samples = 0

    for batch_idx, (data, labels, _) in enumerate(data_loader):
        if data is None or labels is None or labels.numel() == 0:
            continue

        data, labels = data.to(device), labels.to(device)
        class_labels = labels[:, 0, 0].long() if labels.dim() == 3 else labels[:, 0].long()

        features = G(data)
        preds_fg = Fg(features)
        preds_fl = Fl(features)

        loss_std = criterion(preds_fg, class_labels) + criterion(preds_fl, class_labels)
        loss_discrepancy = (0.001 * torch.mean(torch.abs(preds_fg - preds_fl)))
        total_loss = loss_std + lambda_val * loss_discrepancy

        optimizer_fg.zero_grad()
        optimizer_fl.zero_grad()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(Fg.parameters(), max_norm=2.0)
        torch.nn.utils.clip_grad_norm_(Fl.parameters(), max_norm=2.0)
        torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=2.0)

        optimizer_fg.step()
        optimizer_fl.step()

        total_loss_epoch += total_loss.item()

        predicted_classes = preds_fg.argmax(dim=1)
        correct += (predicted_classes == class_labels).sum().item()
        total_samples += class_labels.size(0)

    accuracy = (correct / total_samples) * 100 if total_samples > 0 else 0.0
    return total_loss_epoch, accuracy

def federated_learning_ablation(num_epochs, data_dir, num_clients, lambda_val, gamma_val):
    client_dataloaders, test_loader = get_client_dataloaders(data_dir, num_clients)

    G = FeatureExtractor().to(device)
    sample_input = torch.randn(1, 1, 256, 256)
    input_size = G.get_output_size(sample_input.shape)
    Fg = Classifier(input_size, num_classes=4).to(device)
    Fl = Classifier(input_size, num_classes=4).to(device)

    optimizer_fg = optim.Adam(Fg.parameters(), lr=lr_initial, weight_decay=1e-5)
    optimizer_fl = optim.Adam(Fl.parameters(), lr=lr_initial, weight_decay=1e-5)

    scheduler_fg = optim.lr_scheduler.StepLR(optimizer_fg, step_size=1, gamma=0.9)
    scheduler_fl = optim.lr_scheduler.StepLR(optimizer_fl, step_size=1, gamma=0.9)

    accuracy_list = []
    rate = 0.5

    for epoch in range(num_epochs):
        selected_clients = client_dataloaders.keys()  # Use all clients
        
        for client_id in selected_clients:
            data_loader = client_dataloaders[client_id]
            loss, acc = train_local_step(
                data_loader, G, Fg, Fl,
                optimizer_fg, optimizer_fl,
                lambda_val, gamma_val, epoch, rate, device
            )

        scheduler_fg.step()
        scheduler_fl.step()

        test_acc = compute_test_accuracy(G, Fg, Fl, test_loader)
        accuracy_list.append(test_acc)

        wandb.log({
            "epoch": epoch + 1,
            "test_accuracy": test_acc,
            "lambda": lambda_val,
            "gamma": gamma_val
        })

    labels, probs = compute_predictions_for_roc(G, Fg, Fl, test_loader, device)

    return {
        "accuracy": accuracy_list,
        "predictions": probs,
        "labels": labels,
        "epochs": list(range(1, num_epochs + 1))
    }

def compute_test_accuracy(G, Fg, Fl, test_loader):
    G.eval()
    Fg.eval()
    Fl.eval()
    correct = total = 0

    with torch.no_grad():
        for (data, labels, _) in test_loader:
            if data is None or labels is None or labels.numel() == 0:
                continue
            data, labels = data.to(device), labels.to(device)
            class_labels = labels[:, 0, 0].long() if labels.dim() == 3 else labels[:, 0].long()
            preds = (Fg(G(data)) + Fl(G(data))) / 2
            predicted_classes = preds.argmax(dim=1)
            correct += (predicted_classes == class_labels).sum().item()
            total += class_labels.size(0)

    return (correct / total) * 100 if total > 0 else 0.0

if __name__ == "__main__":
    configs = [
        {"lambda_val": 0.1, "gamma_val": 0.7},
        {"lambda_val": 0.5, "gamma_val": 0.7},
        {"lambda_val": 1.0, "gamma_val": 0.7},
        {"lambda_val": 1.0, "gamma_val": 0.3},
        {"lambda_val": 1.0, "gamma_val": 1.0},
    ]

    for config in configs:
        print(f"\n🔵 Running with λ={config['lambda_val']} γ={config['gamma_val']}")
        wandb.init(project="RQ4_Ablation", name=f"lambda_{config['lambda_val']}_gamma_{config['gamma_val']}")
        results = federated_learning_ablation(
            num_epochs=5,
            data_dir="data",
            num_clients=3,
            lambda_val=config["lambda_val"],
            gamma_val=config["gamma_val"]
        )
        wandb.finish()
