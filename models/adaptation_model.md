import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from models.adaptive_profiling import calculate_sensitivity_profile, apply_adaptive_noise  # Assuming these functions are defined

# Model Definitions: Feature Extractor G, Global Classifier Fg, Local Classifier Fl
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        # Define the layers for feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
    
    def forward(self, x):
        return self.features(x)

class Classifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(Classifier, self).__init__()
        # Define a simple classifier for global/local tasks
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.fc(x)

# Initialize Models
G = FeatureExtractor()
Fg = Classifier(64 * 64, num_classes=10)  # Example classifier with 10 classes
Fl = Classifier(64 * 64, num_classes=10)

# Define Losses and Optimizers
criterion = nn.CrossEntropyLoss()
optimizer_g = optim.Adam(G.parameters(), lr=0.001)
optimizer_fg = optim.Adam(Fg.parameters(), lr=0.001)
optimizer_fl = optim.Adam(Fl.parameters(), lr=0.001)

# Discrepancy Loss Function
def discrepancy_loss(preds_fg, preds_fl):
    return torch.mean(torch.abs(preds_fg - preds_fl))

# Mixed-up data augmentation function
def mixup_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# Training Process for Local Institution with Adaptive Profiling
def train_local_step(data_loader, G, Fg, Fl):
    G.train()
    Fg.train()
    Fl.train()

    for data, target in data_loader:
        # Extract features
        features = G(data)
        
        # Classifier predictions
        preds_fg = Fg(features)
        preds_fl = Fl(features)
        
        # Maximize discrepancy between classifiers
        loss_discrepancy = discrepancy_loss(preds_fg, preds_fl)
        loss = criterion(preds_fg, target) + criterion(preds_fl, target) - loss_discrepancy
        
        optimizer_g.zero_grad()
        optimizer_fg.zero_grad()
        optimizer_fl.zero_grad()
        loss.backward()

        # Apply sensitivity profiling to determine adaptive noise level
        sensitivity = calculate_sensitivity_profile(data)  # Sensitivity profiling
        apply_adaptive_noise(G, sensitivity)  # Apply noise to gradients
        apply_adaptive_noise(Fg, sensitivity)
        apply_adaptive_noise(Fl, sensitivity)
        
        # Update the models
        optimizer_g.step()
        optimizer_fg.step()
        optimizer_fl.step()

        # Optionally mix up source and target data for more robust adaptation
        mixed_x, y_a, y_b, lam = mixup_data(data, target)
        preds_mixed_fg = Fg(G(mixed_x))
        preds_mixed_fl = Fl(G(mixed_x))
        mixup_loss = lam * criterion(preds_mixed_fg, y_a) + (1 - lam) * criterion(preds_mixed_fg, y_b)
        mixup_loss.backward()
        optimizer_fg.step()
        optimizer_fl.step()

# FedAvg Aggregation Function
#def fed_avg(global_model_params, local_model_params, data_sizes):
    """
    Implements FedAvg to aggregate local model parameters.
    
    Args:
        global_model_params: The global model's parameters (initialized or from previous round).
        local_model_params: List of parameter dictionaries from all clients (one per client).
        data_sizes: List of the number of data points at each client.
    
    Returns:
        Aggregated global model parameters.
    """

    total_data_points = sum(data_sizes)
    
    # Initialize new global model parameters (start with zero values)
    averaged_params = {}
    
    for key in global_model_params.keys():
        averaged_params[key] = torch.zeros_like(global_model_params[key])
    
    # Perform weighted average of each parameter
    for client_params, data_size in zip(local_model_params, data_sizes):
        weight = data_size / total_data_points
        for key in client_params.keys():
            averaged_params[key] += weight * client_params[key]
    
    return averaged_params

# Sample federated communication process
def upload_to_server(local_model_params, data_sizes):
    # Simulate uploading model parameters to the global server
    global_params_G = fed_avg(G.state_dict(), [params['G'] for params in local_model_params], data_sizes)
    global_params_Fg = fed_avg(Fg.state_dict(), [params['Fg'] for params in local_model_params], data_sizes)
    global_params_Fl = fed_avg(Fl.state_dict(), [params['Fl'] for params in local_model_params], data_sizes)
    
    return [global_params_G, global_params_Fg, global_params_Fl]

# Simulated federated training loop
def federated_training(num_epochs, data_loaders, data_sizes):
    for epoch in range(num_epochs):
        local_params = []
        
        # Each institution performs local training
        for client_loader in data_loaders:
            train_local_step(client_loader, G, Fg, Fl)
            
            # Collect the trained model parameters
            local_params.append({
                'G': G.state_dict(),
                'Fg': Fg.state_dict(),
                'Fl': Fl.state_dict()
            })
        
        # Upload local models to server and perform aggregation (FedAvg)
        global_params = upload_to_server(local_params, data_sizes)
        
        # Update local models with aggregated global parameters
        G.load_state_dict(global_params[0])
        Fg.load_state_dict(global_params[1])
        Fl.load_state_dict(global_params[2])
        
        print(f"Epoch {epoch+1}/{num_epochs} completed")

# Sample usage
num_epochs = 10
data_sizes = [1000, 1500, 1200]  # Example number of data points for each client
train_loaders = [client_loader1, client_loader2, client_loader3]  # Loaders for clients

federated_training(num_epochs, train_loaders, data_sizes)
"""