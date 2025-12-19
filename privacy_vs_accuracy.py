import wandb
import matplotlib.pyplot as plt
from fed_rdt import *

# Initialize wandb project for logging
wandb.init(project="privacy-accuracy-tradeoff", entity="nareumidaero-pusan-national-university")

# Lists to store results
epsilons = []
accuracies = []

def run_experiment_with_privacy(epsilon, G, Fg, Fl, optimizer_fg, optimizer_fl, criterion, dataloaders, num_epochs):
    # Apply differential privacy based on epsilon for each experiment
    for epoch in range(num_epochs):
        for client_id, data_loader in enumerate(dataloaders):
            train_local_step(data_loader, G, Fg, Fl, optimizer_fg, optimizer_fl, criterion, device, client_id, data_dir, epsilon)
    
    # **Evaluate the model after training**
    accuracy = evaluate_model(G, Fg, Fl, dataloaders)  # New function call to assess model accuracy after training
    wandb.log({"epsilon": epsilon, "accuracy": accuracy})
    
    return accuracy

# Initialize client dataloaders
data_dir = "data"  # Adjust the path as needed
num_clients = 3
client_dataloaders, _ = get_client_dataloaders(data_dir, num_clients)

# Varying ε-values and running experiments
for epsilon in [0.01, 0.05, 0.1, 0.5, 1.0]:
    # Re-initialize models and optimizers for each epsilon run
    G = FeatureExtractor().to(device)
    Fg = Classifier(input_size, num_classes=4).to(device)
    Fl = Classifier(input_size, num_classes=4).to(device)
    optimizer_fg = optim.Adam(Fg.parameters(), lr=0.001)
    optimizer_fl = optim.Adam(Fl.parameters(), lr=0.001)
    
    # Run experiment and evaluate the model
    acc = run_experiment_with_privacy(epsilon, G, Fg, Fl, optimizer_fg, optimizer_fl, criterion, client_dataloaders, num_epochs)
    epsilons.append(epsilon)
    accuracies.append(acc)


# **Plot Privacy-Accuracy Trade-off**
plt.figure(figsize=(8, 6))
plt.plot(epsilons, accuracies, marker='o')
plt.xlabel('Privacy Budget (ε)')
plt.ylabel('Model Accuracy')
plt.title('Privacy vs Accuracy Trade-off')
plt.grid(True)
plt.show()
