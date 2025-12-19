from fed_avg import train_fed_avg
from fed_prox import train_fed_prox
from fed_rdt import federated_learning_with_selection
from fed_sgd import train_fed_sgd
from plot_utils import plot_results

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

# Set experiment parameters
num_epochs = 3 #reduce from 20 
num_clients = 3
data_dir = "data"

def plot_roc(all_results, num_classes=4):
    plt.figure(figsize=(8, 6))

    for method, results in all_results.items():
        if 'predictions' not in results or 'labels' not in results:
            print(f"Skipping {method}: Missing predictions or labels.")
            continue

        y_pred = results['predictions']
        y_true = results['labels']

        # Check if predictions are softmax probs or just class labels
        if y_pred.ndim == 1 or y_pred.shape[1] == 1:
            print(f"⚠️ Skipping {method}: Predictions are class indices, not probabilities.")
            continue  # Skip this method

        # Binarize true labels (e.g., one-hot)
        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

        # Compute ROC for each class, then average
        fpr = dict()
        tpr = dict()
        roc_auc = dict()

        for i in range(num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], label=f'{method} (Class {i} AUC = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (1-vs-Rest, Per-Class)')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("roc_comparison.png")
    plt.show()


print("Starting the Comparative Baseline Experiment")

print("Starting FedAvg training...")
fedavg_results = train_fed_avg(num_epochs, data_dir, num_clients)
fedavg_results['epochs'] = list(range(1, num_epochs + 1))
print("Finished FedAvg training.")

print("Starting FedProx training...")
fedprox_results = train_fed_prox(num_epochs, data_dir, num_clients)
fedprox_results['epochs'] = list(range(1, num_epochs + 1))
print("Finished FedProx training.")

print("Starting FedSGD training...")
fedsgd_results = train_fed_sgd(num_epochs, data_dir, num_clients)
fedsgd_results['epochs'] = list(range(1, num_epochs + 1))
print("Finished FedSGD training.")

print("Starting Fed_RDT training...")
fedrdt_results = federated_learning_with_selection(num_epochs, data_dir, num_clients, num_clients)
fedrdt_results['epochs'] = list(range(1, num_epochs + 1))
print("Finished Fed_RDT training.")

# Plot the results using matplotlib
print("=========================")
print(f"FedAvg Results: {fedavg_results}")
print(f"FedProx Results: {fedprox_results}")
print(f"FedSGD Results: {fedsgd_results}")
print(f"FedRDT Results: {fedrdt_results}")
plot_results(fedavg_results, fedprox_results, fedsgd_results, fedrdt_results)

plot_roc({
    "FedAvg": fedavg_results,
    "FedProx": fedprox_results,
    "FedSGD": fedsgd_results,
    "FedRDT": fedrdt_results
})  


