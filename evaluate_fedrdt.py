import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize

from fed_rdt import FeatureExtractor, Classifier
from utils import compute_predictions_for_roc
from sampler import get_client_dataloaders

# === CONFIG ===
METHOD = "fedsgd"  # Choose: "FedAvg", "FedProx", "FedSGD", "FedRDT"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load test data ===
data_dir = "data"
num_clients = 3
_, test_loader = get_client_dataloaders(data_dir, num_clients)

# === Initialize models ===
G = FeatureExtractor().to(device)
input_size = G.get_output_size((1,1,256,256))
Fg = Classifier(input_size, num_classes=4).to(device)
Fl = Classifier(input_size, num_classes=4).to(device) if METHOD == "FedRDT" else None

# === Load model weights ===
if METHOD == "FedRDT":
    G.load_state_dict(torch.load('G_model.pth'))
    Fg.load_state_dict(torch.load('Fg_model.pth'))
    Fl.load_state_dict(torch.load('Fl_model.pth'))
else:
    G.load_state_dict(torch.load(f"{METHOD.lower()}_G.pth"))
    Fg.load_state_dict(torch.load(f"{METHOD.lower()}_Fg.pth"))
print(f"✅ {METHOD} models loaded successfully!")

# === Compute ROC + AUC ===
labels, probs = compute_predictions_for_roc(G, Fg, Fl, test_loader, device)

unique_classes = np.unique(labels)
print(f"✅ Unique classes in test data: {unique_classes}")

# Binarize labels for multi-class ROC
labels_bin = label_binarize(labels, classes=[0,1,2,3])

if probs.ndim == 1 or probs.shape[1] != 4:
    raise ValueError(f"⚠️ compute_predictions_for_roc() should return probs of shape (N_samples,4)! Got: {probs.shape}")

fpr, tpr, roc_auc = {}, {}, {}
colors = ['blue', 'red', 'green', 'purple']

plt.figure(figsize=(8,6))
for i, color in zip(range(4), colors):
    fpr[i], tpr[i], _ = roc_curve(labels_bin[:,i], probs[:,i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f'Class {i} (AUC={roc_auc[i]:.2f})')

plt.plot([0,1], [0,1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'Multi-Class ROC Curve ({METHOD})')
plt.legend(loc='lower right')
plt.grid(alpha=0.2)
plt.savefig(f'roc_{METHOD.lower()}_multiclass.png', dpi=300, bbox_inches='tight')
plt.show()

# === Predictions for F1 & Confusion Matrix ===
G.eval(); Fg.eval(); 
if Fl: Fl.eval()

all_true, all_pred = [], []
with torch.no_grad():
    for data, labels_batch, _ in test_loader:
        if data is None or labels_batch is None or labels_batch.numel() == 0:
            continue
        data = data.to(device)
        class_labels = labels_batch[:,0,0].long() if labels_batch.dim()==3 else labels_batch[:,0].long()
        preds = (Fg(G(data)) + Fl(G(data)))/2 if Fl else Fg(G(data))
        predicted_classes = preds.argmax(dim=1)
        all_true.extend(class_labels.cpu().numpy())
        all_pred.extend(predicted_classes.cpu().numpy())

f1 = f1_score(all_true, all_pred, average='macro')
print(f"✅ {METHOD} F1-score (macro): {f1:.4f}")

cm = confusion_matrix(all_true, all_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues', values_format='d')
plt.title(f'Confusion Matrix ({METHOD})')
plt.savefig(f'confusion_matrix_{METHOD.lower()}.png', dpi=300, bbox_inches='tight')
plt.show()
