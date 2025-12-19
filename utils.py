import torch
import numpy as np
from copy import deepcopy
from sklearn.metrics import roc_auc_score, f1_score

# Define device (GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 4 # Ensure this matches your main script

def fed_avg(client_models, data_sizes):
    """
    Performs the Federated Averaging (FedAvg) algorithm.
    Takes a list of client model state_dicts and their data sizes.
    """
    if not client_models:
        raise ValueError("No client models provided for aggregation.")

    # Get the keys from the first model
    avg_dict = deepcopy(client_models[0])
    
    
    # Zero out the accumulator
    for key in avg_dict:
        # We need to make sure the accumulator is a float tensor
        # avg_dict[key] = torch.zeros_like(avg_dict[key], dtype=torch.float3Next)
        # NEW CORRECTED LINE
        avg_dict[key] = torch.zeros_like(avg_dict[key], dtype=torch.float32)
    
    total_data_size = sum(data_sizes)

    # Sum all client model parameters, weighted by their data size
    for i, client_dict in enumerate(client_models):
        weight = data_sizes[i] / total_data_size
        for key in avg_dict:
            if key in client_dict:
                # Ensure all params are float for aggregation
                avg_dict[key] += client_dict[key].float() * weight
            else:
                print(f"Warning: key {key} not in client model during aggregation.")
    
    return avg_dict


def evaluate_model(G, Fg, test_loader, device):
    """
    Computes Accuracy, F1 (Macro), and AUC (Macro) for the global model.
    """
    G.eval()
    Fg.eval()
    
    all_probs = []
    all_preds = []
    all_labels = []

    # Ensure NUM_CLASSES is defined or passed to this function for proper AUC calculation
    # For simplicity, assuming NUM_CLASSES is globally accessible.
    
    with torch.no_grad():
        for batch_idx, (data, labels, _) in enumerate(test_loader):
            if data is None or labels is None or labels.numel() == 0:
                continue

            data = data.to(device)

            # 💥 CORRECTED LOGIC: Only the conditional block should assign class_labels
            if labels.dim() == 1:
                # Mandible Data (Binary Classification): Expected shape (Batch_Size,)
                class_labels = labels.long().to(device)
            elif labels.dim() >= 2 and labels.size(-1) == 5: 
                # YOLO/Object Detection Data: Expected shape (Batch_Size, Max_Boxes, 5)
                class_labels = labels[:, 0, 0].long().to(device)
            else:
                # Fallback for unexpected shapes
                continue 
            
            # --- The problematic line is REMOVED ---
            
            logits = Fg(G(data)) 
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

    # Calculate metrics
    accuracy = (all_preds == all_labels).mean() * 100
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # OvR AUC for macro-average
    try:
        # Assuming NUM_CLASSES is passed or available, otherwise this check will fail.
        # if len(np.unique(all_labels)) < NUM_CLASSES:
        #     print(f"Warning: Only {len(np.unique(all_labels))} classes present... AUC may be skewed.")
        
        # Need to know the total number of classes if the current batch is binary (2 classes)
        # but the metric function expects 4 classes (from FedRDT training).
        # We assume the model logits output the correct size for the task (2 for Mandible).
        
        auc = roc_auc_score(all_labels, all_probs, average='macro', multi_class='ovr')
    except ValueError as e:
        print(f"Warning: Could not compute AUC. {e}")
        auc = 0.0
    
    return accuracy, f1, auc