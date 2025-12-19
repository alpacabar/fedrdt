import os
import numpy as np
import torch
from models.sensitivity_classification import classify_sensitivity_with_reason, SENSITIVITY_LEVELS
import logging

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parameters for privacy-utility trade-off
alpha = 0.5  # Privacy-utility trade-off weight
gamma = 0.9  # Rate smoothing factor
lambda_val = 0.1  # Trade-off factor
eta = 1e-5  # Small constant for stability

# Dictionary to track Rate values per client
client_rates = {}
logging.basicConfig(level=logging.WARNING)


### 🔹 Noise and Privacy Functions ###

def calculate_noise_level(sensitivity, rate, epoch=None, total_epochs=None):
    """
    Calculates the noise standard deviation (sigma) based on the RDT heuristic.
    """
    #base_noise = {'High': 0.3, 'Moderate': 0.2, 'Low': 0.1}[sensitivity]
    # This is the NEW code with 10x less noise
    # base_noise = {'High': 0.03, 'Moderate': 0.02, 'Low': 0.01}[sensitivity]
    # This is your NEW code with 100x less noise
    # base_noise = {'High': 0.003, 'Moderate': 0.002, 'Low': 0.001}[sensitivity]
    # This is your NEW code with 1000x less noise than the original
    base_noise = {'High': 0.0003, 'Moderate': 0.0002, 'Low': 0.0001}[sensitivity]   

    # Calculate epsilon based on the RDT rate
    # epsilon = lambda_val * np.log(1 + (1 / (rate + eta)))

    # NEW (CORRECTED) LOGIC
    epsilon = lambda_val * np.log(1 + rate + eta)
    
    # Calculate noise_sigma (std dev) as per Algorithm 1
    # sigma = (1 / epsilon) * BaseNoise
    # noise_sigma = np.clip((1 / (epsilon + 1e-6)) * base_noise, 0.05, 0.5)

    # NEW CORRECTED LINE
    noise_sigma = np.clip((1 / (epsilon + 1e-6)) * base_noise, 0.0, 0.5)

    if epoch is not None and total_epochs is not None:
        # Apply decay
        decay_factor = max((total_epochs - epoch) / total_epochs, 0)
        noise_sigma *= decay_factor

    return noise_sigma

def compute_l2_sensitivity(gradients):
    """
    Computes the L2 norm of a list of gradients.
    Note: In standard DP, sensitivity is bounded by the clipping norm,
    so this function is not typically used for noise calibration.
    """
    valid_grads = [torch.norm(g) for g in gradients if g is not None and g.numel() > 0]
    if len(valid_grads) == 0:
        return 0.1
    return torch.norm(torch.stack(valid_grads), p=2).item()


def apply_dp_to_gradient(gradient, noise_sigma, max_norm=2.0):
    """
    Applies Differential Privacy to a *single* gradient.
    This function performs correct Clip-then-Noise.
    """
    if gradient is None:
        raise ValueError("Gradient is None. Ensure the backward pass has been computed.")

    # --- 1. CLIP FIRST ---
    # Clip the gradient to bound its L2 norm (sensitivity)
    grad_norm = torch.norm(gradient)
    clipping_factor = min(1.0, max_norm / (grad_norm + 1e-6))
    clipped_gradient = gradient * clipping_factor

    # --- 2. ADD NOISE SECOND ---
    # Add Gaussian noise calibrated to the (now bounded) sensitivity.
    # The noise_sigma *is* the standard deviation.
    noise = torch.normal(mean=0.0, std=noise_sigma, size=gradient.size(), device=gradient.device)
    dp_gradient = clipped_gradient + noise

    return dp_gradient


def optimize_epsilon(rate):
    """
    Optimize the privacy budget (epsilon) using RDT-based noise scaling.
    """
    return lambda_val * np.log(1 + (1 / (rate + eta)))

def update_client_rate(client_id, utility, distortion):
    """
    Updates the RDT rate for a specific client.
    """
    prev_rate = client_rates.get(client_id, 1.0) # Default to 1.0
    new_rate = gamma * prev_rate + (1 - gamma) * (utility / (distortion + eta))
    client_rates[client_id] = max(new_rate, 0.05)  # Ensure minimum rate of 0.05
    return new_rate

def compute_utility(G, model, data_loader):
    """
    Computes the accuracy (utility) of a model on a given dataloader.
    """
    model.to(device)
    G.to(device)
    model.eval()
    G.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for batch in data_loader:
            data, labels, _ = batch if len(batch) == 3 else (*batch, None)
            if data is None or labels is None or data.numel() == 0:
                continue
            
            data = data.to(device)
            # Correct label processing from fed_rdt.py
            labels = labels[:, 0].long().to(device) if labels.dim() == 2 else labels[:, 0, 0].long().to(device)

            features = G(data)
            # Get logits directly. Softmax is not needed for argmax.
            logits = model(features)
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total if total > 0 else 0.0


def compute_distortion(global_params, client_params):
    """
    Computes the L2 distance (distortion) between two model state dictionaries.
    """
    total_distortion = 0.0
    for key in global_params.keys():
        if key in client_params:

            # --- START FIX ---
            # Only compute norm for float tensors (weights, biases, running_mean, etc.)
            # This will skip integer buffers like 'num_batches_tracked'
            if global_params[key].dtype.is_floating_point:
                g_param = global_params[key].to(device)
                c_param = client_params[key].to(device)
                total_distortion += torch.norm(g_param - c_param).item()
            # --- END FIX ---

        else:
            logging.warning(f"⚠️ Warning: {key} missing from client parameters!")
    return total_distortion


def select_sensitive_clients(client_dataloaders, num_clients_to_select, G, Fg):
    """
    Selects clients based on their RDT rate.
    
    CRITICAL FLAW: This function is logically incorrect as written.
    It calculates utility/distortion *before* training, and uses a
    random number for distortion.
    """
    client_scores = {}

    for client_id, dataloader in client_dataloaders.items():
        sensitivities = []
        for data, labels, image_paths in dataloader:
            for image_path in image_paths:
                label_path = os.path.splitext(image_path)[0] + ".txt"
                sensitivity, _ = classify_sensitivity_with_reason(image_path, label_path)
                sensitivities.append(SENSITIVITY_LEVELS[sensitivity])

        avg_sensitivity = np.mean(sensitivities) if sensitivities else SENSITIVITY_LEVELS['Low']
        
        # This utility is based on the *old* global model, not the *new* client model
        utility = compute_utility(G, Fg, dataloader)
        
        # ----------------------------------------------------------------------
        # TODO: CRITICAL FLAW HERE
        # This distortion is a RANDOM PLACEHOLDER.
        # This makes your entire RDT framework non-functional.
        distortion = np.random.uniform(0.01, 0.1)
        
        # To fix this, you must change your workflow:
        # 1. CLIENT trains (gets new_client_model)
        # 2. CLIENT computes distortion between (global_model) and (new_client_model)
        # 3. CLIENT computes utility using (new_client_model)
        # 4. CLIENT updates its rate.
        # 5. CLIENT sends its (model_delta) and (new_rate) to server.
        # 6. SERVER uses the (new_rate) for the *next* round's selection.
        #
        # For now, this function is just selecting based on a random value.
        # ----------------------------------------------------------------------

        rate = update_client_rate(client_id, utility, distortion)
        client_scores[client_id] = rate

    num_clients_to_select = min(num_clients_to_select, len(client_scores))
    return sorted(client_scores, key=client_scores.get, reverse=True)[:num_clients_to_select]


### 🔹 Main Logic for Profiling (Testing) ###
if __name__ == "__main__":
    # (The main test block is unchanged)
    image_dir = r'C:\Users\zira\fed_rdt\data\client_1\images'
    label_dir = r'C:\Users\zira\fed_rdt\data\client_1\labels'

    image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if img.endswith(".jpg")]
    label_paths = [
        os.path.join(label_dir, os.path.splitext(os.path.basename(img))[0] + ".txt") for img in image_paths
    ]

    noise_levels = []
    epsilons = []
    sensitivity_counts = {"High": 0, "Moderate": 0, "Low": 0}

    for image_path, label_path in zip(image_paths, label_paths):
        try:
            sensitivity, reason = classify_sensitivity_with_reason(image_path, label_path)
            sensitivity_counts[sensitivity] += 1
            client_id = "client_1" 
            prev_rate = client_rates.get(client_id, 1.0)
            
            # Get the noise sigma
            noise_sigma = calculate_noise_level(sensitivity, prev_rate)
            epsilon = optimize_epsilon(prev_rate)
            
            noise_levels.append(noise_sigma)
            epsilons.append(epsilon)

            print(f"Image: {os.path.basename(image_path)}, Sensitivity: {sensitivity}, Reason: {reason}")
            print(f"Noise Sigma: {noise_sigma}, Epsilon: {epsilon}")
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")

    print(f"Sensitivity Distribution: {sensitivity_counts}")
    print(f"Average Noise Sigma: {np.mean(noise_levels):.4f}")
    print(f"Average Epsilon: {np.mean(epsilons):.4f}")