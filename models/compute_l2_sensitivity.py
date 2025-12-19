import torch

# Define sigma (standard deviation of the Gaussian noise)
sigma = 1.0  # Adjust based on your requirements

# Function to calculate L2-sensitivity of gradients
def compute_l2_sensitivity(gradients):
    """
    Compute the L2-sensitivity of the gradients.
    
    Args:
    - gradients (list of tensors): Gradients of the model parameters.
    
    Returns:
    - l2_sensitivity (float): L2-sensitivity of the gradients.
    """
    if not gradients:
        print("No gradients provided. Returning default sensitivity.")
        return 1e-10

    valid_gradients = [g for g in gradients if g is not None and torch.isfinite(g).all()]
    if not valid_gradients:
        print("No valid gradients found. Returning default sensitivity.")
        return 1e-10

    l2_norms = [torch.norm(g).item() for g in valid_gradients]
    print(f"Gradient Norms: {l2_norms}")

    # Compute L2-sensitivity as the maximum norm
    l2_sensitivity = max(l2_norms)
    print(f"L2 Sensitivity: {l2_sensitivity}")

    return max(l2_sensitivity, 1e-10)  # Ensure a minimum value to avoid division by zero

# Function to add adaptive noise to gradients
def add_adaptive_noise(gradients, l2_sensitivity, sigma):
    """
    Add adaptive Gaussian noise to gradients based on their L2-sensitivity.
    
    Args:
    - gradients (list of tensors): Gradients of the model parameters.
    - l2_sensitivity (float): Computed L2-sensitivity.
    - sigma (float): Standard deviation of the Gaussian noise.
    
    Returns:
    - List of gradients with added noise.
    """
    noise_scale = min(sigma / l2_sensitivity, 10.0)  # Clamp noise scale
    print(f"Noise Scale: {noise_scale}")

    noisy_gradients = [
        g + torch.normal(mean=0, std=noise_scale, size=g.size(), device=g.device)
        if g is not None else None
        for g in gradients
    ]

    if noisy_gradients:
        print(f"First gradient with adaptive noise: {noisy_gradients[0]}")
    return noisy_gradients

# Example usage
if __name__ == "__main__":
    # Simulate model gradients for demonstration
    gradients = [torch.randn(100, 100) for _ in range(5)]

    # Check for NaN or infinite gradients
    gradients = [torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) for g in gradients]

    # Calculate L2-sensitivity
    l2_sensitivity = compute_l2_sensitivity(gradients)
    print(f"L2 Sensitivity of gradients: {l2_sensitivity}")

    # Add adaptive noise to gradients
    noisy_gradients = add_adaptive_noise(gradients, l2_sensitivity, sigma)

    # Log noisy gradients for debugging
    for i, grad in enumerate(noisy_gradients[:3]):  # Show only the first 3 for brevity
        print(f"Noisy Gradient {i}: {grad}")
