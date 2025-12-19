import numpy as np

# Define sigma (standard deviation of the Gaussian noise)
sigma = 1.0  # Adjust this value based on your privacy requirements

# Function to calculate the RDP privacy budget for Gaussian noise
def compute_rdp(sigma, num_steps, order):
    """
    Computes RDP for Gaussian mechanism.
    
    Args:
    - sigma (float): Standard deviation of the Gaussian noise.
    - num_steps (int): Number of federated learning steps.
    - order (float): Order of the RDP.
    
    Returns:
    - rdp (float): Rényi Differential Privacy budget.
    """
    return num_steps * (1 / (2 * sigma ** 2) * (order - 1))

# Function to compute the final DP epsilon from RDP
def get_epsilon(delta, rdp, order):
    """
    Converts RDP to epsilon-DP.
    
    Args:
    - delta (float): Probability of the DP bound being broken.
    - rdp (float): Rényi Differential Privacy budget.
    - order (float): Order of the RDP.
    
    Returns:
    - epsilon (float): DP epsilon parameter.
    """
    return rdp - np.log(delta) / (order - 1)

# Parameters
num_steps = 50  # Number of federated learning steps
order = 10  # RDP order
delta = 1e-5  # Probability of breaking the DP bound

# Calculate RDP and DP epsilon
rdp = compute_rdp(sigma, num_steps, order)
epsilon = get_epsilon(delta, rdp, order)

print(f"RDP (Order {order}): {rdp}")
print(f"DP Epsilon (ε) with δ={delta}: {epsilon}")
