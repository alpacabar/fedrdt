from fed_rdt import train_fed_rdt  # your core training function
from privacy_accounting import get_total_privacy  # for ε estimation

param_grid = {
    'lambda': [0.1, 0.5, 1.0],
    'gamma': [0.3, 0.7, 1.0],
    'sensitivity_ratio': ['low', 'medium', 'high'],  # simulate via dataset split
}

default_config = {
    'lambda': 0.5,
    'gamma': 0.7,
    'sensitivity_ratio': 'medium',
}

results = []

for param_name, values in param_grid.items():
    for value in values:
        config = default_config.copy()
        config[param_name] = value  # override one param

        print(f"\n[Running Ablation: {param_name} = {value}]")

        accuracy, sigma_used = train_fed_rdt(
            epochs=5,  # quick ablation run
            lambda_rdt=config['lambda'],
            gamma=config['gamma'],
            sensitivity_split=config['sensitivity_ratio']
        )

        # Compute ε using Moments Accountant (assuming 5 steps)
        eps_total = get_total_privacy(sigma=sigma_used, num_steps=5)

        print(f"> Final Accuracy: {accuracy:.2f}%")
        print(f"> Total Privacy Loss (ε): {eps_total:.2f}")

        results.append({
            'param': param_name,
            'value': value,
            'accuracy': accuracy,
            'epsilon': eps_total
        })
