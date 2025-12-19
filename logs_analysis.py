import os
import pandas as pd
import matplotlib.pyplot as plt

# Define the path to the logs directory
log_dir = r"C:\Users\zira\fed_rdt\logs"

# Number of clients and epochs
clients = [1, 2, 3]
num_epochs = 20

# Dictionary to store mean losses per client
client_losses = {client: [] for client in clients}

# Iterate through each client and epoch to aggregate mean losses
for client in clients:
    for epoch in range(1, num_epochs + 1):
        file_path = os.path.join(log_dir, f"client_{client}_epoch_{epoch}.csv")

        # Check if file exists before processing
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)

            # Ensure "Loss" column exists before aggregating
            if "Loss" in df.columns:
                mean_loss = df["Loss"].mean()
                client_losses[client].append(mean_loss)
            else:
                print(f"Warning: 'Loss' column missing in {file_path}")
                client_losses[client].append(None)  # Fill missing data with None
        else:
            print(f"Warning: File not found for epoch {epoch}")
            client_losses[client].append(None)

# Create a DataFrame for visualization
loss_df = pd.DataFrame(client_losses)
loss_df["Epoch"] = range(1, num_epochs + 1)

# Plot the combined loss trends
plt.figure(figsize=(10, 5))
for client in clients:
    plt.plot(loss_df["Epoch"], loss_df[client], marker="o", linestyle="-", label=f"Client {client}")

plt.xlabel("Epoch")
plt.ylabel("Mean Loss")
plt.title("Training Loss Trends Across Clients")
plt.legend()
plt.grid(True)
plt.show()
