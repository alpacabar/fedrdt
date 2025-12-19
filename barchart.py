import matplotlib.pyplot as plt
import numpy as np

# Sample data
clients = ['Client 1', 'Client 2', 'Client 3']
accuracy_fixed = [45.3, 45.3, 45.3]
accuracy_adaptive = [53.2, 53.1, 53.8]
epsilon_fixed = [1.0, 1.0, 1.0]
epsilon_adaptive = [3.51, 3.51, 3.55]

x = np.arange(len(clients))
width = 0.35

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Bar colors
color_fixed = '#999999'      # medium gray
color_adaptive = '#444444'   # dark gray

# Accuracy plot
ax1.bar(x - width/2, accuracy_fixed, width, color=color_fixed, label='Fixed ε')
ax1.bar(x + width/2, accuracy_adaptive, width, color=color_adaptive, label='Adaptive ε')
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('Accuracy by Client')
ax1.set_xticks(x)
ax1.set_xticklabels(clients)
ax1.legend()

# Privacy budget plot
ax2.bar(x - width/2, epsilon_fixed, width, color=color_fixed, label='Fixed ε')
ax2.bar(x + width/2, epsilon_adaptive, width, color=color_adaptive, label='Adaptive ε')
ax2.set_ylabel('ε total')
ax2.set_title('Privacy Budget by Client')
ax2.set_xticks(x)
ax2.set_xticklabels(clients)
ax2.legend()

plt.tight_layout()
plt.show()
