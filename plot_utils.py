import matplotlib.pyplot as plt

def plot_results(fedavg_results, fedprox_results, fedsgd_results, fedrdt_results):
    # Determine the maximum number of epochs
    max_epochs = max(
        len(fedavg_results['accuracy']),
        len(fedprox_results['accuracy']),
        len(fedsgd_results['accuracy']),
        len(fedrdt_results['accuracy'])
    )
    epochs = range(1, max_epochs + 1)

    # Extend accuracy lists to match max_epochs if they contain only one value
    def extend_accuracy(accuracy, max_epochs):
        return accuracy + [accuracy[-1]] * (max_epochs - len(accuracy))

    fedavg_accuracy = extend_accuracy(fedavg_results['accuracy'], max_epochs)
    fedprox_accuracy = extend_accuracy(fedprox_results['accuracy'], max_epochs)
    fedsgd_accuracy = extend_accuracy(fedsgd_results['accuracy'], max_epochs)
    fedrdt_accuracy = extend_accuracy(fedrdt_results['accuracy'], max_epochs)

    # Plot each method's accuracy
    plt.figure()
    plt.plot(epochs, fedavg_accuracy, label='FedAvg')
    plt.plot(epochs, fedprox_accuracy, label='FedProx')
    plt.plot(epochs, fedsgd_accuracy, label='Fed_SGD')
    plt.plot(epochs, fedrdt_accuracy, label='Fed_RDT')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Accuracy Comparison')
    plt.show()

