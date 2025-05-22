import matplotlib.pyplot as plt

def plot_history(train_losses, test_losses, accuracies):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.legend()
    plt.title('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(accuracies, label='Accuracy')
    plt.legend()
    plt.title('Accuracy')

    plt.show()