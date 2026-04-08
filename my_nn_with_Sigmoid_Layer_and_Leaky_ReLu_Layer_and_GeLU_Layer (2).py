import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1):
    train_data = pd.read_csv(train_csv_path)
    test_data = pd.read_csv(test_csv_path)

    y_train_full = train_data.iloc[:, 0].to_numpy(np.int64)
    X_train_full = train_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    y_test = test_data.iloc[:, 0].to_numpy(np.int64)
    X_test = test_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    n_val = int(len(X_train_full) * val_split)

    np.random.seed(42)
    val_indices = np.random.choice(len(X_train_full), n_val, replace=False)

    train_mask = np.ones(len(X_train_full), dtype=bool)
    train_mask[val_indices] = False

    X_val = X_train_full[val_indices]
    y_val = y_train_full[val_indices]

    X_train = X_train_full[train_mask]
    y_train = y_train_full[train_mask]

    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Validation labels shape: {y_val.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


class Layer:
    def __init__(self):
        pass

    def forward(self, input):
        return input

    def backward(self, grad_output):
        return grad_output


class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        relu_grad = self.input > 0
        return grad_output * relu_grad


class Sigmoid(Layer):
    def forward(self, input):
        self.input = input
        # Use np.clip to prevent overflow
        input_clipped = np.clip(input, -250, 250)
        return 1 / (1 + np.exp(-input_clipped))

    def backward(self, grad_output):
        sigmoid_output = self.forward(self.input)
        sigmoid_grad = sigmoid_output * (1 - sigmoid_output)
        return grad_output * sigmoid_grad


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, input):
        self.input = input
        return np.where(input > 0, input, self.alpha * input)

    def backward(self, grad_output):
        leaky_relu_grad = np.where(self.input > 0, 1, self.alpha)
        return grad_output * leaky_relu_grad


class GeLU(Layer):
    def forward(self, input):
        self.input = input
        # GeLU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        x = input
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        gelu_approx = 0.5 * x * (1 + np.tanh(sqrt_2_over_pi * (x + 0.044715 * x**3)))
        return gelu_approx

    def backward(self, grad_output):
        x = self.input
        # Derivative of GeLU approximation
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        tanh_arg = sqrt_2_over_pi * (x + 0.044715 * x**3)
        tanh_output = np.tanh(tanh_arg)
        
        # Derivative of tanh
        sech_squared = 1 - tanh_output**2
        
        # Derivative of the argument inside tanh
        d_tanh_arg = sqrt_2_over_pi * (1 + 0.134145 * x**2)
        
        # GeLU derivative
        gelu_grad = 0.5 * (1 + tanh_output) + 0.5 * x * sech_squared * d_tanh_arg
        
        return grad_output * gelu_grad


class Dense(Layer):
    def __init__(self, input_units, output_units, learning_rate=0.1):
        self.learning_rate = learning_rate

        # He initialization: variance proportional to 2/input_units
        self.weights = np.random.randn(input_units, output_units) * np.sqrt(
            2.0 / input_units
        )
        self.biases = np.zeros(output_units)

    def forward(self, input):
        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output):
        # Gradient of loss w.r.t. weights: input^T · grad_output
        grad_weights = np.dot(self.input.T, grad_output)

        # Gradient of loss w.r.t. biases: sum grad_output over batch dimension
        grad_biases = np.sum(grad_output, axis=0)

        # Gradient of loss w.r.t. input: grad_output · weights^T
        grad_input = np.dot(grad_output, self.weights.T)

        # Update parameters using gradient descent
        self.weights = self.weights - self.learning_rate * grad_weights
        self.biases = self.biases - self.learning_rate * grad_biases

        return grad_input


def softmax_crossentropy_with_logits(logits, labels):
    # Create one-hot vectors from labels
    batch_size = logits.shape[0]
    one_hot_labels = np.zeros_like(logits)
    one_hot_labels[np.arange(batch_size), labels] = 1

    # Compute softmax (with numeric stability)
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Compute cross-entropy loss
    loss = -np.sum(one_hot_labels * np.log(softmax_probs + 1e-9)) / batch_size

    # Gradient of cross-entropy loss w.r.t. logits
    grad = (softmax_probs - one_hot_labels) / batch_size

    return loss, grad


def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def forward(network, X):
    activations = []
    input = X

    for layer in network:
        input = layer.forward(input)
        activations.append(input)

    return activations


def predict(network, X):
    """Get predictions from the network"""
    # Get the output of the last layer
    logits = forward(network, X)[-1]
    # Return the class with highest score
    probs = softmax(logits)
    return np.argmax(probs, axis=-1)


def train(network, X, y):
    """Train the network on a batch of examples"""
    # Forward pass
    activations = forward(network, X)
    logits = activations[-1]

    # Compute loss and initial gradient
    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    # Backward pass (backpropagation)
    grad_output = grad_logits
    for i in range(len(network))[::-1]:  # Reversed order
        layer = network[i]
        grad_output = layer.backward(grad_output)

    return loss


def train_mnist_network_with_activation(
    X_train, y_train, X_val, y_val, activation_layer, activation_name, num_epochs=200
):
    """Train a neural network on MNIST dataset using specified activation function.
    
    Args:
        X_train, y_train: Training data and labels
        X_val, y_val: Validation data and labels
        activation_layer: The activation layer class to use
        activation_name: Name of the activation function for display
        num_epochs: Number of training epochs
    """
    # Initialize the network with specified activation
    network = [
        Dense(784, 64),  # Input layer -> Hidden layer 1
        activation_layer(),  # Activation function
        Dense(64, 32),  # Hidden layer 1 -> Hidden layer 2
        activation_layer(),  # Activation function
        Dense(32, 10),  # Hidden layer 2 -> Output layer
    ]

    print(f"\n=== Training with {activation_name} Activation ===")
    print("Network architecture:")
    for i, layer in enumerate(network):
        if isinstance(layer, Dense):
            print(
                f"Layer {i}: Dense ({layer.weights.shape[0]} -> {layer.weights.shape[1]})"
            )
        else:
            print(f"Layer {i}: {layer.__class__.__name__}")

    print(f"\nTraining on {len(X_train)} examples using Gradient Descent (full batch)")

    # Training loop - Gradient Descent uses the entire dataset
    train_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(num_epochs):
        # Train on the entire dataset (full batch Gradient Descent)
        loss = train(network, X_train, y_train)
        train_losses.append(loss)

        train_predictions = predict(network, X_train)
        train_accuracy = np.mean(train_predictions == y_train)
        train_accuracies.append(train_accuracy)

        # Evaluate on validation set
        val_predictions = predict(network, X_val)
        val_accuracy = np.mean(val_predictions == y_val)
        val_accuracies.append(val_accuracy)

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(
                f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Validation Accuracy: {val_accuracy:.4f}"
            )

    return train_losses, train_accuracies, val_accuracies


def compare_activations(X_train, y_train, X_val, y_val, num_epochs=200):
    """Compare performance of different activation functions"""
    
    # Define activation functions to test
    activations = [
        (ReLU, "ReLU"),
        (Sigmoid, "Sigmoid"),
        (LeakyReLU, "LeakyReLU"),
        (GeLU, "GeLU")
    ]
    
    results = {}
    
    for activation_layer, activation_name in activations:
        print(f"\n{'='*60}")
        print(f"Training with {activation_name} Activation Function")
        print(f"{'='*60}")
        
        train_losses, train_accuracies, val_accuracies = train_mnist_network_with_activation(
            X_train, y_train, X_val, y_val, activation_layer, activation_name, num_epochs
        )
        
        results[activation_name] = {
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'val_accuracies': val_accuracies,
            'final_val_accuracy': val_accuracies[-1],
            'final_train_accuracy': train_accuracies[-1],
            'final_loss': train_losses[-1]
        }
    
    # Print comparison summary
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Activation':<15} {'Final Loss':<12} {'Train Acc':<12} {'Val Acc':<12}")
    print("-" * 55)
    
    for activation_name, metrics in results.items():
        print(f"{activation_name:<15} {metrics['final_loss']:<12.4f} "
              f"{metrics['final_train_accuracy']:<12.4f} {metrics['final_val_accuracy']:<12.4f}")
    
    # Plot comparison
    plot_comparison_results(results)
    
    return results


def plot_comparison_results(results):
    """Plot comparison of different activation functions"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Training Loss
    ax1 = axes[0, 0]
    for activation_name, metrics in results.items():
        ax1.plot(metrics['train_losses'], label=activation_name)
    ax1.set_title('Training Loss Comparison')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Training Accuracy
    ax2 = axes[0, 1]
    for activation_name, metrics in results.items():
        ax2.plot(metrics['train_accuracies'], label=activation_name)
    ax2.set_title('Training Accuracy Comparison')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Validation Accuracy
    ax3 = axes[1, 0]
    for activation_name, metrics in results.items():
        ax3.plot(metrics['val_accuracies'], label=activation_name)
    ax3.set_title('Validation Accuracy Comparison')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Final Performance Comparison
    ax4 = axes[1, 1]
    activation_names = list(results.keys())
    final_val_accs = [results[name]['final_val_accuracy'] for name in activation_names]
    final_train_accs = [results[name]['final_train_accuracy'] for name in activation_names]
    
    x = np.arange(len(activation_names))
    width = 0.35
    
    ax4.bar(x - width/2, final_train_accs, width, label='Training Accuracy', alpha=0.8)
    ax4.bar(x + width/2, final_val_accs, width, label='Validation Accuracy', alpha=0.8)
    
    ax4.set_title('Final Performance Comparison')
    ax4.set_xlabel('Activation Function')
    ax4.set_ylabel('Accuracy')
    ax4.set_xticks(x)
    ax4.set_xticklabels(activation_names)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Load MNIST data
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        "./mnist_train.csv", "./mnist_test.csv", val_split=0.1
    )
    
    # Compare different activation functions
    results = compare_activations(X_train, y_train, X_val, y_val, num_epochs=200)
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETED")
    print(f"{'='*60}")
    print("All activation functions have been trained and compared.")
    print("The plots show the performance comparison across different metrics.")
    print("You can analyze which activation function works best for this MNIST classification task.")
