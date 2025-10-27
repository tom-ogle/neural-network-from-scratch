import numpy as np
import torch
from matplotlib import pyplot as plt

from single_layer.helpers import mini_batch_random_indices_splits, softmax


# Use for initialising relu layer weights
def init_weights_he(fan_in, fan_out):
    return np.random.normal(0, np.sqrt(2 / fan_in), size=(fan_in, fan_out))


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def cross_entropy_loss(y, y_hat, regularisation_strength, W1, W2):
    n = y_hat.shape[0]
    y_hat_clipped_to_avoid_log_of_zero = np.clip(y_hat, 1e-12, 1.0)
    loss = -np.sum(y * np.log(y_hat_clipped_to_avoid_log_of_zero)) / n
    loss += (regularisation_strength / (2 * n)) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
    return loss


# y_train and y_validation must be one hot encoded
def train_two_layer(X_train, y_train, X_validation, y_validation, W1, b1, W2, b2, learning_rate,
                    max_num_epochs, regularization_strength, mini_batch_size, momentum,
                    early_stop_delta=1e-6, early_stop_patience=100):
    n = X_train.shape[0]
    # Set up tracking
    val_losses = []
    train_losses = []
    # Set up early stopping based on loss
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    best_W1 = W1.copy()
    best_b1 = b1.copy()
    best_W2 = W2.copy()
    best_b2 = b2.copy()
    # Set up momentum
    vW1 = np.zeros_like(W1)
    vb1 = np.zeros_like(b1)
    vW2 = np.zeros_like(W2)
    vb2 = np.zeros_like(b2)

    for epoch in range(max_num_epochs):
        weighted_train_losses = []

        mini_batch_indices_splits = mini_batch_random_indices_splits(X_train, mini_batch_size)

        for mini_batch_indices in mini_batch_indices_splits:
            X_train_mini_batch = X_train[mini_batch_indices]
            y_train_mini_batch = y_train[mini_batch_indices]

            batch_size = X_train_mini_batch.shape[0]

            z1 = X_train_mini_batch @ W1 + b1
            a1 = relu(z1)
            z2 = a1 @ W2 + b2
            y_hat_mini_batch = softmax(z2)

            mini_batch_loss = cross_entropy_loss(y_train_mini_batch, y_hat_mini_batch, regularization_strength, W1, W2)
            weighted_train_losses.append(mini_batch_loss * batch_size)

            # Calculate gradients
            dz2 = y_hat_mini_batch - y_train_mini_batch
            dW2 = a1.T @ dz2 / batch_size
            db2 = dz2.mean(axis=0, keepdims=True)

            da1 = dz2 @ W2
            dz1 = da1 * relu_derivative(z1)
            dW1 = X_train_mini_batch.T @ dz1 / batch_size
            db1 = dz1.mean(axis=0, keepdims=True)

            # apply regularisation
            dW1 += (regularization_strength / batch_size) * W1
            dW2 += (regularization_strength / batch_size) * W2
            # Calculate velocity
            vW1 = momentum * vW1 + (1 - momentum) * dW1
            vb1 = momentum * vb1 + (1 - momentum) * db1
            vW2 = momentum * vW2 + (1 - momentum) * dW2
            vb2 = momentum * vb2 + (1 - momentum) * db2
            # Update weights
            W1 = W1 - learning_rate * vW1
            b1 = b1 - learning_rate * vb1
            W2 = W2 - learning_rate * vW2
            b2 = b2 - learning_rate * vb2

        epoch_train_loss = sum(weighted_train_losses) / n
        train_losses.append(epoch_train_loss)

        z1_val = X_validation @ W1 + b1
        a1_val = relu(z1_val)
        z2_val = a1_val @ W2 + b2
        y_hat_val = softmax(z2_val)
        val_loss = cross_entropy_loss(y_validation, y_hat_val, regularization_strength, W1, W2)
        val_losses.append(val_loss)


        # We will stop early if we aren't making much progress
        if val_loss + early_stop_delta < best_val_loss:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_W1, best_b1 = W1.copy(), b1.copy()
            best_W2, best_b2 = W2.copy(), b2.copy()

        if epochs_since_improvement >= early_stop_patience:
            W1, b1 = best_W1, best_b1
            W2, b2 = best_W2, best_b2
            print(
                f"Early stopping at epoch {epoch} with val_loss {val_loss} and best_val_loss {best_val_loss}.")
            break

    return W1, b1, W2, b2, train_losses, val_losses



def plot_separator(ax, w, b, x_range, color='k', label='boundary'):
    if abs(w[1]) > 1e-6:
        xs = np.linspace(*x_range, 100)
        ys = (-b - w[0]*xs) / w[1]
        ax.plot(xs, ys, '--', color=color, label=label)
    else:
        xline = -b / w[0]
        ax.axvline(xline, linestyle='--', color=color, label=label)


def leaky_relu(z, alpha=0.05):
    return np.where(z > 0, z, alpha * z)


def plot_decision_boundary(plt, model, X, y, save_fig_path=None):
    model.eval()
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 300),
        np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_t = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        preds = model(grid_t).argmax(1).numpy()
    preds = preds.reshape(xx.shape)
    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, preds, cmap='coolwarm', alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', marker='o', edgecolor='k')
    plt.title("Input space decision boundary")
    plt.xlabel("x₁")
    plt.ylabel("x₂")

    if save_fig_path is not None:
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.show()


def visualize_decision_regions(X, y, W1, b1, W2, b2, alpha=0.05):
    """
    Visualize how a simple 2-layer network transforms input space.

    Plots:
    1. Nonlinear decision boundary in input space
    2. Hidden pre-activation space (Z)
    3. Hidden ReLU activations
    4. Hidden Leaky-ReLU activations

    Args:
        plt: Matplotlib.pyplot module
        X: Input features (n_samples, 2)
        y: True labels (n_samples,)
        W1, b1, W2, b2: Layer weights and biases
    """


    # Forward pass
    # pre-activation (hidden linear combination)
    Z = X @ W1 + b1
    # after ReLU
    A_relu = relu(Z)
    # after leaky ReLU as an alternative to ReLU
    A_leaky = leaky_relu(Z, alpha)

    # Compute predictions on a dense grid
    margin = 0.5
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - margin, X[:, 0].max() + margin, 300),
        np.linspace(X[:, 1].min() - margin, X[:, 1].max() + margin, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    logits_grid = relu(grid @ W1 + b1) @ W2 + b2
    probs_grid = softmax(logits_grid)
    Z_pred = np.argmax(probs_grid, axis=1).reshape(xx.shape)

    # Decision boundary parameters
    w_diff = W2[:, 0] - W2[:, 1]
    b_diff = b2[0, 0] - b2[0, 1]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Input space and decision boundary
    ax = axes[0]
    ax.contourf(xx, yy, Z_pred, cmap='coolwarm', alpha=0.3)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', s=30)
    ax.set_title("Input space (nonlinear boundary)")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")

    # Hidden pre-activations (Z)
    ax = axes[1]
    ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap='coolwarm', edgecolor='k', alpha=0.8)
    ax.axvline(0, color='gray', linestyle=':', linewidth=1)
    ax.axhline(0, color='gray', linestyle=':', linewidth=1)
    plot_separator(ax, w_diff, b_diff, (Z[:, 0].min(), Z[:, 0].max()))
    ax.set_title("Hidden pre-activations (Z = X·W₁ + b₁)")
    ax.set_xlabel("z₁"); ax.set_ylabel("z₂")

    # Post-ReLU activations
    ax = axes[2]
    ax.scatter(A_relu[:, 0], A_relu[:, 1], c=y, cmap='coolwarm', edgecolor='k', alpha=0.8)
    ax.axvline(0, color='gray', linestyle=':', linewidth=1)
    ax.axhline(0, color='gray', linestyle=':', linewidth=1)
    plot_separator(ax, w_diff, b_diff, (A_relu[:, 0].min(), A_relu[:, 0].max()))
    ax.set_title("After ReLU (nonlinear squashing)")
    ax.set_xlabel("a₁"); ax.set_ylabel("a₂")

    # Post-Leaky-ReLU activations
    ax = axes[3]
    ax.scatter(A_leaky[:, 0], A_leaky[:, 1], c=y, cmap='coolwarm', edgecolor='k', alpha=0.8)
    ax.axvline(0, color='gray', linestyle=':', linewidth=1)
    ax.axhline(0, color='gray', linestyle=':', linewidth=1)
    plot_separator(ax, w_diff, b_diff, (A_leaky[:, 0].min(), A_leaky[:, 0].max()))
    ax.set_title(f"Leaky-ReLU activations (α={alpha})")
    ax.set_xlabel("a₁"); ax.set_ylabel("a₂")

    plt.tight_layout()
    plt.show()


def visualise_bottleneck_space(W_out, b_out, z, y, save_fig_path=None):
    w_diff = W_out[0] - W_out[1]
    b_diff = b_out[0] - b_out[1]

    plt.figure(figsize=(6, 5))
    plt.scatter(z[:, 0], z[:, 1], c=y, cmap='coolwarm', edgecolor='k', alpha=0.8)
    x_vals = np.linspace(z[:, 0].min(), z[:, 0].max(), 100)
    y_vals = (-b_diff - w_diff[0] * x_vals) / w_diff[1]
    plt.plot(x_vals, y_vals, '--', color='k', label='Linear separator')
    plt.title("Bottleneck space (2D) with linear separator")
    plt.xlabel("z₁");
    plt.ylabel("z₂")
    plt.legend()

    if save_fig_path is not None:
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
