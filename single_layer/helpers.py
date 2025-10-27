from dataclasses import dataclass
from typing import List

import numpy as np


def init_weights(fan_in, fan_out):
    """
    Xavier initialisation of weights
    """
    limit = np.sqrt(6 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=(fan_in, fan_out))


def training_set_distribution(X):
    feature_means = X.mean(axis=0)
    # add small epsilon to denominator to avoid division by zero if std happened to be zero for some feature
    feature_std_devs = (X.std(axis=0) + 1e-12)
    return feature_means, feature_std_devs


def scale_features(X, means, stds):
    return (X - means) / stds


def softmax(logits):
    logits_max = np.max(logits, axis=1, keepdims=True)
    # Subtracting the max to avoid overflow
    numerator = np.exp(logits - logits_max)
    denominator = np.sum(numerator, axis=1, keepdims=True)
    return numerator / denominator


def forward(X, W, b):
    pre_activation = (X @ W) + b
    return pre_activation, softmax(pre_activation)


def cross_entropy_loss(y, y_hat, regularisation_strength, W):
    n = y_hat.shape[0]
    y_hat_clipped_to_avoid_log_of_zero = np.clip(y_hat, 1e-12, 1.0)
    loss = -np.sum(y * np.log(y_hat_clipped_to_avoid_log_of_zero)) / n
    if W is not None:
        loss += (regularisation_strength / 2) * np.sum(W ** 2)
    return loss


def accuracy(y, y_hat):
    """
    :param y: Array of actual one-hot encoded classes.
    :param y_hat: Probabilities of each class. One row per input example, one column per class.
    :return: The accuracy score
    """
    # y_hat are probabilities so convert to the 1 hot encoded category index with the highest probability
    predicted = np.argmax(y_hat, axis=1)
    # y is already one-hot encoded so take the index with the
    actual = np.argmax(y, axis=1)
    # The fraction of True values
    return (predicted == actual).mean()


def backward(X, y, y_hat):
    n = y_hat.shape[0]
    # The gradient with respect to logits
    dL_dZ = (y_hat - y) / n
    # Gradient w.r.t weights
    dL_dW = X.T @ dL_dZ
    # Gradient w.r.t bias
    dL_db = np.sum(dL_dZ, axis=0, keepdims=True)
    return dL_dW, dL_db


@dataclass
class BestWeightsResult:
    best_weights: np.ndarray
    best_biases: np.ndarray
    epoch: int
    best_val_loss: float
    val_accuracy: float


@dataclass
class TrainingResult:
    best_weights_results: BestWeightsResult
    last_weights: np.ndarray
    last_biases: np.ndarray
    last_epoch: int
    train_losses: List[float]
    train_accuracies: List[float]
    val_losses: List[float]
    val_accuracies: List[float]
    dW_norms: List[float]
    db_norms: List[float]


def train_full_batch_gradient_descent(X_train, y_train, X_validation, y_validation, W, b, learning_rate, max_num_epochs,
                                      regularization_strength, early_stop_delta=1e-6, early_stop_patience=100):
    print(f"Training with learning rate: {learning_rate} and number of epochs: {max_num_epochs}")
    # Set up tracking
    val_losses = []
    val_accuracies = []
    train_losses = []
    train_accuracies = []
    dW_norms = []
    db_norms = []

    # Set up early stopping based on loss
    best_val_loss = float("inf")
    best_loss_corresponding_accuracy = float("-inf")
    best_W, best_b = W.copy(), b.copy()
    epochs_since_improvement = 0
    best_epoch = 0

    epoch = 0
    for epoch in range(max_num_epochs):
        _, y_hat = forward(X_train, W, b)
        train_losses.append(cross_entropy_loss(y_train, y_hat, regularization_strength, W))
        train_accuracies.append(accuracy(y_train, y_hat))

        _, y_hat_test = forward(X_validation, W, b)
        val_loss = cross_entropy_loss(y_validation, y_hat_test, regularization_strength, W)
        val_losses.append(val_loss)
        val_accuracy = accuracy(y_validation, y_hat_test)
        val_accuracies.append(val_accuracy)

        # We will stop early if we aren't making much progress
        if val_loss + early_stop_delta < best_val_loss:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_loss_corresponding_accuracy = val_accuracy
            best_W, best_b = W.copy(), b.copy()
            best_epoch = epoch

        if epochs_since_improvement >= early_stop_patience:
            print(
                f"Early stopping at epoch {epoch} with val_loss {val_loss} and best_val_loss {best_val_loss}.")
            break

        # Calculate gradients
        dL_dW, dL_db = backward(X_train, y_train, y_hat)
        # dL_dW += (regularization_strength * W / y_hat.shape[0])
        dL_dW += regularization_strength * W
        dW_norm = np.linalg.norm(dL_dW)
        dW_norms.append(dW_norm)
        db_norm = np.linalg.norm(dL_db)
        db_norms.append(db_norm)
        if dW_norm < 1e-6 or dW_norm > 100 or db_norm < 1e-6 or db_norm > 100:
            print(f"Norms are very small or large -> dW_norm: {dW_norm}, db_norm: {db_norm}")
        # Update weights and biases
        W = W - (learning_rate * dL_dW)
        b = b - (learning_rate * dL_db)
    best = BestWeightsResult(best_W, best_b, best_epoch, best_val_loss, best_loss_corresponding_accuracy)
    return TrainingResult(best, W, b, epoch, train_losses, train_accuracies, val_losses, val_accuracies, dW_norms,
                          db_norms)


def train_full_batch_gradient_descent_simple(X_train, y_train, X_validation, y_validation, W, b, learning_rate,
                                             max_num_epochs, regularization_strength, early_stop_delta=1e-6,
                                             early_stop_patience=50):
    print(f"Training with learning rate: {learning_rate} and number of epochs: {max_num_epochs}")
    # Set up tracking
    val_losses = []
    train_losses = []

    # Set up early stopping based on loss
    best_val_loss = float("inf")
    epochs_since_improvement = 0

    for epoch in range(max_num_epochs):
        _, y_hat = forward(X_train, W, b)
        train_losses.append(cross_entropy_loss(y_train, y_hat, regularization_strength, W))

        _, y_hat_test = forward(X_validation, W, b)
        val_loss = cross_entropy_loss(y_validation, y_hat_test, regularization_strength, W)
        val_losses.append(val_loss)

        # We will stop early if we aren't making much progress
        if val_loss + early_stop_delta < best_val_loss:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        if epochs_since_improvement >= early_stop_patience:
            print(
                f"Early stopping at epoch {epoch} with val_loss {val_loss} and best_val_loss {best_val_loss}.")
            break

        # Calculate gradients
        dL_dW, dL_db = backward(X_train, y_train, y_hat)
        dL_dW += regularization_strength * W

        # Update weights and biases
        W = W - (learning_rate * dL_dW)
        b = b - (learning_rate * dL_db)
    return W, b, train_losses, val_losses


def mini_batch_random_indices_splits(X, target_batch_size):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    return [indices[i:i + target_batch_size] for i in range(0, X.shape[0], target_batch_size)]


def train_mini_batch_gradient_descent(X_train, y_train, X_validation, y_validation, W, b, learning_rate, max_num_epochs,
                                      regularization_strength, mini_batch_size, early_stop_delta=1e-6,
                                      early_stop_patience=50):
    n = X_train.shape[0]
    # Set up tracking
    val_losses = []
    train_losses = []
    # Set up early stopping based on loss
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    best_W = W
    best_b = b

    for epoch in range(max_num_epochs):
        weighted_train_losses = []

        mini_batch_indices_splits = mini_batch_random_indices_splits(X_train, mini_batch_size)

        for mini_batch_indices in mini_batch_indices_splits:
            X_train_mini_batch = X_train[mini_batch_indices]
            y_train_mini_batch = y_train[mini_batch_indices]

            _, y_hat_mini_batch = forward(X_train_mini_batch, W, b)

            mini_batch_loss = cross_entropy_loss(y_train_mini_batch, y_hat_mini_batch, regularization_strength, W)
            weighted_train_losses.append(mini_batch_loss * len(mini_batch_indices))

            # Calculate gradients
            dL_dW, dL_db = backward(X_train_mini_batch, y_train_mini_batch, y_hat_mini_batch)
            # apply regularisation
            dL_dW += regularization_strength * W
            # Update weights and biases
            W = W - (learning_rate * dL_dW)
            b = b - (learning_rate * dL_db)

        epoch_train_loss = sum(weighted_train_losses) / n
        train_losses.append(epoch_train_loss)

        _, y_hat_test = forward(X_validation, W, b)
        val_loss = cross_entropy_loss(y_validation, y_hat_test, regularization_strength, W)
        val_losses.append(val_loss)

        # We will stop early if we aren't making much progress
        if val_loss + early_stop_delta < best_val_loss:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_W, best_b = W.copy(), b.copy()

        if epochs_since_improvement >= early_stop_patience:
            W, b = best_W, best_b
            print(
                f"Early stopping at epoch {epoch} with val_loss {val_loss} and best_val_loss {best_val_loss}.")
            break

    return W, b, train_losses, val_losses


def train_mini_batch_gradient_descent_with_momentum(X_train, y_train, X_validation, y_validation, W, b, learning_rate,
                                                    max_num_epochs, regularization_strength, mini_batch_size, momentum,
                                                    early_stop_delta=1e-6, early_stop_patience=50):
    n = X_train.shape[0]
    # Set up tracking
    val_losses = []
    train_losses = []
    # Set up early stopping based on loss
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    best_W = W
    best_b = b
    # Set up momentum
    velocity_weights = np.zeros_like(W)
    velocity_bias = np.zeros_like(b)

    for epoch in range(max_num_epochs):
        weighted_train_losses = []

        mini_batch_indices_splits = mini_batch_random_indices_splits(X_train, mini_batch_size)

        for mini_batch_indices in mini_batch_indices_splits:
            X_train_mini_batch = X_train[mini_batch_indices]
            y_train_mini_batch = y_train[mini_batch_indices]

            _, y_hat_mini_batch = forward(X_train_mini_batch, W, b)

            mini_batch_loss = cross_entropy_loss(y_train_mini_batch, y_hat_mini_batch, regularization_strength, W)
            weighted_train_losses.append(mini_batch_loss * len(mini_batch_indices))

            # Calculate gradients
            dL_dW, dL_db = backward(X_train_mini_batch, y_train_mini_batch, y_hat_mini_batch)
            # apply regularisation
            dL_dW += regularization_strength * W
            # Calculate velocity
            velocity_weights = momentum * velocity_weights + (1 - momentum) * dL_dW
            velocity_bias = momentum * velocity_bias + (1 - momentum) * dL_db
            # Update weights and biases
            W = W - learning_rate * velocity_weights
            b = b - learning_rate * velocity_bias

        epoch_train_loss = sum(weighted_train_losses) / n
        train_losses.append(epoch_train_loss)

        _, y_hat_test = forward(X_validation, W, b)
        val_loss = cross_entropy_loss(y_validation, y_hat_test, regularization_strength, W)
        val_losses.append(val_loss)

        # We will stop early if we aren't making much progress
        if val_loss + early_stop_delta < best_val_loss:
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_W, best_b = W.copy(), b.copy()

        if epochs_since_improvement >= early_stop_patience:
            W, b = best_W, best_b
            print(
                f"Early stopping at epoch {epoch} with val_loss {val_loss} and best_val_loss {best_val_loss}.")
            break

    return W, b, train_losses, val_losses


def plot_train_and_test_losses(train_losses, val_losses, baseline_loss=None, save_fig_path=None):
    import matplotlib.pyplot as plt

    epochs = range(len(train_losses))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Test Loss")

    if baseline_loss is not None:
        plt.axhline(y=baseline_loss, color="r", linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Test Loss")
    plt.legend()
    plt.grid(True)

    if save_fig_path is not None:
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_train_and_test_accuracies(train_accs, test_accs, baseline_accuracy=None, save_fig_path=None):
    import matplotlib.pyplot as plt
    epochs = range(len(train_accs))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, label="Training Accuracy")
    plt.plot(epochs, test_accs, label="Test Accuracy")

    if baseline_accuracy is not None:
        plt.axhline(y=baseline_accuracy, color="r", linestyle="--")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Test Accuracy")
    plt.legend()
    plt.grid(True)

    if save_fig_path is not None:
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.show()


def majority_class_accuracy(y_classes):
    majority_class = np.bincount(y_classes).argmax()
    return (y_classes == majority_class).mean()


def entropy_of_class_distribution(y_classes):
    class_probs = np.bincount(y_classes) / len(y_classes)
    class_probs = np.clip(class_probs, 1e-12, 1.0)  # avoid log(0)
    return -np.sum(class_probs * np.log(class_probs))


def plot_norms(norms, norm_label, save_fig_path=None):
    import matplotlib.pyplot as plt
    epochs = range(len(norms))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, norms, label=norm_label)
    plt.xlabel("Epoch")
    plt.ylabel(norm_label)
    plt.title(f"Training {norm_label} over Iterations")
    plt.legend()
    if save_fig_path is not None:
        plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.show()