# Neural Network from Scratch

A hands-on learning project that implements neural networks from first principles using NumPy. It progresses from a 
single-layer classifier on Iris to a small multi-layer network on Make Moons, and compares against PyTorch and TensorFlow. 
Along the way, it explores optimization, regularization, and visualization of learned representations.

## Project Structure

- `single_layer`: Notebooks and utilities for a softmax classifier on the Iris dataset
- `multi_layer`: Notebooks and utilities for building and visualizing a small classifier on Make Moons
- `img`: Figures used in the notebooks and README
- `nn-from-scratch-main-conda-env.yaml`: Primary environment (NumPy, PyTorch)
- `nn-from-scratch-tensorflow-comparison-conda-env.yaml`: Environment for TensorFlow comparison

## Goals and Learning Outcomes

- Implement forward and backward passes for linear/softmax layers using NumPy
- Train with cross-entropy and gradient descent (full-batch and mini-batch)
- Understand momentum, learning rate schedules, and weight initialization
- Perform basic evaluation (train/test split, cross-validation)
- Build a tiny multi-layer classifier to fit non-linear decision boundaries
- Visualize hidden representations and decision boundaries
- Cross-check some results against PyTorch and TensorFlow

## Single-Layer Network: Iris Classification

A multinomial logistic regression model (linear transform + softmax) implemented in the style of a neural network and trained on Iris:

- Inputs: 4 features → Outputs: 3 classes
- Activation: softmax; Loss: cross-entropy
- Optimization: full-batch gradient descent (then mini-batch + momentum)
- Evaluation: train/test loss curves, gradient norms, and cross-validation

Iris feature relationships:
![iris pair plot](img/single_layer/iris_pair_plot.png)

Training diagnostic examples:
Train vs Test Loss | dW Norm
--- | ---
![train-vs-test-loss.png](img/single_layer/train-vs-test-loss.png) | ![dW_norm.png](img/single_layer/dW_norm.png)

The final notebook in this section adds mini-batch gradient descent with Momentum and Stratified K-Fold CV.

## Multi-Layer Network: Make Moons + Hidden Layer Visualization

Starting from a single linear layer (which yields a linear boundary), we extend to a small Multi Layer Perceptron to 
fit the non-linear Make Moons dataset. After establishing the NumPy implementation, we switch to PyTorch for faster 
iteration on architectures.

Linear vs non-linear boundaries:
Linear (single layer) | Non-linear (MLP)
--- | ---
![make-moons-linear-boundary.png](img/multi_layer/make-moons-linear-boundary.png) | ![make-moons-non-linear-boundary.png](img/multi_layer/make-moons-non-linear-boundary.png)

To visualize learning, we introduce a 2D bottleneck layer (using Tanh) to project data into a low-dimensional 
“hidden space,” then plot points and a linear separator in that space:

![make-moons-2d-bottleneck-space.png](img/multi_layer/make-moons-2d-bottleneck-space.png)

## Setup and Running

These notebooks have been tested on an Intel Mac. If you’re on Apple Silicon or Linux/Windows, versions may differ 
slightly.

1) Create the primary environment (NumPy, PyTorch, Jupyter, etc.):
- conda env create -f nn-from-scratch-main-conda-env.yaml
- conda activate nn-from-scratch-main-conda-env

Note: The environment pins numpy<2 for compatibility with certain framework versions. You may relax this if your local stack supports newer NumPy.

2) For TensorFlow comparison notebooks:
- conda env create -f nn-from-scratch-tensorflow-comparison-conda-env.yaml
- conda activate nn-from-scratch-tensorflow-comparison-conda-env

3) Launch Jupyter:
- jupyter notebook
- Or open the notebooks via your IDE

## What to Look For in the Notebooks

- Correctness: forward/backward checks, loss decreasing, stable gradients
- Optimization: effect of batch size, momentum, and learning rate
- Generalization: train vs test curves, cross-validation scores
- Representations: hidden bottleneck plots and decision boundaries
- Framework parity: reproducing some of the NumPy "from scratch" results with scikit-learn/PyTorch/TensorFlow
