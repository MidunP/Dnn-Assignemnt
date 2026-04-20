# Custom CNN from Scratch for Image Classification

A complete Convolutional Neural Network built from scratch using only NumPy, implementing a full forward pass and backpropagation mathematically without external machine learning frameworks.

## Features

1. Custom `Conv2D` layer with manual gradients using vectorized cross-correlation math.
2. Custom `MaxPool2D`, `ReLU`, and `Dense` layers with fully derived chain-rule backpropagation.
3. Stable `SoftmaxCrossEntropy` loss function.
4. Auto-downloads and parses the MNIST sequence binary formats dynamically.
5. Achieves > 94% testing accuracy natively with mini-batch Stochastic Gradient Descent (SGD).
6. Plots automated Evaluation Metrics graphs.

## Tech Stack

1. Python 3 for core execution architecture
2. NumPy for explicit vectorization, network sequencing, and matrix computations
3. Matplotlib for mapping Evaluation Metrics curves
4. Standard `urllib` & `gzip` for raw IDX data retrieval

## Setting it up locally

* Clone the repo
  ```bash
  git clone https://github.com/MidunP/Dnn-Assignemnt.git
  cd Dnn-Assignemnt
  ```
* Install the foundational mathematical libraries
  ```bash
  pip install -r requirements.txt
  ```
* Run the training orchestrator (This will automatically download the MNIST dataset, train over epochs, and output an `evaluation_metrics.png` graph)
  ```bash
  python train.py
  ```
