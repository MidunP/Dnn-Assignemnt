import os
import gzip
import numpy as np
import urllib.request

def download_mnist(data_dir='data'):
    """
    Downloads the MNIST dataset from Yann LeCun's website if not present.
    """
    base_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    ]
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    for file in files:
        file_path = os.path.join(data_dir, file)
        if not os.path.exists(file_path):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(base_url + file, file_path)
            print(f"Downloaded {file}.")

def load_mnist(data_dir='data'):
    """
    Loads the MNIST dataset from downloaded gzip files into numpy arrays.
    Returns:
        X_train: (60000, 1, 28, 28)
        y_train: (60000,)
        X_test:  (10000, 1, 28, 28)
        y_test:  (10000,)
    """
    download_mnist(data_dir)
    
    def read_images(filename):
        with gzip.open(filename, 'rb') as f:
            # First 16 bytes are magic_number, num_imgs, num_rows, num_cols
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        # Reshape for CNN: (N, Channels, Height, Width)
        return data.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

    def read_labels(filename):
        with gzip.open(filename, 'rb') as f:
            # First 8 bytes are magic_number, num_items
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return data

    X_train = read_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = read_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = read_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = read_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    
    return X_train, y_train, X_test, y_test

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print("Train images shape:", X_train.shape)
    print("Train labels shape:", y_train.shape)
    print("Test images shape:", X_test.shape)
    print("Test labels shape:", y_test.shape)
