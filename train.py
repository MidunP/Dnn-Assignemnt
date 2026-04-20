import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_mnist
from layers import Conv2D, MaxPool2D, Flatten, Dense, ReLU, SoftmaxCrossEntropy
from network import Sequential

def create_model():
    """
    Creates a simple CNN: 
    Conv2D(8 filters) -> ReLU -> MaxPool2D -> Flatten -> Dense(128) -> ReLU -> Dense(10)
    """
    layers = [
        Conv2D(in_channels=1, out_channels=8, kernel_size=3, padding=1),
        ReLU(),
        MaxPool2D(pool_size=2, stride=2),
        Flatten(),
        Dense(8 * 14 * 14, 64),
        ReLU(),
        Dense(64, 10)
    ]
    loss_fn = SoftmaxCrossEntropy()
    return Sequential(layers, loss_fn)

def get_batches(X, y, batch_size):
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    for i in range(0, len(X), batch_size):
        batch_idx = indices[i:i+batch_size]
        yield X[batch_idx], y[batch_idx]

def train():
    print("Loading datasets...")
    X_train, y_train, X_test, y_test = load_mnist('data')
    
    # Preprocessing (already /255.0 in loader, let's just shift)
    X_train = (X_train - 0.5) / 0.5
    X_test  = (X_test - 0.5)  / 0.5

    # Since it's pure Python loops for backprop pooling/striding, training over 60,000 images might take some minutes.
    # We will limit the training sample size for demonstration, or you can use full size if you have time.
    # Using 10,000 samples for reasonable demo time
    X_train_small = X_train[:10000]
    y_train_small = y_train[:10000]
    X_test_small  = X_test[:2000]
    y_test_small  = y_test[:2000]

    model = create_model()
    
    epochs = 3
    batch_size = 32
    learning_rate = 0.05
    
    train_losses = []
    test_accuracies = []

    print(f"Starting training for {epochs} epochs on {len(X_train_small)} samples")
    for epoch in range(epochs):
        epoch_loss = 0
        batches = 0
        
        for X_batch, y_batch in get_batches(X_train_small, y_train_small, batch_size):
            loss = model.train_step(X_batch, y_batch, learning_rate=learning_rate)
            epoch_loss += loss
            batches += 1
            
            if batches % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {batches} | Batch Loss: {loss:.4f}")
                
        avg_loss = epoch_loss / batches
        train_losses.append(avg_loss)
        
        # Evaluate
        preds = model.predict(X_test_small)
        acc = np.mean(preds == y_test_small)
        test_accuracies.append(acc)
        
        print(f"==> Epoch {epoch+1} complete | Avg Loss: {avg_loss:.4f} | Test Acc: {acc*100:.2f}%")

    # Plot metrics
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(test_accuracies, label='Validation Accuracy', marker='o', color='orange')
    plt.title('Validation Accuracy over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('evaluation_metrics.png')
    print("Saved evaluation_metrics.png")

if __name__ == '__main__':
    train()
