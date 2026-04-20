import numpy as np

class Sequential:
    def __init__(self, layers, loss_fn):
        self.layers = layers
        self.loss_fn = loss_fn

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, x):
        out = self.forward(x)
        return np.argmax(out, axis=1)

    def train_step(self, x, y, learning_rate=0.01):
        # Forward
        logits = self.forward(x)
        
        # Loss
        loss = self.loss_fn.forward(logits, y)
        
        # Backward
        loss_grad = self.loss_fn.backward()
        self.backward(loss_grad)
        
        # Update Weights (SGD)
        for layer in self.layers:
            if hasattr(layer, 'params'):
                for key in layer.params:
                    # SGD Update
                    layer.params[key] -= learning_rate * layer.grads[key]
                    
        return loss
