import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, inputs):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        # He initialization
        self.params['W'] = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.params['b'] = np.zeros(output_size)

    def forward(self, inputs):
        self.inputs = inputs
        return np.dot(inputs, self.params['W']) + self.params['b']

    def backward(self, grad_output):
        self.grads['W'] = np.dot(self.inputs.T, grad_output)
        self.grads['b'] = np.sum(grad_output, axis=0)
        return np.dot(grad_output, self.params['W'].T)

class ReLU(Layer):
    def forward(self, inputs):
        self.inputs = inputs
        return np.maximum(0, inputs)

    def backward(self, grad_output):
        grad_input = grad_output.copy()
        grad_input[self.inputs <= 0] = 0
        return grad_input

class Flatten(Layer):
    def forward(self, inputs):
        self.input_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1)

    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape)

class Conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # He initialization
        n = in_channels * kernel_size * kernel_size
        self.params['W'] = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / n)
        self.params['b'] = np.zeros(out_channels)

    def forward(self, inputs):
        self.inputs = inputs
        
        N, C, H, W = inputs.shape
        F, C, HH, WW = self.params['W'].shape
        S = self.stride
        P = self.padding
        
        if P > 0:
            inputs_pad = np.pad(inputs, ((0,0), (0,0), (P,P), (P,P)), mode='constant')
        else:
            inputs_pad = inputs
            
        self.inputs_pad = inputs_pad # store for backward
        
        out_H = (H + 2 * P - HH) // S + 1
        out_W = (W + 2 * P - WW) // S + 1
        
        # We will use simple im2col-like approach manually mapped for pure numpy
        # Extract sliding windows: shape (N, C, out_H, out_W, HH, WW)
        windows = sliding_window_view(inputs_pad, window_shape=(HH, WW), axis=(2, 3))
        
        # Apply stride
        windows = windows[:, :, ::S, ::S, :, :]
        self.windows = windows # store for backward
        
        # reshape for einsum:
        # windows: N, C, out_H, out_W, HH, WW
        # W: F, C, HH, WW
        # out: N, F, out_H, out_W
        out = np.einsum('nchwkl,fckl->nfhw', windows, self.params['W']) + self.params['b'][np.newaxis, :, np.newaxis, np.newaxis]
        return out

    def backward(self, grad_output):
        N, C, H, W = self.inputs.shape
        F, C, HH, WW = self.params['W'].shape
        S = self.stride
        P = self.padding
        
        out_H, out_W = grad_output.shape[2], grad_output.shape[3]
        
        # Calculate gradients using einsum
        # grad_output: N, F, out_H, out_W
        # windows: N, C, out_H, out_W, HH, WW
        # dW -> F, C, HH, WW
        dW = np.einsum('nfhw,nchwkl->fckl', grad_output, self.windows)
        db = np.sum(grad_output, axis=(0, 2, 3))
        
        # Calculate grad_input
        # grad_output: N, F, out_H, out_W
        # W: F, C, HH, WW
        # This requires back-correlating the weights or adding patches.
        # It's easier to add patches back to a padded zero array.
        grad_input_pad = np.zeros_like(self.inputs_pad)
        
        # We can loop over the spatial output map to accumulate gradients safely
        for i in range(out_H):
            for j in range(out_W):
                h_start = i * S
                h_end = h_start + HH
                w_start = j * S
                w_end = w_start + WW
                
                # grad_output[:, :, i, j]: N, F
                # self.params['W']: F, C, HH, WW
                # dot gives: N, C, HH, WW
                grad_patch = np.einsum('nf,fckl->nckl', grad_output[:, :, i, j], self.params['W'])
                grad_input_pad[:, :, h_start:h_end, w_start:w_end] += grad_patch
                
        self.grads['W'] = dW
        self.grads['b'] = db
        
        if P > 0:
            grad_input = grad_input_pad[:, :, P:-P, P:-P]
        else:
            grad_input = grad_input_pad
            
        return grad_input

class MaxPool2D(Layer):
    def __init__(self, pool_size=2, stride=2):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, inputs):
        self.inputs = inputs
        N, C, H, W = inputs.shape
        HH, WW = self.pool_size, self.pool_size
        S = self.stride
        
        out_H = (H - HH) // S + 1
        out_W = (W - WW) // S + 1
        
        windows = sliding_window_view(inputs, window_shape=(HH, WW), axis=(2, 3))
        windows = windows[:, :, ::S, ::S, :, :]
        
        # Max over the window (HH, WW are axis 4 and 5)
        out = np.max(windows, axis=(4, 5))
        
        # Store for backward
        self.windows = windows
        self.out = out
        
        return out

    def backward(self, grad_output):
        N, C, H, W = self.inputs.shape
        HH = WW = self.pool_size
        S = self.stride
        out_H, out_W = grad_output.shape[2], grad_output.shape[3]
        
        grad_input = np.zeros_like(self.inputs)
        
        for i in range(out_H):
            for j in range(out_W):
                h_start = i * S
                h_end = h_start + HH
                w_start = j * S
                w_end = w_start + WW
                
                window = self.inputs[:, :, h_start:h_end, w_start:w_end] # N, C, HH, WW
                max_val = np.max(window, axis=(2, 3), keepdims=True)
                mask = (window == max_val)
                # Expand grad_output to match mask dims: N, C, 1, 1
                g = grad_output[:, :, i:i+1, j:j+1]
                grad_input[:, :, h_start:h_end, w_start:w_end] += mask * g
                
        return grad_input

class SoftmaxCrossEntropy:
    def forward(self, logits, targets):
        """
        targets can be indices (N,) or one-hot (N, C)
        """
        self.logits = logits
        # Numerical stability: subtract max per row
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted_logits)
        self.probs = exps / np.sum(exps, axis=1, keepdims=True)
        
        if targets.ndim == 1:
            self.targets = targets
            N = logits.shape[0]
            corect_logprobs = -np.log(self.probs[np.arange(N), targets] + 1e-10)
            loss = np.sum(corect_logprobs) / N
        else:
            self.targets = targets
            loss = -np.sum(targets * np.log(self.probs + 1e-10)) / targets.shape[0]
            
        return loss

    def backward(self):
        grad = self.probs.copy()
        N = grad.shape[0]
        if self.targets.ndim == 1:
            grad[np.arange(N), self.targets] -= 1
        else:
            grad -= self.targets
        return grad / N
