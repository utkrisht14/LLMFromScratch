import torch
import torch.nn as nn


class GELU(nn.Module):
    def __init__(self):
        # Initialize the parent PyTorch module
        super().__init__()

    def forward(self, x):
        # Match the slope of the Gaussian error function near zero
        coefficient = (2.0 / torch.pi) ** 0.5

        # Add a cubic correction to improve approximation accuracy
        cubic_term = x + 0.044715 * torch.pow(x, 3)

        # Approximate the Gaussian error function using tanh
        tanh_output = torch.tanh(coefficient * cubic_term)

        # Convert the range from [-1, 1] to [0, 1] and scale the input
        return 0.5 * x * (1 + tanh_output)