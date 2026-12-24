import torch
import torch.nn as nn
from C4_Implementing_GPT_model_from_scratch.p3_gelu_function import GELU


class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU()),
        ])

    def forward(self, x):
        for layer in self.layers:
            layer_output = layer(x)
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x


# First lets initialize the neural network without "use_shortcut"
layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([1., 0., -1.])
torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
layer_sizes, use_shortcut=False
)

# Next, we implement a function that computes the gradients in the model’s backward pass:
def print_gradients(model, x):
    output = model(x)
    target = torch.tensor([0.])

    loss = nn.MSELoss()
    loss = loss(output, target)
    loss.backward()

    for name, param in model.named_parameters():
        if "weight" in name:
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")


# Lets apply the function
print("Gradient of the model without shortcut:")
print_gradients(model_without_shortcut, sample_input)


#-----------------------------------------------------------------------------------------------------------
# From the above we have seen the gradient has become smaller and smaller, called vanishing gradient problem
#-----------------------------------------------------------------------------------------------------------

# Let’s now instantiate a model with skip connections and see how it compares

torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
layer_sizes, use_shortcut=True
)
print("\nGradient of the model with shortcut:")
print_gradients(model_with_shortcut, sample_input)

# From the above output, the gradient value stabilizes as we progress toward the first layer (layers.0) and
# doesn’t shrink to a vanishingly small value.