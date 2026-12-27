import torch

from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import GPT_CONFIG_124M
from C5_pretraining_to_unlabel_data.p4_main_function_for_pretraining_llms import train_model_simple
from C5_pretraining_to_unlabel_data.p3_calculating_training_and_validation_losses import (
    train_loader, val_loader, tokenizer
)
from C5_pretraining_to_unlabel_data.p6_plotting_loss_function import plot_losses

GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
GPT_CONFIG_124M["context_length"] = 256

# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

torch.manual_seed(123)

# Move the entire model to GPU
model = GPTModel(GPT_CONFIG_124M).to(device)

# Verify model location
print("Model device:", next(model.parameters()).device)

# Initialize optimizer after moving model to GPU
optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-4, weight_decay=0.1
)

num_epochs = 10

train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context="Every effort moves you",
    tokenizer=tokenizer
)

print("\nPlotting the training and validation loss curves:\n")

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))

# Convert GPU scalar tensors to Python floats
train_losses = [float(loss) for loss in train_losses]
val_losses = [float(loss) for loss in val_losses]

plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)