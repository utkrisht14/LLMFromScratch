import torch

from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import GPT_CONFIG_124M
from C5_pretraining_to_unlabel_data.p4_main_function_for_pretraining_llms import train_model_simple
from C5_pretraining_to_unlabel_data.p3_calculating_training_and_validation_losses import (
    train_loader, val_loader, tokenizer
)
from C5_pretraining_to_unlabel_data.p6_plotting_loss_function import plot_losses

from pathlib import Path

if __name__ == "__main__":

    GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
    GPT_CONFIG_124M["context_length"] = 256

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    torch.manual_seed(123)

    model = GPTModel(GPT_CONFIG_124M).to(device)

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

    # Save the trained model weights before plotting
    model_path = Path(__file__).with_name("gpt_model.pth")
    torch.save(model.state_dict(), model_path)

    print("Model saved successfully")

    epochs_tensor = torch.linspace(
        0, num_epochs, len(train_losses)
    )

    plot_losses(
        epochs_tensor, tokens_seen, train_losses, val_losses
    )

