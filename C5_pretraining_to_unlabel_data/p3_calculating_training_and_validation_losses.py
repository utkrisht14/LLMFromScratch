import tiktoken
import torch
import torch.nn as nn

from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel

GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
GPT_CONFIG_124M["context_length"] = 256

tokenizer = tiktoken.get_encoding("gpt2")
file_path = r"C:\Users\utkri\PycharmProjects\LLMFromScratch\the-verdict.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text_data = file.read()


# After loading the dataset, we can check the number of characters and tokens in the dataset:

total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))
print(f"Total characters: {total_characters}")
print(f"Total tokens: {total_tokens}")

# To implement the data splitting and loading, we first define a train_ratio to use 90%
# of the data for training and the remaining 10% as validation data for model evaluation during training

train_ratio = 0.9
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

# Using the train_data and val_data subsets, we can now create the respective data loader

from C2_Working_with_text_data.p5_data_sampling_with_pytorch import create_dataloader_v1
torch.manual_seed(123)

train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)


# As an optional check, we can iterate through the data loaders to ensure that they were created correctly
print("Train loader:")
for x,y in train_loader:
    print(x.shape, y.shape)

print("Validation loader:")
for x,y in val_loader:
    print(x.shape, y.shape)

# Next, we implement a utility function to calculate the cross-entropy loss of a given
# batch returned via the training and validation loader

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss.item()



####################################################################
# Calculating training and validation losses
####################################################################
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss
        else:
            break
    return total_loss / num_batches

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GPTModel(GPT_CONFIG_124M)
model.to(device)

with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)
print(f"Train loss: {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")
