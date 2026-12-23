import torch

from C2_Working_with_text_data.p5_data_sampling_with_pytorch import create_dataloader_v1
from C2_Working_with_text_data.p4_data_sampling_with_sliding_windows import raw_text

vocab_size = 6
output_dim = 3

# Using the vocab_size and output_dim, we can instantiate an embedding layer in
# PyTorch, setting the random seed to 123 for reproducibility purposes

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

# The print statement prints the embedding layer’s underlying weight matrix
print(embedding_layer.weight)

# Lets initiate a data loader
max_length = 4
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False
)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("Token IDs:\n", inputs)
print("\nInputs shape:\n", inputs.shape)


token_embeddings = token_embedding_layer(inputs)
print(token_embeddings.shape)


# For a GPT model’s absolute embedding approach, we just need to create another
# embedding layer that has the same embedding dimension as the token_embedding_layer

context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))
print("Positional embeddings shape: ")
print(pos_embeddings.shape)

# Create input embeddings
input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings.shape)