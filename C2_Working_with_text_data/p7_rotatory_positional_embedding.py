import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_printoptions(precision=4, sci_mode=False)

# Step 1: Tokenization
sentence = "My dog bit his dog"
tokens = sentence.split()

vocab = {"My": 0, "dog": 1, "bit": 2, "his": 3}

token_ids = torch.tensor([vocab[word] for word in tokens])

# Step 2: Generate token embeddings
embedding_dim = 4

embedding_layer = nn.Embedding(len(vocab), embedding_dim)

embeddings = embedding_layer(token_ids)

print("Original Token Embeddings")
print(embeddings)


# Step 3: Define RoPE function
def apply_rope(x):
    seq_len, dim = x.shape

    # Generate token positions
    positions = torch.arange(seq_len)

    # Calculate inverse frequencies
    inv_freq = 1 / (
        10000 ** (torch.arange(0, dim, 2).float() / dim)
    )

    # Calculate rotation angles
    angles = torch.outer(positions, inv_freq)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    # Split dimensions into pairs
    x_even = x[:, 0::2]
    x_odd = x[:, 1::2]

    # Apply 2D rotation
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos

    # Combine rotated dimensions
    return torch.stack(
        [rotated_even, rotated_odd], dim=-1
    ).flatten(1)


# Step 4: Apply RoPE
rotated_embeddings = apply_rope(embeddings)

print("\nAfter RoPE")
print(rotated_embeddings)


# Step 5: Compare both occurrences of dog
print("\nBefore RoPE")
print("First dog: ", embeddings[1])
print("Second dog:", embeddings[4])

print("\nAfter RoPE")
print("First dog: ", rotated_embeddings[1])
print("Second dog:", rotated_embeddings[4])

print("\nIdentical before RoPE:",
      torch.allclose(embeddings[1], embeddings[4]))

print("Identical after RoPE:",
      torch.allclose(rotated_embeddings[1], rotated_embeddings[4]))