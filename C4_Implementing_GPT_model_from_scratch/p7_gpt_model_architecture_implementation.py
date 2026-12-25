import torch
import torch.nn as nn

from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C4_Implementing_GPT_model_from_scratch.p6_transformer_block_componenet_of_gpt import TransformerBlock
from C4_Implementing_GPT_model_from_scratch.p2_layer_normalization_class import LayerNorm
from C4_Implementing_GPT_model_from_scratch.p1_dummy_gpt_model import batch


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Convert token IDs into learnable embedding vectors
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])

        # Create learnable embeddings for token positions
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])

        # Apply dropout to combined embeddings
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Stack multiple Transformer blocks sequentially
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # Normalize the final contextualized embeddings
        self.final_norm = LayerNorm(cfg["emb_dim"])

        # Project embeddings into vocabulary-sized logits
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        # Extract batch size and sequence length
        batch_size, seq_len = in_idx.shape

        # Retrieve token embeddings: (B, T, D)
        tok_embeds = self.tok_emb(in_idx)

        # Retrieve positional embeddings: (T, D)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )

        # Combine token and positional embeddings through broadcasting
        x = tok_embeds + pos_embeds

        # Apply embedding dropout
        x = self.drop_emb(x)

        # Pass embeddings through all Transformer blocks
        x = self.trf_blocks(x)

        # Apply final layer normalization
        x = self.final_norm(x)

        # Generate prediction scores for every vocabulary token
        logits = self.out_head(x)

        return logits


# Set random seed for reproducibility
torch.manual_seed(123)

# Initialize GPT model
model = GPTModel(GPT_CONFIG_124M)

# Perform forward propagation
out = model(batch)

print("\nInput batch:\n", batch)
print("\nOutput shape:\n", out.shape)
print(out)

# Check the total number of parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal number of parameters: {total_params}")

print("Token embedding layer shape:", model.tok_emb.weight.shape)
print("Output layer shape:", model.out_head.weight.shape)