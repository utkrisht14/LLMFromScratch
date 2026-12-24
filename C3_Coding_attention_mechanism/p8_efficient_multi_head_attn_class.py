import torch
import torch.nn as nn
from C3_Coding_attention_mechanism.p5_causal_attention import batch

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # Ensure equal dimensions for each attention head
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Dimension per head

        # Initialize query, key and value projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Combine information from all attention heads
        self.out_proj = nn.Linear(d_out, d_out)

        # Regularize attention weights during training
        self.dropout = nn.Dropout(dropout)

        # Register a non-trainable causal mask to block future tokens
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        )

    def forward(self, x):
        # Extract batch size, number of tokens and input dimension
        b, num_tokens, d_in = x.shape

        # Compute key, query and value representations
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split embedding dimensions into heads: (B, T, D) -> (B, T, H, Dh)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Group tokens by head for parallel computation: (B, T, H, Dh) -> (B, H, T, Dh)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Transpose keys to compute pairwise token similarities: Q @ Kᵀ
        attn_scores = queries @ keys.transpose(2, 3)

        # Slice the causal mask to match the current sequence length
        mask_bool = self.mask[:num_tokens, :num_tokens]

        # Set future token scores to negative infinity
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Scale scores and normalize across key tokens
        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)

        # Randomly drop attention weights during training
        attn_weights = self.dropout(attn_weights)

        # Compute weighted sums of values: (B, H, T, T) -> (B, H, T, Dh)
        context_vec = attn_weights @ values

        # Group attention heads by token: (B, H, T, Dh) -> (B, T, H, Dh)
        context_vec = context_vec.transpose(1, 2)

        # Merge all heads into a single embedding: (B, T, H, Dh) -> (B, T, D)
        context_vec = context_vec.reshape(b, num_tokens, self.d_out)

        # Apply the final linear projection
        context_vec = self.out_proj(context_vec)

        return context_vec


torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)