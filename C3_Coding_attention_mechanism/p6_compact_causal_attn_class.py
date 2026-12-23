import torch
import torch.nn as nn

from C3_Coding_attention_mechanism.p5_causal_attention import queries, batch
from C3_Coding_attention_mechanism.p2_implementing_self_attention_with_trainable_weights import d_in, d_out
# from C3_Coding_attention_mechanism.p5_causal_attention import context_length


class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Swap token and embedding dimensions of keys while preserving the batch dimension to compute Q @ K.T.
        attn_scores = queries @ keys.transpose(1, 2)

        # Select the first num_tokens rows and columns of the mask to match the actual input sequence length.
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec


torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out, context_length=context_length, dropout=0.1)
context_vecs = ca(batch)
print("\n context_vecs.shape: \n", context_vecs.shape)
print("\n context_vecs: \n", context_vecs)
