import torch
from C3_Coding_attention_mechanism.p1_simple_attn_mech_no_trainable_weights import inputs

x_2 = inputs[1] # The second input element
d_in = inputs.shape[1] # The input dimension size, d_in=3
d_out = 2 # The output embedding_size, d_out=2

# Next, we initialize the three weight matrices Wq, Wk, and Wv

torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)

# We set requires_grad=False to reduce clutter in the outputs, but if we were to use
# the weight matrices for model training, we would set requires_grad=True to update these matrices during model training.

# Next, we compute the query, key, and value vectors:
query_2 = torch.matmul(x_2, W_query) # or x_2 @ W_query
key_2 = torch.matmul(x_2, W_key) # or x_2 @ W_key
value_2 = torch.matmul(x_2, W_value) # or x_2 @ W_value

print(f"Query: \n {query_2}")

# We can obtain all keys and values via matrix multiplication:
keys = inputs @ W_key
values = inputs @ W_value
print(f"Keys shape: {keys.shape}")
print(f"Values shape: {values.shape}")


# First, let’s compute the attention score ω22:

keys_2 = keys[1]
attn_score_22 = query_2.dot(keys_2)
print(attn_score_22)

# Again, we can generalize this computation to all attention scores via matrix multiplication
attn_scores_2 = query_2 @ keys.T
print(f"\n Attention scores: \n {attn_scores_2}")

# ----------------------------------------------------------------------------------------------------------------
# Now, we want to go from the attention scores to the attention weights,
# We compute the attention weights by scaling the attention scores and
# using the softmax function. However, now we scale the attention scores by dividing
# them by the square root of the embedding dimension of the key
# ----------------------------------------------------------------------------------------------------------------

d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k ** 0.5, dim=-1)
print(f"\n Attention weights: \n {attn_weights_2}")
