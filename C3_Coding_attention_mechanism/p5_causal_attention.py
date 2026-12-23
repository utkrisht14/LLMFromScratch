import torch
import torch.nn as nn
from C3_Coding_attention_mechanism.p4_self_attention_using_pytorch_linear_layers import sa_v2, inputs

queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
print("\n Attention weights: \n", attn_weights)

print(f"Shape of attention score is: {attn_scores.shape}")

# We can implement the second step using PyTorch’s tril function to create a mask
# where the values above the diagonal are zero

context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length, context_length))
print(f"Mask shape: {mask_simple.shape}")
print(f"Mask: \n {mask_simple}")


# Now, we can multiply this mask with the attention weights to zero-out the values above the diagonal
masked_simple = attn_weights * mask_simple
print("\n", masked_simple)

# The third step is to renormalize the attention weights to sum up to 1 again in each
# row. We can achieve this by dividing each element in each row by the sum in each row

row_sums = masked_simple.sum(dim=-1, keepdim=True)
print("\n Row sums: \n", row_sums)
masked_simple_norm = masked_simple / row_sums
print("\n Normalized attention weights: \n", masked_simple_norm)


#------------------------------------------------------------------------------------------------------
# The softmax function converts its inputs into a probability distribution. When negative infinity values (-∞)
# are present in a row, the softmax function treats them as zero probability.
# (Mathematically, this is because e –∞ approaches 0.)
# We can implement this more efficient masking “trick” by creating a mask with 1s
# above the diagonal and then replacing these 1s with negative infinity (-inf) values:
#------------------------------------------------------------------------------------------------------

mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
print(masked)

# Now all we need to do is apply the softmax function to these masked results, and we are done
attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=1)
print(attn_weights)


# Two inputs with six tokens each; each token has embedding dimension 3.
batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)