import torch

inputs = torch.tensor([
    [0.43, 0.15, 0.89], # Your (x^1)
    [0.55, 0.87, 0.66], # journey (x^2)
    [0.57, 0.85, 0.64], # starts (x^3)
    [0.22, 0.58, 0.33], # with (x^4)
    [0.77, 0.25, 0.10], # one (x^5)
    [0.05, 0.80, 0.55]
])

print(f"Shape of inputs: {inputs.shape}")

query = inputs[1] # The second input token serve as a query

print(f"Shape of query: {query.shape}")
print("Query: ")
print(query)

attn_scores_2 = torch.empty(inputs.shape[0], dtype=torch.float32)
print(f"Shape of attn_scores_2: {attn_scores_2.shape}")

for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(query, x_i)

print(f"Attention scores: \n {attn_scores_2}")

# Next we normalize the attention weights
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()

print(f"Attention weights: \n {attn_weights_2_tmp}")
print("Sum of attention weights: ", attn_weights_2_tmp.sum())

# In practice we would use the softmax function to normalize the attention weights

def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)
print(f"Attention weights: \n {attn_weights_2_naive}")

#---------------------------------------------------------------------------------------------
# In addition, the softmax function ensures that the attention weights are always positive.
# This makes the output interpretable as probabilities or relative importance,
# where higher weights indicate greater importance
#---------------------------------------------------------------------------------------------


#---------------------------------------------------------------------------------------------
# Note that this naive softmax implementation (softmax_naive) may encounter
# numerical instability problems, such as overflow and underflow, when dealing with
# large or small input values. Therefore, in practice, it’s advisable to use the PyTorch
# implementation of softmax, which has been extensively optimized for performance:
#---------------------------------------------------------------------------------------------

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("Attention weights:", attn_weights_2)
print("Sum:", attn_weights_2.sum())


# -----------------------------------------------------------------------------------------------
# Computing the context vector
# -----------------------------------------------------------------------------------------------

# A context vector is a new representation of a token
# that incorporates relevant information from other tokens in the sentence, based on their attention weights.

query = inputs[1]  # The second input token serve as a query
context_vec_2 = torch.zeros(query.shape)

for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i
print(f"Context vector: {context_vec_2}")



#################################################################################
# Computing attention weights for all input tokens
#################################################################################

# So far, we have computed attention weights and the context vector for input 2
# Now let’s extend this computation to calculate attention weights and context vectors for all inputs.

attn_scores = torch.empty(6, 6)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)
print(f"\n Attention scores: \n {attn_scores}")


# When computing the preceding attention score tensor, we used for loops in
# Python. However, for loops are generally slow, and we can achieve the same results using matrix multiplication

attn_scores = torch.matmul(inputs, inputs.T) # or inputs @ inputs.T
# print(f"\n Attention scores: \n {attn_scores}") We get the same attention scores as earlier

# We normalize each row so that the value in each row sum to 1
attn_weights = torch.softmax(attn_scores, dim=-1)
print(f"\n Attention weights: \n {attn_weights}")

row_2_sum = sum([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
print("Row 2 sum:", row_2_sum)
print("All row sums:", attn_weights.sum(dim=-1))

#--------------------------------------------------------------------------------------------------------------------
# In the context of using PyTorch, the dim parameter in functions like torch.softmax
# specifies the dimension of the input tensor along which the function will be computed.
# By setting dim=-1, we are instructing the softmax function to apply the normalization
# along the last dimension of the attn_scores tensor.
# If attn_scores is a two-dimensional tensor (for example, with a shape of [rows, columns]),
# it will normalize across the columns so that the values in each row (summing over the column  dimension) sum up to 1
#--------------------------------------------------------------------------------------------------------------------

# We can verify that the rows indeed all sum to 1:
row_2_sum = sum([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
print("Row 2 sum:", row_2_sum)
print("All row sums:", attn_weights.sum(dim=-1))

# In the third and final step of simple self-attention mechanism, we use these attention weights to compute all
# context vectors via matrix multiplication

all_context_vecs = torch.matmul(attn_weights, inputs) # or attn_weights @ inputs
print(f"\n Context vectors: \n {all_context_vecs}")