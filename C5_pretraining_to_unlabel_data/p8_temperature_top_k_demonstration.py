import torch

torch.manual_seed(123)

vocab = ["coffee", "tea", "water", "juice",
         "milk", "soup", "laptop"]

# Example probabilities
probas = torch.tensor([0.40, 0.30, 0.15, 0.08,
                       0.04, 0.02, 0.01])

# Convert probabilities to equivalent logits for demonstration
logits = torch.log(probas)

top_k = 3
temperature = 0.5

# Step 1: Identify the top 3 logits
top_logits, top_indices = torch.topk(logits, top_k)

# Step 2: Replace remaining logits with negative infinity
min_val = top_logits[-1]

filtered_logits = torch.where(
    logits < min_val,
    -torch.inf,
    logits
)

# Step 3: Apply temperature scaling
scaled_logits = filtered_logits / temperature

# Step 4: Convert logits into probabilities
probas = torch.softmax(scaled_logits, dim=-1)

print("Final probabilities:", probas)

# Step 5: Perform probabilistic sampling
idx_next = torch.multinomial(probas, num_samples=1)

print("Selected token:", vocab[idx_next.item()])