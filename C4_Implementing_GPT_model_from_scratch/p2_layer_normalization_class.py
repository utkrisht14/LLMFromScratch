import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()

        # Prevent division by zero
        self.eps = 1e-5

        # Learnable multiplier for each embedding feature
        self.scale = nn.Parameter(torch.ones(emb_dim))

        # Learnable bias for each embedding feature
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):

        # Calculate mean across each token's embedding dimensions
        mean = x.mean(dim=-1, keepdim=True)

        # Calculate population variance for each token
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize features to approximately zero mean and unit variance
        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        # Learn the optimal magnitude and offset for each feature
        return self.scale * norm_x + self.shift




torch.manual_seed(123)
batch_example = torch.randn(2, 5)
ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)

print(out_ln)

mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)

print(f"\n Mean: {mean}, \n Variance: {var}")