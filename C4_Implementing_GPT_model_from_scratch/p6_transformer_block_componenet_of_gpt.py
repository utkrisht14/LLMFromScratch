import torch
import torch.nn as nn
from C3_Coding_attention_mechanism.p8_efficient_multi_head_attn_class import MultiHeadAttention
from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C4_Implementing_GPT_model_from_scratch.p4_feed_forward_neural_network_with_gelu import FeedForward
from C4_Implementing_GPT_model_from_scratch.p2_layer_normalization_class import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiHeadAttention(
            d_in = cfg["emb_dim"],
            d_out = cfg["emb_dim"],
            context_length = cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout = cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )

        self.ffn = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x  # Save the input for shortcut connection
        x = self.norm1(x)
        x = self.attn(x)
        x = self.drop_shortcut(x) + shortcut
        x = x + shortcut # Add the original input back to the output

        shortcut = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


# Let's instantiate a transformer block and feed it some sample data:
torch.manual_seed(123)
x = torch.rand(2, 4, 768)
block =  TransformerBlock(GPT_CONFIG_124M)
output = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("\n Output values: \n", output[:2, :5, :5], " ...")

