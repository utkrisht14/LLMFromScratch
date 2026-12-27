import torch
from pathlib import Path
from safetensors.torch import load_file

from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M

from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel


# Update configuration to match pretrained GPT-2
GPT_CONFIG_124M = GPT_CONFIG_124M.copy()

GPT_CONFIG_124M.update({
    "context_length": 1024,
    "qkv_bias": True,
    "drop_rate": 0.0
})

@torch.no_grad()
def load_weights_into_gpt(model, weights):

    # Handle optional transformer prefix
    prefix = "transformer." if "transformer.wte.weight" in weights else ""

    def get_weight(name):
        return weights[prefix + name]

    # Support both modern and legacy LayerNorm parameter names
    def load_layer_norm(layer, name):

        if prefix + name + ".weight" in weights:
            layer.scale.copy_(get_weight(name + ".weight"))
            layer.shift.copy_(get_weight(name + ".bias"))
        else:
            layer.scale.copy_(get_weight(name + ".g"))
            layer.shift.copy_(get_weight(name + ".b"))

    # --------------------------------------------------
    # 1. Load token and positional embeddings
    # --------------------------------------------------

    model.tok_emb.weight.copy_(get_weight("wte.weight"))
    model.pos_emb.weight.copy_(get_weight("wpe.weight"))

    # --------------------------------------------------
    # 2. Iterate through all Transformer blocks
    # --------------------------------------------------

    for b in range(len(model.trf_blocks)):

        block = model.trf_blocks[b]

        # --------------------------------------------------
        # 3. Extract combined Query, Key and Value weights
        # --------------------------------------------------

        qkv_weight = get_weight(f"h.{b}.attn.c_attn.weight")

        q_weight, k_weight, v_weight = torch.chunk(
            qkv_weight, 3, dim=1
        )

        # Transpose to match PyTorch nn.Linear
        block.attn.W_query.weight.copy_(q_weight.T)
        block.attn.W_key.weight.copy_(k_weight.T)
        block.attn.W_value.weight.copy_(v_weight.T)

        # --------------------------------------------------
        # 4. Extract Query, Key and Value biases
        # --------------------------------------------------

        qkv_bias = get_weight(f"h.{b}.attn.c_attn.bias")

        q_bias, k_bias, v_bias = torch.chunk(
            qkv_bias, 3, dim=0
        )

        block.attn.W_query.bias.copy_(q_bias)
        block.attn.W_key.bias.copy_(k_bias)
        block.attn.W_value.bias.copy_(v_bias)

        # --------------------------------------------------
        # 5. Load attention output projection
        # --------------------------------------------------

        block.attn.out_proj.weight.copy_(
            get_weight(f"h.{b}.attn.c_proj.weight").T
        )

        block.attn.out_proj.bias.copy_(
            get_weight(f"h.{b}.attn.c_proj.bias")
        )

        # --------------------------------------------------
        # 6. Load feed-forward network
        # --------------------------------------------------

        block.ffn.layers[0].weight.copy_(
            get_weight(f"h.{b}.mlp.c_fc.weight").T
        )

        block.ffn.layers[0].bias.copy_(
            get_weight(f"h.{b}.mlp.c_fc.bias")
        )

        block.ffn.layers[2].weight.copy_(
            get_weight(f"h.{b}.mlp.c_proj.weight").T
        )

        block.ffn.layers[2].bias.copy_(
            get_weight(f"h.{b}.mlp.c_proj.bias")
        )

        # --------------------------------------------------
        # 7. Load both Layer Normalization layers
        # --------------------------------------------------

        load_layer_norm(block.norm1, f"h.{b}.ln_1")
        load_layer_norm(block.norm2, f"h.{b}.ln_2")

        print(f"Transformer block {b + 1} loaded successfully")

    # --------------------------------------------------
    # 8. Load final Layer Normalization
    # --------------------------------------------------

    load_layer_norm(model.final_norm, "ln_f")

    # --------------------------------------------------
    # 9. Load output head using token embedding weights
    # --------------------------------------------------

    model.out_head.weight.copy_(get_weight("wte.weight"))

    return model


if __name__ == "__main__":

    # Locate downloaded weights
    weights_path = (
        Path(__file__).parent / "gpt2_weights" / "model.safetensors"
    )

    # Load pretrained weights
    weights = load_file(weights_path, device="cpu")

    # Initialize our own GPT architecture
    model = GPTModel(GPT_CONFIG_124M)

    # Inspect pretrained GPT-2 parameters (optional)
    print("\nPretrained GPT-2 parameters:\n")

    for name, tensor in weights.items():
        print(name, tensor.shape)

    # Inspect our GPTModel parameters (optional)
    print("\nOur GPTModel parameters:\n")

    for name, param in model.named_parameters():
        print(name, param.shape)

    # Load pretrained weights into our GPT architecture
    model = load_weights_into_gpt(model, weights)

    # Switch to evaluation mode
    model.eval()

    # Verify that token embedding weights were copied correctly
    prefix = "transformer." if "transformer.wte.weight" in weights else ""

    assert torch.equal(
        model.tok_emb.weight,
        weights[prefix + "wte.weight"]
    )

    # Save the converted pretrained model
    save_path = Path(__file__).with_name("gpt2_pretrained.pth")

    torch.save(model.state_dict(), save_path)

    print("\nAll pretrained weights loaded successfully.")
    print("Model saved at:", save_path)