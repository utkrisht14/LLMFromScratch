"""Run from Chapter 5 after p11. No training or checkpoint writes."""
from pathlib import Path
import sys

import tiktoken
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel

PROMPT = "Every effort moves you"
CONFIG = dict(GPT_CONFIG_124M, context_length=1024, qkv_bias=True, drop_rate=0.0)


def check_weights(model, w):
    """Compare every learned tensor, reversing the conversion performed in p11."""
    checked = set()

    def check(name, actual, source):
        if not torch.equal(actual, w[source]):
            raise ValueError(f"Weight mismatch: {name} vs {source}. Check p11.")
        checked.add(name)

    check("tok_emb.weight", model.tok_emb.weight, "wte.weight")
    check("pos_emb.weight", model.pos_emb.weight, "wpe.weight")
    check("out_head.weight", model.out_head.weight, "wte.weight")
    check("final_norm.scale", model.final_norm.scale, "ln_f.weight")
    check("final_norm.shift", model.final_norm.shift, "ln_f.bias")

    for i, block in enumerate(model.trf_blocks):
        src, dst = f"h.{i}.", f"trf_blocks.{i}."
        params = dict(block.named_parameters())
        for part in ("weight", "bias"):
            names = [f"attn.W_{q}.{part}" for q in ("query", "key", "value")]
            combined = torch.cat([params[n] for n in names], dim=0)
            if part == "weight":
                combined = combined.T
            key = src + "attn.c_attn." + part
            if not torch.equal(combined, w[key]):
                raise ValueError(f"Q/K/V mismatch in block {i}: check {key} in p11.")
            checked.update(dst + n for n in names)

            for layer, original in (("attn.out_proj", "attn.c_proj"),
                                    ("ffn.layers.0", "mlp.c_fc"),
                                    ("ffn.layers.2", "mlp.c_proj")):
                name = f"{layer}.{part}"
                value = params[name]
                check(dst + name, value.T if part == "weight" else value,
                      src + original + "." + part)

            for j in (1, 2):
                name = f"norm{j}." + ("scale" if part == "weight" else "shift")
                check(dst + name, params[name], src + f"ln_{j}.{part}")

    missing = set(dict(model.named_parameters())) - checked
    if missing:
        raise ValueError(f"Unchecked model parameters: {sorted(missing)}")
    print(f"PASS  All {len(checked)} parameter tensors match the original weights.")


def reference_logits(ids, w):
    """Independent GPT-2 Small forward pass using the original matrix layout."""
    batch, length = ids.shape
    x = w["wte.weight"][ids] + w["wpe.weight"][:length]

    def norm(x, name):
        return F.layer_norm(x, (768,), w[name + ".weight"], w[name + ".bias"], 1e-5)

    def project(x, name):
        return x @ w[name + ".weight"] + w[name + ".bias"]

    for i in range(12):
        h = f"h.{i}."
        qkv = project(norm(x, h + "ln_1"), h + "attn.c_attn")
        # GPT-2 Small has 12 heads with 64 features per head.
        q, k, v = [t.reshape(batch, length, 12, 64).transpose(1, 2)
                   for t in qkv.chunk(3, dim=-1)]
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        context = context.transpose(1, 2).reshape(batch, length, 768)
        x = x + project(context, h + "attn.c_proj")
        hidden = project(norm(x, h + "ln_2"), h + "mlp.c_fc")
        x = x + project(F.gelu(hidden, approximate="tanh"), h + "mlp.c_proj")

    return norm(x, "ln_f") @ w["wte.weight"].T


@torch.inference_mode()
def main():
    # Verify on CPU so GPU rounding differences do not affect the comparison.
    model = GPTModel(CONFIG).cpu()
    model.load_state_dict(torch.load(HERE / "gpt2_pretrained.pth",
                                     map_location="cpu", weights_only=True), strict=True)
    model.eval()
    raw = load_file(str(HERE / "gpt2_weights" / "model.safetensors"), device="cpu")
    weights = {k.removeprefix("transformer."): v for k, v in raw.items()}
    check_weights(model, weights)

    tokenizer = tiktoken.get_encoding("gpt2")
    for prompt in ("The capital of France is", PROMPT):
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        actual = model(ids)
        expected = reference_logits(ids, weights)
        if not torch.isfinite(actual).all():
            raise ValueError("Non-finite model logits. Check attention and normalization.")
        error = (actual - expected).abs().max().item()
        print(f"Maximum logit difference for {prompt!r}: {error:.6g}")
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)
        top = actual[0, -1].softmax(dim=-1).topk(5)
        for prob, token in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {tokenizer.decode([token])!r:20} {prob:.2%}")

    print("PASS  Both prompts match the independent GPT-2 calculation.")
    del weights, raw

    # Generate a deterministic continuation on the available device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ids = torch.tensor([tokenizer.encode(PROMPT)], device=device)
    for _ in range(40):
        logits = model(ids[:, -CONFIG["context_length"]:])
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if next_id.item() == tokenizer.eot_token:
            break
        ids = torch.cat((ids, next_id), dim=1)
    print(f"\nGenerated text ({device}):\n{tokenizer.decode(ids[0].tolist())}")


if __name__ == "__main__":
    main()
