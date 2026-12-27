import torch
from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import (
    text_to_token_ids, token_ids_to_text
)
from pathlib import Path
import tiktoken

def generate(model, idx, max_new_tokens, context_size,
             temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if idx_next == eos_id:
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
GPT_CONFIG_124M["context_length"] = 256
# Load previously trained weights onto CPU
model = GPTModel(GPT_CONFIG_124M)
model_path = Path(__file__).with_name("gpt_model.pth")

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

tokenizer = tiktoken.get_encoding("gpt2")

# Let’s now see this new generate function in action:
torch.manual_seed(123)
token_ids = generate(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=15,
    context_size=GPT_CONFIG_124M["context_length"],
    top_k=25,
    temperature=1.4
)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))