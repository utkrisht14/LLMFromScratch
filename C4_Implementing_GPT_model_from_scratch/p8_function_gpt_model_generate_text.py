import torch
import tiktoken

from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M

def generate_text_simple(model, idx,
                         max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

torch.manual_seed(123)
tokenizer = tiktoken.get_encoding("gpt2")

# Let's try now to generate the simple text
start_context = "Hello I am"
encoded = tokenizer.encode(start_context)
print("encoded:", encoded)
encoded_tensor = torch.tensor(encoded).unsqueeze(0)
print("encoded_tensor.shape:", encoded_tensor.shape)


#-------------------------------------------------------------------------------------------------------------
# Next, we put the model into .eval() mode. This disables random components like dropout,
# which are only used during training, and use the generate_text_simple  function on the encoded input tensor:
#-------------------------------------------------------------------------------------------------------------
model = GPTModel(GPT_CONFIG_124M)
model.eval()
out = generate_text_simple(model=model,
                           idx= encoded_tensor,
                           max_new_tokens=6,
                           context_size=GPT_CONFIG_124M["context_length"])

print("Output:", out)
print("Output length:", len(out[0]))

# Print the decoded text
decoded_text = tokenizer.decode(out[0].tolist())
print(decoded_text)