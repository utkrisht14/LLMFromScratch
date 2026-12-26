import tiktoken
import torch
import torch.nn as nn
from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C4_Implementing_GPT_model_from_scratch.p8_function_gpt_model_generate_text import generate_text_simple


GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    decoded = tokenizer.decode(token_ids.squeeze().tolist())
    return decoded


start_context = "Every effort moves you"
tokenizer = tiktoken.get_encoding("gpt2")


token_ids = generate_text_simple(
    model= model,
    idx = text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"]
)

print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


# Now we feed the inputs into the model examples, each comprising three tokens.
# Then we apply the softmax function to transform these logits into probability scores

inputs = torch.tensor([[16833, 3626, 6100], # ["every effort moves",
                        [40, 1107, 588]]) # "I really like"]

targets = torch.tensor([[3626, 6100, 345 ], # [" effort moves you",
                         [1107, 588, 11311]]) # " really like chocolate"]

with torch.no_grad():
    logits = model(inputs)
    probas = torch.softmax(logits, dim=-1)
    print("Shape of probability of next word is \n", probas.shape)


# From the above, the output would be torch.Size([2, 3, 50257])
# The first number, 2, corresponds to the two examples (rows) in the inputs, also known as batch size
# The second number, 3, corresponds to the number of tokens in each input (row).
# Finally, the last number corresponds to the embedding dimensionality,  which is determined by the vocabulary size


# probability scores to obtain the corresponding token IDs
token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("\n Token IDs \n: ", token_ids)

# Finally we convert the token IDs back to text
print(f"Targets batch 1: {token_ids_to_text(targets[0], tokenizer)}")
print(f"Outputs batch 1:"
f" {token_ids_to_text(token_ids[0].flatten(), tokenizer)}")

# or each of the two input texts, we can print the initial softmax probability scores corresponding
# to the target tokens using the following code
text_idx = 0
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("Text 1:", target_probas_1)

text_idx = 1
target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("Text 2:", target_probas_2)

