import torch
import tiktoken
from pathlib import Path

from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel

from C5_pretraining_to_unlabel_data.p11_loading_pretrained_weights import GPT_CONFIG_124M

from C5_pretraining_to_unlabel_data.p9_modified_text_generation_function import generate

from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import (
    text_to_token_ids, token_ids_to_text
)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model architecture
    model = GPTModel(GPT_CONFIG_124M)

    # Load pretrained GPT-2 weights
    model_path = Path(__file__).with_name("gpt2_pretrained.pth")

    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )

    model.to(device)
    model.eval()

    # Initialize tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Enter your new sentence here
    start_context = "Artificial intelligence is transforming"

    # Generate text
    torch.manual_seed(123)

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(start_context, tokenizer).to(device),
        max_new_tokens=100,
        context_size=GPT_CONFIG_124M["context_length"],
        temperature=0.8,
        top_k=40,
        eos_id=50256
    )

    print("Generated text:\n")
    print(token_ids_to_text(token_ids.cpu(), tokenizer))