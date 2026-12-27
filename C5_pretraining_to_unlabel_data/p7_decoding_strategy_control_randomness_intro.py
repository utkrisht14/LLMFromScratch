import torch
import tiktoken
from pathlib import Path

from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C4_Implementing_GPT_model_from_scratch.p7_gpt_model_architecture_implementation import GPTModel
from C4_Implementing_GPT_model_from_scratch.p8_function_gpt_model_generate_text import generate_text_simple
from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import (
    text_to_token_ids, token_ids_to_text
)


if __name__ == "__main__":

    GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
    GPT_CONFIG_124M["context_length"] = 256

    # Initialize the model architecture
    model = GPTModel(GPT_CONFIG_124M)

    # Load previously trained weights onto CPU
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

    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            idx=text_to_token_ids(
                "Every effort moves you", tokenizer
            ),
            max_new_tokens=25,
            context_size=GPT_CONFIG_124M["context_length"]
        )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))