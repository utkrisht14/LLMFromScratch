import tiktoken

from C4_Implementing_GPT_model_from_scratch.p0_setting_GPT_config import GPT_CONFIG_124M
from C5_pretraining_to_unlabel_data.p5_training_on_gpt_model import model
from C4_Implementing_GPT_model_from_scratch.p8_function_gpt_model_generate_text import generate_text_simple
from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import text_to_token_ids


GPT_CONFIG_124M = GPT_CONFIG_124M.copy()
GPT_CONFIG_124M["context_length"] = 256

model = model.to("cpu")
model.eval()

# Next, we plug the GPTModel instance (model) into the generate_text_simple function,
# which uses the LLM to generate one token at a time:

tokenizer = tiktoken.get_encoding("gpt2")
token_ids = generate_text_simple(
model=model,
idx=text_to_token_ids("Every effort moves you", tokenizer),
max_new_tokens=25,
context_size=GPT_CONFIG_124M["context_length"]
)