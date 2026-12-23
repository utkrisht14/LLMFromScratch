from importlib.metadata import version
import tiktoken

print("tiktoken version:", version("tiktoken"))

tokenizer = tiktoken.get_encoding("gpt2")

text = (
"Hello, do you like tea? <|endoftext|> In the sunlit terraces"
"of someunknownPlace."
)

integer = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print("\n Encoded text: ")
print(integer)

strings = tokenizer.decode(integer)
print("\n Decoded text: ")
print(strings)