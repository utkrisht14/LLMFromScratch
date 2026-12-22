from C2_Working_with_text_data.p1_tokenizing_text import preprocessed
import re

all_words = sorted(set(preprocessed))
vocab_size = len(preprocessed)
print(vocab_size)

# After determining that the vocabulary size, we create the vocabulary
# and print its first 51 entries for illustration purposes

vocab = {token:integer for integer, token in enumerate(all_words)}

for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 50:
        break


# Implementing a simple text tokenizer
class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])

        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

# Lets test the tokenizer
tokenizer = SimpleTokenizerV1(vocab)
text = """"It's the last he painted, you know,"
Mrs. Gisburn said with pardonable pride."""

ids = tokenizer.encode(text)
print("\n Encoded text:")
print(ids)

print("\n Decoded text:")
print(tokenizer.decode(ids))

# Let's encode the text on a sample data
text = "Hello, do you like the text."
# print(tokenizer.encode(text))

# The above code will throw an error because "Hello" is not in its keyword

all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}

# So we build a simple text tokenizer that handles unknown words
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'(<\|endoftext\|>|[,.:;?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>"
            for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text


# Since we have built the tokenizer TokenizerV2, lets try it on the sample data

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print("\n Encoded text:")
print(text)

# Next, let’s tokenize the sample text using the SimpleTokenizerV2 on the vocab we previously created
tokenizer = SimpleTokenizerV2(vocab)
print(tokenizer.encode(text))

# Decoded text
print(tokenizer.decode(tokenizer.encode(text)))