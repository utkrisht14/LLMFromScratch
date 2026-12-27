from C2_Working_with_text_data.p3_Byte_pair_encoding import tokenizer

with open("../the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text)
print(len(enc_text))

# 50 tokens from the dataset
enc_sample = enc_text[:50]


# One of the easiest and most intuitive ways to create the input–target pairs
# for the nextword prediction task is to create two variables, x and y, where x contains the input
# tokens and y contains the targets, which are the inputs shifted by 1:

context_size = 4 # Context size determines how many tokens are included in the input.
x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]

print("Printing x and y values for the first 5 tokens:")
print(f" x: {x} ")
print(f" y: {y} ")


# By processing the inputs along with the targets, which are the inputs shifted by one
# position, we can create the next-word prediction tasks
for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(context, "---->", desired)


# Now lets try it for the words by using decoder 
for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))