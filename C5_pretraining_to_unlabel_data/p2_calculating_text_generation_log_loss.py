import torch

from C5_pretraining_to_unlabel_data.p1_using_gpt_to_generate_text import (target_probas_1, target_probas_2,
                                                                          logits, targets)

# First, we calculate the log probabilities of the target tokens
log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
print("\n Log Probability \n", log_probas)

# Next, we combine these log probabilities into a single score by computing the average
avg_log_probas = torch.mean(log_probas)
print("\n Average Log Probability \n", avg_log_probas)

#-------------------------------------------------------------------------------------------------------------------
# The goal is to get the average log probability as close to 0 as possible by updating the
# model’s weights as part of the training process. However, in deep learning, the common practice isn’t to push
# the average log probability up to 0 but rather to bring the negative average log probability down to 0.
# The negative average log probability is simply the average log probability multiplied by –1
#-------------------------------------------------------------------------------------------------------------------

# Finally, we invert the sign of the average log probability to obtain the negative log probability
neg_avg_log_probas = avg_log_probas * -1
print("\n Negative Average Log Probability \n", neg_avg_log_probas)

# Before we apply the cross_entropy function, let’s briefly recall the shape of the logits and target tensors:
print("\n Logits shape: \n ", logits.shape)
print("\n Targets shape: \n", targets.shape)

#-------------------------------------------------------------------------------------------------------------------
# From the above output we will get:
#   Logits shape: torch.Size([2, 3, 50257]) => (batch_size, no. of tokens, vocab_size)
#   Targets shape: torch.Size([2, 3]) => (batch_size, no. of tokens)
#-------------------------------------------------------------------------------------------------------------------

# For the cross_entropy loss function in PyTorch, we want to flatten these tensors
# by combining them over the batch dimension:

logits_flat = logits.flatten(0, 1)
targets_flat = targets.flatten()
print("\n Logits Flattened shape: \n", logits_flat.shape)
print("\n Targets Flattened shape: \n", targets_flat.shape)

# The resulting tensor dimensions are: Flattened logits: torch.Size([6, 50257]), Flattened targets: torch.Size([6])

# These targets are the token IDs we want the LLM to generate
# logits contain the unscaled model outputs before they enter the softmax function to obtain the probability scores.


#-------------------------------------------------------------------------------------------------------------------
# Previously, we applied the softmax function, selected the probability scores corresponding to the target IDs,
# and computed the negative average log probabilities.
# PyTorch’s cross_entropy function will take care of all these steps for us:
#-------------------------------------------------------------------------------------------------------------------

loss = torch.nn.functional.cross_entropy(logits)