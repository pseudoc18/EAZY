import numpy as np
import torch

import json
from collections import Counter
import re

import heapq

class MaxHeap:
    def __init__(self, input_list):
        """
        Initialize the heap with the input list.
        The input is a list of tuples: [(index1, value1), (index2, value2), ...].
        """
        self.index_value_map = {}  # To store the latest values for each index
        for (index, value) in input_list:
            self.index_value_map[index] = value
        # Build the heap with (-value, index) for max heap property
        self.heap = [(-value, index) for index, value in self.index_value_map.items()]
        heapq.heapify(self.heap)

    def update(self, new_list):
        """
        Update the heap with a new list of (index, value).
        Adds new indices or updates existing ones.
        """
        for (index, value) in new_list:
            if index in self.index_value_map:
                # Update the existing index value
                self.index_value_map[index] += value
            else:
                # Add new index and value
                self.index_value_map[index] = value
            # Push the updated value into the heap
            heapq.heappush(self.heap, (-self.index_value_map[index], index))

    def get_top_k(self, k, return_value=False):
        """
        Retrieve the top k indices based on their values.
        """
        # Extract the top k elements, removing duplicates using a set
        seen = set()
        
        result = []
        result_with_value = []
        while len(result) < k and self.heap:
            neg_value, index = heapq.heappop(self.heap)
            # Check for updated values
            if index in seen or -neg_value != self.index_value_map[index]:
                continue
            seen.add(index)
            result.append(index)
            result_with_value.append((index, -neg_value))
        
        # Reinsert the extracted elements to preserve the heap
        for (index, _) in result_with_value:
            heapq.heappush(self.heap, (-_, index))
        
        if return_value:
            return result_with_value
        else:
            return result




def extract_image_id(filename):
    match = re.search(r'(\d+)\.jpg$', filename)
    if match:
        return match.group(1).lstrip('0')
    else:
        return None


def get_control_ids(model, return_tokens=False):

    with open('/path/to/outlier_word.json') as f:
        outlier_tokens = json.load(f)

    outlier_freq_list = [token[0] for token in Counter(outlier_tokens).most_common()]


    function_tokens = outlier_freq_list[1:18]

    content_tokens = outlier_freq_list[18:]


    tokens_to_control = ['▁Answer', '.', ':', '<0x0A>',' ','\'',',', "'",'"','▁Type','▁iment','▁D', '?', '!', '▁The', '▁pol', 'is', 'The', '▁to','▁are']
    # tokens_to_control = meaningful_outlier
    tokens_to_control = list(set(function_tokens + tokens_to_control))

    function_ids = model.llama_tokenizer.convert_tokens_to_ids(tokens_to_control)

    content_ids = model.llama_tokenizer.convert_tokens_to_ids(content_tokens + ['▁unique'])

    content_ids = list(set(content_ids) - set(function_ids))

    # function_ids = function_ids + [1]
    function_ids = list(set(function_ids))
    
    if return_tokens:
        return tokens_to_control, content_tokens
    else:
        return function_ids, content_ids


# def get_layer_attention(att, layer_idx, head_idx = []):
    
#     '''
#     attention_weights: tuple of (generated tokens number)

#     attention_weights[0]: tuple of (number of layers)

#     attention_weights[0][0]: tensor of (batch_size, number of heads, token idx 0, number of tokens)
    
#     Note: Only apply for greedy decoding for now
#     '''
    
#     att_list = []
#     for att_ in att:
        
#         if head_idx == []:
#             # sum over all heads
#             att_list.append(att_[layer_idx][0:1].sum(dim=1).squeeze(0).cpu().squeeze(0))
#         else:
#             # sum over selected heads
#             att_list.append(att_[layer_idx][0:1,head_idx,:,:].sum(dim=1).squeeze(0).cpu().squeeze(0))


#     initial_att= att_list[0] # <BOS> token
#     generated_att_list = att_list[1:] # rest generated tokens
    
#     # Padding tensors to the maximum length
#     from torch.nn.utils.rnn import pad_sequence
#     padded_att = pad_sequence(generated_att_list, batch_first=True, padding_value=0)

#     # print(padded_att.shape)
#     return padded_att


import torch
from torch.nn.utils.rnn import pad_sequence

def get_layer_attention(att, layer_idx, head_idx=[]):
    """
    Extracts and processes attention weights from specified layers and heads.

    Parameters:
    att : tuple
        Tuple containing attention weights for generated tokens.
    layer_idx : int or list of int
        Layer indices to extract attention from.
    head_idx : list, optional
        List of head indices to sum over. If empty, sum over all heads.

    Returns:
    torch.Tensor
        Padded attention tensor of shape (generated tokens, max_seq_len).
    """
    if isinstance(layer_idx, int):
        layer_idx = [layer_idx]  # Ensure layer_idx is a list
    
    att_list = []
    for att_ in att:
        # Sum attention over selected layers
        selected_layers = torch.stack([att_[l][0:1] for l in layer_idx], dim=0)
        
        if head_idx:
            selected_heads = selected_layers[:, :, head_idx, :, :].sum(dim=2)
        else:
            selected_heads = selected_layers.sum(dim=2)  # Sum over all heads
        
        summed_att = selected_heads.sum(dim=0).squeeze(0).cpu().squeeze(0)
        att_list.append(summed_att)
    
    # Separate initial and generated token attention
    initial_att = att_list[0]  # <BOS> token
    generated_att_list = att_list[1:]  # Rest of the generated tokens
    
    # Pad tensors to the maximum length
    padded_att = pad_sequence(generated_att_list, batch_first=True, padding_value=0)
    
    return padded_att



def text_to_tokens_list(model_name, query, model, non_idxed = False, no_image_token = False): 
    try:
        p_before, p_after = query.split('<ImageHere>')
        p_before = model.system_message + p_before if model_name in ["shikra", "llava-1.5", "llava-next"] else p_before
        p_before_tokens = model.llama_tokenizer(
            p_before, return_tensors="pt", add_special_tokens=False).to("cuda").input_ids
        p_after_tokens = model.llama_tokenizer(
            p_after, return_tensors="pt", add_special_tokens=False).to("cuda").input_ids
        p_before_tokens = model.llama_tokenizer.convert_ids_to_tokens(p_before_tokens[0].tolist())
        p_after_tokens = model.llama_tokenizer.convert_ids_to_tokens(p_after_tokens[0].tolist())

        bos = torch.ones([1, 1], dtype=torch.int64, device="cuda") * model.llama_tokenizer.bos_token_id
        bos_tokens = model.llama_tokenizer.convert_ids_to_tokens(bos[0].tolist())
    except:
        p_before, p_after = query.split('<ImageHere>')
        p_before = model.system_message + p_before if model_name in ["shikra", "llava-1.5", "llava-next"] else p_before
        p_before_tokens = model.llm_tokenizer(
            p_before, return_tensors="pt", add_special_tokens=False).to("cuda").input_ids
        p_after_tokens = model.llm_tokenizer(
            p_after, return_tensors="pt", add_special_tokens=False).to("cuda").input_ids
        p_before_tokens = model.llm_tokenizer.convert_ids_to_tokens(p_before_tokens[0].tolist())
        p_after_tokens = model.llm_tokenizer.convert_ids_to_tokens(p_after_tokens[0].tolist())

        bos = torch.ones([1, 1], dtype=torch.int64, device="cuda") * model.llm_tokenizer.bos_token_id
        bos_tokens = model.llm_tokenizer.convert_ids_to_tokens(bos[0].tolist())


    NUM_IMAGE_TOKENS = 256 if model_name == "shikra" else 32
    NUM_IMAGE_TOKENS = 576 if model_name == "llava-1.5" or model_name == "llava-next" else NUM_IMAGE_TOKENS
    
    if no_image_token == True:
        tokens = bos_tokens + p_before_tokens + p_after_tokens
    else:
        tokens = bos_tokens + p_before_tokens + ['img_token'] * NUM_IMAGE_TOKENS + p_after_tokens
    seq_len = len(tokens)
    len1 = len(bos_tokens + p_before_tokens)
    if model_name == "instructblip":
        len2 = len(bos_tokens + p_before_tokens + ['img_token'] * NUM_IMAGE_TOKENS + p_after_tokens[:p_after_tokens.index(".")+1])
    else:
        len2 = len(bos_tokens + p_before_tokens + ['img_token'] * NUM_IMAGE_TOKENS + p_after_tokens[:p_after_tokens.index(":")+1])
    # print(len(tokens))
    # print(len1, len2)

    non_idxed_token = tokens
    
    tokens = [str(idx) + "-" + token for idx, token in enumerate(tokens)]
    # print(tokens)
    
    if non_idxed == True:
        return tokens, non_idxed_token
    else:
        return tokens



def prob2ppl(predicted_probabilities):
    """
    Calculate perplexity from predicted token probabilities.

    Args:
        predicted_probabilities: List of probabilities for each generated token.

    Returns:
        Perplexity value (float).
    """
    log_probs = torch.log(torch.tensor(predicted_probabilities))
    sequence_length = len(predicted_probabilities)
    perplexity = torch.exp(-torch.sum(log_probs) / sequence_length).item()
    
    return perplexity



# def find_token_indexes(all_token_list, hallucinatory_word, tokenizer, model_name):
#     """
#     Find the token indexes corresponding to a hallucinatory word in generated text.

#     Args:
#         all_token_list (list): The full input + output tokens. # get from text_to_tokens_list
#         hallucinatory_word (str): The word identified as hallucinated.
#         tokenizer: The tokenizer used for the model.

#     Returns:
#         List of token indexes corresponding to the hallucinatory word.
#     """
#     if model_name == "shikra":
#         shift_index = 302
#     elif model_name == "llava-1.5" or model_name == "llava-next":
#         shift_index = 623


#     # Tokenize the hallucinatory word
#     hallucinated_tokens = tokenizer(hallucinatory_word, add_special_tokens=False).input_ids
#     # print(hallucinated_tokens)
#     hall_token_index = []

#     # Find the starting index of the hallucinated tokens in the generated tokens
#     for i in range(len(all_token_list) - len(hallucinated_tokens) + 1):
#         if list(all_token_list[i : i + len(hallucinated_tokens)]) == hallucinated_tokens:
#             # Return the token indexes as a list
#             hall_token_index.extend(list(range(i, i + len(hallucinated_tokens))))

#     # Return an empty list if the hallucinated tokens are not found
#     return hall_token_index




def find_token_indexes(generated_text, hallucinatory_word, tokenizer, model_name):
    """
    Find the token indexes corresponding to a hallucinatory word in generated text.

    Args:
        generated_text (str): The full text generated by the model.
        hallucinatory_word (str): The word identified as hallucinated.
        tokenizer: The tokenizer used for the model.

    Returns:
        List of token indexes corresponding to the hallucinatory word.
    """
    if model_name == "shikra":
        shift_index = 302
    elif model_name == "llava-1.5" or model_name == "llava-next":
        shift_index = 623
    else:
        shift_index = 623
    
    # Tokenize the generated text
    generated_tokens = tokenizer(generated_text, return_tensors="pt").input_ids[0]

    # Tokenize the hallucinatory word
    hallucinated_tokens = tokenizer(hallucinatory_word, add_special_tokens=False).input_ids
    
    hall_token_index = []

    # Find the starting index of the hallucinated tokens in the generated tokens
    for i in range(len(generated_tokens) - len(hallucinated_tokens) + 1):
        if list(generated_tokens[i : i + len(hallucinated_tokens)]) == hallucinated_tokens:
            # Return the token indexes as a list
            hall_token_index.extend(list(range(shift_index + i, shift_index + i + len(hallucinated_tokens))))

    # Return an empty list if the hallucinated tokens are not found
    return hall_token_index




def get_topk_img_token_indices(layer_att, target_idx, k, model_name, return_values=False):
    '''
    layer_att: tensor of (number of tokens, number of tokens)
    623 = 622 input tokens + 1 <BOS> token
    '''
    
    if model_name == "shikra":
        shift_index = 303
        first_image_token = 34
        last_image_token = 289
    elif model_name == "llava-1.5":
        shift_index = 623
        first_image_token = 34
        last_image_token = 609
    else:
        shift_index = 623
        first_image_token = 34
        last_image_token = 609
    # print("==================")
    # print(layer_att.shape)
    # print(target_idx)
    # print(target_idx - shift_index)
    # Sort indices based on values in descending order
    sorted_indices = torch.argsort(layer_att[target_idx - shift_index, :], descending=True)
    
    # Filter for indices within the range [34, 609] and get values
    # filtered_indices = [(idx.item(), data[target_idx - 623, idx].item()) 
    #                     for idx in sorted_indices if 34 <= idx <= 609]
    filtered_indices = []
    # print('-------')
    # print(last_image_token)
    for idx in sorted_indices:
        if first_image_token <= idx.item() and idx.item() <= last_image_token:
            filtered_indices.append(idx.item())
            # print(idx.item())
    
    # filtered_indices = [idx.item() for idx in sorted_indices if first_image_token <= idx and idx <= last_image_token]
    
    # Select the top-k indices and their values
    topk_indices = filtered_indices[:min(k, len(filtered_indices))]

    
    if return_values:
        topk_values = [(idx, layer_att[target_idx - shift_index, idx].item()) for idx in topk_indices]
        return topk_indices, topk_values
    
    return topk_indices








def get_topk_attention_ratio(layer_att, target_idx, k, model_name):
    """
    Computes the ratio of attention scores for the top-K image tokens 
    to the total attention score for all image tokens.

    Parameters:
    - layer_att: Tensor of shape (number of tokens, number of tokens)
    - target_idx: Index of the target token
    - k: Number of top image tokens to consider
    - model_name: Model identifier (e.g., "shikra", "llava-1.5")

    Returns:
    - ratio: The fraction of total image attention score that belongs to the top-K image tokens
    """
    model_config = {
        "shikra": (303, 34, 289),
        "llava-1.5": (623, 34, 609)
    }
    shift_index, first_image_token, last_image_token = model_config.get(model_name, (623, 34, 609))
    
    adj_target_idx = target_idx if target_idx < shift_index else target_idx - shift_index
    image_attention_scores = layer_att[adj_target_idx, first_image_token:last_image_token + 1]
    total_image_attention = image_attention_scores.sum().item()
    
    if total_image_attention == 0:
        return 0.0
    
    sorted_indices = torch.argsort(image_attention_scores, descending=True)
    topk_indices = sorted_indices[:min(k, len(sorted_indices))] + first_image_token
    topk_attention_score = image_attention_scores[topk_indices - first_image_token].sum().item()
    
    return topk_attention_score / total_image_attention


# def get_topk_attention_ratio(layer_att, target_idx, k, model_name):
#     '''
#     Computes the ratio of attention scores for the top-K image tokens 
#     to the total attention score for all image tokens.

#     Parameters:
#     - layer_att: Tensor of shape (number of tokens, number of tokens)
#     - target_idx: Index of the target token
#     - k: Number of top image tokens to consider
#     - model_name: Model identifier (e.g., "shikra", "llava-1.5")

#     Returns:
#     - ratio: The fraction of total image attention score that belongs to the top-K image tokens
#     '''

#     # Set shift index and image token range based on model
#     model_config = {
#         "shikra": (303, 34, 289),
#         "llava-1.5": (623, 34, 609)
#     }
#     shift_index, first_image_token, last_image_token = model_config.get(model_name, (623, 34, 609))

#     # Adjust target index if necessary
#     adj_target_idx = target_idx if target_idx < shift_index else target_idx - shift_index

#     # Get all image token attention scores
#     image_attention_scores = layer_att[adj_target_idx, first_image_token:last_image_token + 1]

#     # Compute total attention score for all image tokens
#     total_image_attention = image_attention_scores.sum().item()

#     if total_image_attention == 0:  # Avoid division by zero
#         return 0.0

#     # Get top-K image token indices and values
#     topk_indices, topk_values = get_topk_img_token_indices(layer_att, target_idx, k, model_name, return_values=True)

#     # Compute total attention score for top-K image tokens
#     topk_attention_score = sum(val for _, val in topk_values)

#     # Compute ratio
#     ratio = topk_attention_score / total_image_attention

#     return ratio
