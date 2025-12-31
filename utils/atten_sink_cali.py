import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# # Load model and tokenizer
# model_name = "liuhaotian/llava-v1.5-7b"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(model_name)

# # Define tokens to control
# tokens_to_control = ['Answer', '.', ':', '<0x0A>','','\'',',']
# token_ids_to_control = tokenizer.convert_tokens_to_ids(tokens_to_control)


# Define the hook function
def modify_attention_weights(module, input, output):
    '''
    ouput: tuple of 3 tensors
    output[0]: hidden_state (bs, seq_len, hidden_size)
    output[1]: attentions (bs, num_heads, seq_len, seq_len)
    output[2]: cache of key-value pairs if model is using cache
    '''
    
    attention_weights = output[1]  # attention weights are typically the second output

    token_ids_to_control=[22550, 29889, 29901, 13, 0, 29915, 29892]
    # input_ids = module.current_input_ids
    input_ids = module._modules['input_ids'] if hasattr(module, '_modules') else None
    
    # Adjust the attention weights for each head and layer as desired
    for i in range(attention_weights.size(1)):  # iterate over heads
        average_attention = attention_weights[:, i, :, :].mean(dim=2, keepdim=True)
        for j in range(attention_weights.size(2)):  # iterate over tokens
            if input_ids[j] in token_ids_to_control:  # check if token is in control list
                # Modify attention for the selected tokens (e.g., redistribute to other tokens)
                # set to average attention and renormalize the attention weights
                attention_weights[:, i, :, j] = average_attention
                attention_weights[:, i, :, j] /= attention_weights[:, i, :, j].sum(dim=2, keepdim=True)
            # if there is token whose attention weights is 5 times higher than the average attention weights, redistribute the attention weights
            elif attention_weights[:, i, :, j].max() > 5 * average_attention:
                attention_weights[:, i, :, j] = average_attention
                attention_weights[:, i, :, j] /= attention_weights[:, i, :, j].sum(dim=2, keepdim=True)


def register_hook_func(model, start_layer, end_layer):
        
    # Register the hook function to the desired layers
    for i in range(start_layer, end_layer):
        # model.model.transformer.h[i].self_attn.register_forward_hook(modify_attention_weights)
        model.model.layers[i].self_attn.register_forward_hook(modify_attention_weights)
   
    
    
 