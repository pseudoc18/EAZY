import math
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn

import sys
import os

# Navigate to the script's directory
script_dir = os.path.dirname(__file__)

# Add the parent directory of `script_dir` to sys.path to access the `transformers` package
parent_dir = os.path.dirname(script_dir)
sys.path.append(parent_dir)
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def llama_new_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    query_states = (
        self.q_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    key_states = (
        self.k_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    value_states = (
        self.v_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids
    )

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
        self.head_dim
    )

    if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
            f" {attn_weights.size()}"
        )

    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.max(
            attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
        )

    ### PAI's modification
    if hasattr(self, "use_attn"):
        use_attn = self.use_attn
        img_start_idx = self.img_start_idx
        img_end_idx = self.img_end_idx
    else:
        use_attn = False

    if hasattr(self, "use_cfg"):
        use_cfg = self.use_cfg
    else:
        use_cfg = False

    if use_attn and not use_cfg:
        attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
            attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * self.alpha
            + attn_weights[:, :, -1, img_start_idx:img_end_idx]
        )
    ### PAI's modification

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query_states.dtype
    )

    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def llava_new_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        current_input_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    # [bsz, nh, t, hd]

    if past_key_value is not None:
        # reuse k, v, self_attention
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)

    past_key_value = (key_states, value_states) if use_cache else None

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
            f" {attn_weights.size()}"
        )

    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

    # attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    
    ### modification
    if hasattr(self, "use_attn"):
        use_attn = self.use_attn
    else:
        use_attn = False
        
    if hasattr(self, "image_sink_control"):
        image_sink_control = self.image_sink_control
        img_start_idx = self.img_start_idx
        img_end_idx = self.img_end_idx

    if hasattr(self, "use_cfg"):
        use_cfg = self.use_cfg
    else:
        use_cfg = False

    if use_attn and not use_cfg:
        attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
            attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * self.alpha
            + attn_weights[:, :, -1, img_start_idx:img_end_idx]
        )
        
        # attn_weights[:, :, -1, 347:574] = (
        #     attn_weights[:, :, -1, 347:574].abs() * self.alpha
        #     + attn_weights[:, :, -1, 347:574]
        # )
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query_states.dtype
    )
    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value
    
    
    # current_input_ids = current_input_ids[0].unsqueeze(0)
    # # convert to actual token length by inserting the image tokens
    # index = (current_input_ids == -200).nonzero(as_tuple=True)[1].item()
    # replacement = torch.full((1, 576), -200, device='cuda:0')
    # current_input_ids = torch.cat((current_input_ids[:, :index], replacement, current_input_ids[:, index+1:]), dim=1)[0]
   
    
    # if self.sink_control:
    #     attn_weights = adjust_attention_weights(attn_weights, current_input_ids, self.token_ids_to_control, image_sink_control=self.image_sink_control, \
    #      img_start_idx=img_start_idx, img_end_idx=img_end_idx)
    
    # if self.sink_control and attn_weights.size(2) != attn_weights.size(3): # 
    #     current_input_ids = current_input_ids[0].unsqueeze(0)
    #     # convert to actual token length by inserting the image tokens
    #     index = (current_input_ids == -200).nonzero(as_tuple=True)[1].item()
    #     replacement = torch.full((1, 576), -200, device='cuda:0')
    #     current_input_ids = torch.cat((current_input_ids[:, :index], replacement, current_input_ids[:, index+1:]), dim=1)[0]
    #     # print(f'current_input_ids - llava_new_forward: {current_input_ids}')
    #     # print(f'current_input_ids - llava_new_forward: {current_input_ids.shape}')
    #     # print(f'attention_weights shape: {attn_weights.shape}')
    #     # print(f'attention_weights - llava_new_forward: {attn_weights.shape}')
        
    #     # Adjust the attention weights for each head and layer as de                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             sired
    #     for i in range(attn_weights.size(1)):  # iterate over heads
    #         current_token_idx = attn_weights.size(-1)-1

    #         for j in range(attn_weights.size(2)):  # iterate over tokens
    #             average_attention = attn_weights[:, i, j, :].mean(dim=-1, keepdim=True).squeeze(-1)
    #             var_attention = torch.var(attn_weights[:, i, j, :], dim=-1, unbiased=False)
                
    #             for k in range(attn_weights.size(3)):  # iterate over tokens - current token j to all tokens k
    #                 # print(f'current_input_id: {current_input_ids[0, k].item()}')
    #                 if current_input_ids[k].item() in self.token_ids_to_control:  #  and attn_weights.size(2) != attn_weights.size(3)
    #                     # Modify attention for the selected tokens (e.g., redistribute to other tokens)
    #                     # set to average attention and renormalize the attention weights

    #                     if attn_weights[:, i, j, k] > 5 * average_attention:
    #                         # print(f'current_input_id: {current_input_ids[k].item()}')
    #                         # print(f'current attn_weights: {attn_weights[:, i, j, k]}')
    #                         # print(f'average_attention: {average_attention}')
    #                         # print(f'var_attention: {var_attention}')
    #                         # attn_weights[:, i, :, k] = 0.5 * attn_weights[:, i, :, k]
    #                         attn_weights[:, i, j, k] = average_attention
    #                         attn_weights[:, i, j, :] /= attn_weights[:, i, j, :].sum(dim=-1, keepdim=True)
    #                         # print(f'new attn_weights: {attn_weights[:, i, :, k]}')
                    
    #                 if self.image_sink_control and attn_weights.size(2) != attn_weights.size(3): 
    #                     # print(f'attention weights: {attn_weights[:, i, j, :]}')
    #                     image_average_attention = attn_weights[:, i, j, img_start_idx:img_end_idx].sum(dim=-1).squeeze(-1) / (img_end_idx - img_start_idx)
    #                     image_variance = torch.var(attn_weights[:, i, j, img_start_idx:img_end_idx], dim=-1, unbiased=False)
    #                     if k >= img_start_idx and k <= img_end_idx:
    #                         # if attn_weights.size(2) == 1:
    #                         #     print(f'image token {k} has attention weight {attn_weights[:, i, j, k].item()}')
    #                         #     print(f'image average attention: {image_average_attention.item()}')
    #                         #     print(f'image variance: {image_variance.item()}')
                            
    #                         if attn_weights[:, i, j, k] > 100 * image_average_attention:
    #                             # print(f'k: {k}')
    #                             attn_weights[:, i, j, k] = image_average_attention
    #                             attn_weights[:, i, j, img_start_idx:img_end_idx] /= attn_weights[:, i, j, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)
    #                         elif attn_weights[:, i, j, k] == 0.0:
    #                             attn_weights[:, i, j, k] = 0.01
    #                             attn_weights[:, i, j, img_start_idx:img_end_idx] /= attn_weights[:, i, j, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)
                                
                    
                
    ### modification

    # upcast attention to fp32 for numerical stability
    
    



def llava_modify(model, start_layer, end_layer, use_attn=False, alpha=0.5, use_cfg=True, sink_control=False, image_sink_control=False,
                 img_start_idx=None, img_end_idx=None, token_ids_to_control=[]):
    # , 13092, 1576,3733, 1
    for i in range(start_layer, end_layer):
        model.model.layers[i].self_attn.use_attn = use_attn
        model.model.layers[i].self_attn.alpha = alpha
        model.model.layers[i].self_attn.use_cfg = use_cfg
        model.model.layers[i].self_attn.sink_control = sink_control
        model.model.layers[i].self_attn.image_sink_control = image_sink_control
        model.model.layers[i].self_attn.img_start_idx = img_start_idx
        model.model.layers[i].self_attn.img_end_idx = img_end_idx
        model.model.layers[i].self_attn.forward = types.MethodType(llava_new_forward, model.model.layers[i].self_attn)
        model.model.layers[i].self_attn.token_ids_to_control = token_ids_to_control




def llama_modify(model, start_layer, end_layer, use_attn=False, alpha=0.5, use_cfg=True, sink_control=False, image_sink_control=False,
                 img_start_idx=None, img_end_idx=None, token_ids_to_control=[22550, 29889, 29901, 13, 0, 29915, 29892]):
    
    # if sink_control:
    #     model.model.current_input_ids = None
    
    for i in range(start_layer, end_layer):
        model.model.layers[i].self_attn.use_attn = use_attn
        model.model.layers[i].self_attn.alpha = alpha
        model.model.layers[i].self_attn.use_cfg = use_cfg
        model.model.layers[i].self_attn.img_start_idx = img_start_idx
        model.model.layers[i].self_attn.img_end_idx = img_end_idx
        model.model.layers[i].self_attn.forward = types.MethodType(llama_new_forward, model.model.layers[i].self_attn)
        
        if sink_control:
            model.model.layers[i].self_attn.token_ids_to_control = token_ids_to_control
            model.model.layers[i].self_attn.sink_control = sink_control
            model.model.layers[i].self_attn.image_sink_control = image_sink_control
            # model.model.layers[i].self_attn.current_input_ids = model.model.current_input_ids



def adjust_attention_weights(attn_weights, current_input_ids, token_ids_to_control, image_sink_control=False, img_start_idx=None, img_end_idx=None):
    num_heads = attn_weights.size(1)
    num_tokens_j = attn_weights.size(2)
    num_tokens_k = attn_weights.size(3)
    device = attn_weights.device
    
    # Precompute average attention and variance for each token across all heads and tokens j
   
    avg_attn = attn_weights.mean(dim=-1, keepdim=True)
    var_attn = torch.var(attn_weights, dim=-1, unbiased=False, keepdim=True)
    
    # Mask to identify controlled tokens in the input IDs
   
    control_mask = torch.isin(current_input_ids, torch.tensor(token_ids_to_control, device=device))
    
    
    # Adjust attention for each head using batch operations
    for i in range(num_heads):
        for j in range(num_tokens_j):
            # Get average attention for each token j
            avg_attention_j = avg_attn[:, i, j, :].expand_as(attn_weights[:, i, j, :])
            
            # Find where attention exceeds threshold for controlled tokens and adjust
            excess_mask = (attn_weights[:, i, j, :] > 5 * avg_attention_j) & control_mask
            attn_weights[:, i, j, :][excess_mask] = avg_attention_j[excess_mask]
            
            # Normalize attention weights for each j after modification
            attn_weights[:, i, j, :] /= attn_weights[:, i, j, :].sum(dim=-1, keepdim=True)
        
        # Image token control adjustments
        if image_sink_control and num_tokens_j != num_tokens_k:
            # =================================================
            # Calculate average attention for image tokens
            image_avg_attn = attn_weights[:, i, :, img_start_idx:img_end_idx].mean(dim=-1, keepdim=True)
            
            # Identify outlier tokens
            image_excess_mask = attn_weights[:, i, :, img_start_idx:img_end_idx] > 10 * image_avg_attn
            # print(f'image excess mask shape: {image_excess_mask.shape}')
            # true_indices = [index+13 for index, value in enumerate(image_excess_mask[0][0]) if value]
            # print(f'Outlier image tokens: {true_indices}')
            
            # Calculate excess attention for redistribution
            excess_values = (attn_weights[:, i, :, img_start_idx:img_end_idx] - image_avg_attn) * image_excess_mask
            total_excess = excess_values.sum(dim=-1, keepdim=True)
            
            # Set outlier tokens to the average attention value
            image_avg_attn = image_avg_attn.expand_as(attn_weights[:, i, :, img_start_idx:img_end_idx])
            attn_weights[:, i, :, img_start_idx:img_end_idx][image_excess_mask] = image_avg_attn[image_excess_mask]
            
            # Redistribute the total excess to non-outlier tokens equally
            redistribution = total_excess / (~image_excess_mask).sum(dim=-1, keepdim=True)
            attn_weights[:, i, :, img_start_idx:img_end_idx][~image_excess_mask] += redistribution.squeeze(-1).squeeze(0)
            
            # Normalize the attention weights to ensure they sum to 1
            attn_weights[:, i, :, img_start_idx:img_end_idx] /= attn_weights[:, i, :, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)
            attn_weights[:, i, :, :] /= attn_weights[:, i, :, :].sum(dim=-1, keepdim=True)
            # =================================================
            

            # image_avg_attn = attn_weights[:, i, :, img_start_idx:img_end_idx].mean(dim=-1, keepdim=True)
            # image_excess_mask = attn_weights[:, i, :, img_start_idx:img_end_idx] > 100 * image_avg_attn
            
            # excess_values = attn_weights[:, i, :, img_start_idx:img_end_idx] - image_avg_attn
            # excess_values[~image_excess_mask] = 0  # Set non-outlier differences to zero
            # image_avg_attn = image_avg_attn.expand_as(attn_weights[:, i, :, img_start_idx:img_end_idx])
            # attn_weights[:, i, :, img_start_idx:img_end_idx][image_excess_mask] = image_avg_attn[image_excess_mask]

            # # Calculate remaining non-outlier attention weights for redistribution
            # non_outlier_mask = ~image_excess_mask
            # non_outlier_attn = attn_weights[:, i, :, img_start_idx:img_end_idx].clone()
            # non_outlier_attn[image_excess_mask] = 0  # Set outliers to zero in non-outlier attention map
            
            # # Normalize non-outlier values
            # non_outlier_sum = non_outlier_attn.sum(dim=-1, keepdim=True)
            # normalized_non_outliers = non_outlier_attn / non_outlier_sum  # Proportion for redistribution
            
            # # Redistribute excess values
            # redistribution = (excess_values.sum(dim=-1, keepdim=True) * normalized_non_outliers)
            # attn_weights[:, i, :, img_start_idx:img_end_idx] = non_outlier_attn + redistribution
            
            # # Normalize image section of attention weights
            # attn_weights[:, i, :, img_start_idx:img_end_idx] /= attn_weights[:, i, :, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)

    return attn_weights
        
        # # Image token control adjustments if specified
        # if image_sink_control and attn_weights.size(2) != attn_weights.size(3):
        #     image_avg_attn = attn_weights[:, i, :, img_start_idx:img_end_idx].mean(dim=-1, keepdim=True)
           
        #     image_avg_attn = image_avg_attn.expand_as(attn_weights[:, i, :, img_start_idx:img_end_idx])
            
        #     # Apply to all image tokens
        #     image_excess_mask = (attn_weights[:, i, :, img_start_idx:img_end_idx] > 100 * image_avg_attn)
        #     attn_weights[:, i, :, img_start_idx:img_end_idx][image_excess_mask] = image_avg_attn[image_excess_mask]
            
        #     # Normalize image section of attention weights
        #     attn_weights[:, i, :, img_start_idx:img_end_idx] /= attn_weights[:, i, :, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)
            
            # # Handle zero-attention case in image tokens
            # zero_mask = (attn_weights[:, i, :, img_start_idx:img_end_idx] == 0)
            # attn_weights[:, i, :, img_start_idx:img_end_idx][zero_mask] = 0.01
            # attn_weights[:, i, :, img_start_idx:img_end_idx] /= attn_weights[:, i, :, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)

    # return attn_weights
