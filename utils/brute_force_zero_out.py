# from chair_detector import CHAIR_detector
from utils.tool import *


def Image_ZeroOut(image, patch_size=14, zero_out_list=None):

    # Define patch size and number of patches
    patch_size = 14  # For ViT-L/14
    num_patches_per_dim = image.shape[-1] // patch_size  # 336 // 14 = 24
    num_patches = num_patches_per_dim ** 2  # 24 * 24 = 576

    # Reshape into patches
    patches = image.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, patch_size, patch_size)  # Shape: [num_patches, 3, 14, 14]

    # Apply masking
    for idx in zero_out_list:
        if 0 <= idx < num_patches:
            patches[idx] = 0  # Zero out the selected patches

    # Reshape patches back to image
    patches = patches.reshape(1, num_patches_per_dim, num_patches_per_dim, 3, patch_size, patch_size)
    patches = patches.permute(0, 3, 1, 4, 2, 5).reshape(1, 3, image.shape[2], image.shape[3])

    # Update the pixel values with masked patches
    return patches

def get_zero_out_list_from_object(object_list, initial_response, tokenizer, attention_scores, k=5, object_layer=None, model_name="llava-1.5"):
    obj2zero_out = dict()
    
    if object_layer == None:
        if model_name == "llava-1.5":
            object_layer = 14 # 14
        elif model_name == "llava-next":
            object_layer = 14 
        elif model_name == 'shikra':
            object_layer = 18 # 23，24
        else:
            object_layer = 14
    
    for object in object_list:

        hall_token_index = find_token_indexes(initial_response, object, tokenizer, model_name=model_name)

        zero_out_list = []
        layer_att = get_layer_attention(attention_scores, layer_idx=object_layer)
        for hall_token in hall_token_index:
            zero_out_list.extend(get_topk_img_token_indices(layer_att, hall_token, k, model_name=model_name, return_values=False))

        zero_out_list = list(set(zero_out_list))
        obj2zero_out[object] = zero_out_list
        
    return obj2zero_out
        
    