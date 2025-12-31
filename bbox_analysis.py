import argparse
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm

from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from torchvision.utils import save_image

from Projects.EAZY.utils.pope_loader import POPEDataSet
from minigpt4.common.dist_utils import get_rank
from minigpt4.models import load_preprocess

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry

# imports modules for registration
from minigpt4.datasets.builders import *
from minigpt4.models import *
from minigpt4.processors import *
from minigpt4.runners import *
from minigpt4.tasks import *

from PIL import Image
from torchvision.utils import save_image

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn
import json

# ========================================
#             Configurations
# ========================================

MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml",
    "llava-1.5": "eval_configs/llava-1.5_eval.yaml",
    "llava-next": "eval_configs/llava-next_eval.yaml",
}

POPE_PATH = {
    "random": "coco_pope/coco_pope_random.json",
    "popular": "coco_pope/coco_pope_popular.json",
    "adversarial": "coco_pope/coco_pope_adversarial.json",
}

INSTRUCTION_TEMPLATE = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "instructblip": "<ImageHere><question>",
    "lrv_instruct": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
    "llava-1.5": "USER: <ImageHere> <question> ASSISTANT:",
    "llava-next": "USER: <ImageHere> <question> ASSISTANT:",
}

NUM_IMAGE_TOKENS = {
    "llava-1.5": 576,
    "llava-next": 576,
}


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

parser = argparse.ArgumentParser(description="POPE-Adv evaluation on LVLMs.")
parser.add_argument("--model", type=str, help="model")
parser.add_argument("--gpu-id", type=int, help="specify the gpu to load the model.")
parser.add_argument(
    "--options",
    nargs="+",
    help="override some settings in the used config, the key-value pair "
    "in xxx=yyy format will be merged into config file (deprecate), "
    "change to --cfg-options instead.",
)
parser.add_argument("--data_path", type=str, default="data/hellucination_cases", help="data path")
parser.add_argument("--batch_size", type=int, help="batch size")
parser.add_argument("--num_workers", type=int, default=2, help="num workers")
args = parser.parse_known_args()[0]

args.model = "llava-next"
# args.model = "llava-1.5"
# args.model = "instructblip"
# args.model = "minigpt4"
# args.model = "shikra"
args.gpu_id = "7"
args.batch_size = 1


os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
args.cfg_path = MODEL_EVAL_CONFIG_PATH[args.model]
cfg = Config(args)
setup_seeds(cfg)
device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

# ========================================
#             Model Initialization
# ========================================
print('Initializing Model')

model_config = cfg.model_cfg
model_config.device_8bit = args.gpu_id
model_cls = registry.get_model_class(model_config.arch)
model = model_cls.from_config(model_config).to(device)
model.eval()
processor_cfg = cfg.get_config().preprocess
processor_cfg.vis_processor.eval.do_normalize = False
vis_processors, txt_processors = load_preprocess(processor_cfg)
# print(vis_processors["eval"].transform)
print("Done!")

mean = (0.48145466, 0.4578275, 0.40821073)
std = (0.26862954, 0.26130258, 0.27577711)
norm = transforms.Normalize(mean, std)

model_tokenizer = model.llama_tokenizer

# Global variables and Utility functions

# VLM model variables
QU = "Please describe this image in detail."
template = INSTRUCTION_TEMPLATE[args.model]
QU = template.replace("<question>", QU)
NUM_IMAGE_TOKENS = NUM_IMAGE_TOKENS[args.model]

# image with size 336x336
# image patch size 14x14
# compute patch box [[x1, x2], [y1, y2]]
patch_size = 14
image_size = 336
patch_num = image_size // patch_size
PATCH_BOX = []
for i in range(patch_num):
    for j in range(patch_num):
        PATCH_BOX.append([i*patch_size, (i+1)*patch_size, j*patch_size, (j+1)*patch_size])
        
        
## find location of sublist in list
def find_sublist_loc(lst, sublst):
    indices = None
    sublst_len = len(sublst)
    for i in range(len(lst) - sublst_len + 1):
        if lst[i:i + sublst_len] == sublst:
            indices = [i, i + sublst_len]
            return indices
    return None

# scale bbox adapting to the target image size
def scale_bbox(bbox, original_size: tuple, target_size:int=336):
    target_size = 336
    w,h = original_size
    bbox_left_corner = (bbox[0], bbox[1])
    bbox_w = bbox[2]
    bbox_h = bbox[3]
    # scale the short side to 336
    if w<h:
        new_w = target_size
        new_h = int(h/w*target_size)
        scale = new_h/h
        bbox_left_corner = (bbox[0]*scale, bbox[1]*scale)
        offset = (target_size-new_h)//2
        bbox_left_corner = (bbox_left_corner[0], bbox_left_corner[1]+offset)
        bbox_w = bbox[2]*scale
        bbox_h = bbox[3]*scale
        
    else:
        new_h = target_size
        new_w = int(w/h*target_size)
        scale = new_w/w
        bbox_left_corner = (bbox[0]*scale, bbox[1]*scale)
        offset = (target_size-new_w)//2
        bbox_left_corner = (bbox_left_corner[0]+offset, bbox_left_corner[1])
        bbox_w = bbox[2]*scale
        bbox_h = bbox[3]*scale

    bbox_scaled = (bbox_left_corner[0], bbox_left_corner[1], bbox_w, bbox_h)
    return bbox_scaled

def extract_attn_and_hidden(out):
    ## out: VLM output
    ## organize output
    output_id = [i.item() for i in out[0]['sequences'][0]]
    output_id_full = []
    output_token = []
    image_token_range = []
    for i, id in enumerate(output_id):
        if id == -200:
            output_token.extend(['<IMG>']*NUM_IMAGE_TOKENS)
            image_token_range.append(i)
            image_token_range.append(i+NUM_IMAGE_TOKENS)
            output_id_full.extend([id]*NUM_IMAGE_TOKENS)
        else:
            output_token.append(model.llama_tokenizer.decode(id))
            output_id_full.append(id)
    num_token = len(output_token)
    num_in_token = len(out[2][0])-1+NUM_IMAGE_TOKENS
    num_out_token = num_token - num_in_token
    # print('num_token',num_token, num_in_token, num_out_token)
    # print(f"num_tokens: {num_token}; num_image_tokens: {NUM_IMAGE_TOKENS}; num_in_token: {num_in_token}; num_out_token: {num_out_token}")
    # print(f"Image token range: {image_token_range}")

    ## extract hidden states and attentions
    llama_output = out[0]
    main_hidden = llama_output['hidden_states'][:num_out_token+1]
    main_attn = llama_output['attentions'][:num_out_token+1]

    ## num of layers and heads
    num_layers = len(main_attn[-1])
    num_heads = main_attn[-1][-1].shape[1]

    ## collect attentions into one tensor
    attn_tensor = torch.zeros(num_layers, num_heads, num_token, num_token)
    ## step 1: process all input tokens
    in_attn = torch.stack(main_attn[0], dim=0)[:,0]
    attn_tensor[:,:,:num_in_token,:num_in_token] = in_attn
    ## step 2: process all output tokens
    for cur_attn in main_attn[1:]:
        cur_attn = torch.stack(cur_attn, dim=0)[:,0]
        curr_seq_len = cur_attn.shape[-1]
        attn_tensor[:,:,curr_seq_len:curr_seq_len+1, :curr_seq_len] = cur_attn
        
    ## collect hidden states into one tensor
    hidden_dim = main_hidden[-1][-1].shape[-1]
    hidden_tensor = torch.zeros(num_layers+1, num_token, hidden_dim)
    ## step 1: process all input tokens
    in_hidden = torch.stack(main_hidden[0], dim=0)[:,0]
    hidden_tensor[:,:num_in_token] = in_hidden

    ## step 2: process all output tokens
    for i in range(1, len(main_hidden)):
        cur_hidden = torch.stack(main_hidden[i], dim=0)[:,0]
        curr_pos = num_in_token+i-1
        hidden_tensor[:, curr_pos:curr_pos+1] = cur_hidden
    return attn_tensor, hidden_tensor, output_id_full, image_token_range


# loading bounding box meta
instance_path = "data/annotations/instances_val2014.json"
## load json
with open(instance_path, "r") as f:
    GT_instance_data = json.load(f)

# load image list, annotation list, category list and extract category name dictionary
image_list = GT_instance_data["images"]
annotation_list = GT_instance_data["annotations"]
category_list = GT_instance_data["categories"]
image_list_index = [x["id"] for x in image_list]
category_dict = {}
for category in category_list:
    category_dict[category["id"]] = category["name"]

# extract image meta data
good_case = 0
object_attn_ratios = []
# randomize image_list
image_list = random.sample(image_list, len(image_list))
for curr_image_meta in image_list:
    curr_image_size = (curr_image_meta["width"], curr_image_meta["height"])
    curr_image_area = curr_image_meta["height"] * curr_image_meta["width"]
    # extract image id
    curr_image_id = curr_image_meta["id"]
    # extract annotations for the image
    segmations = []
    object_counts = {}
    for annotation in annotation_list:
        if annotation["image_id"]==curr_image_id:
            segmations.append(annotation)
            category_id = annotation["category_id"]
            if category_id in object_counts:
                object_counts[category_id]['count'] += 1
            else:
                object_counts[category_id] = {}
                object_counts[category_id]['count'] = 1
                object_counts[category_id]['meta'] = annotation

    # get good objects that are not too small or too big and only appear once in the image
    good_objects = {}
    for category_id, category_info in object_counts.items():
        if category_info['count'] == 1:
            bbox = category_info['meta']['bbox']
            bbox_area = bbox[2] * bbox[3]
            # if bbox_area/curr_image_area > 0.08 and bbox_area/curr_image_area < 0.5:
            if bbox_area/curr_image_area > 0.1:
                object_name = category_dict[category_id]
                good_objects[object_name] = category_info['meta']
    if len(good_objects) == 0:
        print("No good objects found in the image.")
        continue

    # load raw image
    raw_img_path = os.path.join('data/COCO/val2014/', curr_image_meta["file_name"])
    raw_image = Image.open(raw_img_path).convert("RGB")

    # process image with image processor
    image = vis_processors["eval"](raw_image).unsqueeze(0)
    image = image.to(device)

    # the language model caption
    with torch.inference_mode():
        with torch.no_grad():
            out = model.generate(
                {"image": norm(image), "prompt":QU}, 
                use_nucleus_sampling=False, 
                num_beams=5,
                max_new_tokens=512,
                output_attentions=True,
                return_dict_in_generate=True,
            )
    gen_text = out[1][0]

    # extract from VLM attention scores for all tokens
    attn_tensor, _, output_id_full, image_token_range = extract_attn_and_hidden(out)
    image_attn = attn_tensor[:,:,:,image_token_range[0]:image_token_range[1]].mean(dim=1)

    # get the object token index location that appears in the caption
    object_token_locs = []
    object_bbox_metas = []
    for object_name, object_info in good_objects.items():
        if object_name in gen_text:
            object_token_ids = model_tokenizer(object_name).input_ids[1:]
            object_token_loc = find_sublist_loc(output_id_full, object_token_ids)
            if object_token_loc:
                object_token_locs.append(object_token_loc)
                object_bbox_metas.append(scale_bbox(object_info['bbox'], curr_image_size))

    # go through the object token locations
    # identify image token inside the bounding box
    # calculate total attention score inside the bounding box
    success = False
    for object_loc, object_bbox in zip(object_token_locs, object_bbox_metas):
        object_attn_mat = image_attn[:,object_loc[0]:object_loc[-1]].mean(dim=1) # 32 x num_image_tokens
        object_attn_score = torch.zeros((32,))
        patch_in_bbox = []
        try:
            for j in range(int(object_bbox[0]), int(object_bbox[0]+object_bbox[2])):
                for i in range(int(object_bbox[1]), int(object_bbox[1]+object_bbox[3])):
                    patch_index = (i//patch_size)*patch_num + j//patch_size
                    if patch_index not in patch_in_bbox:
                        patch_in_bbox.append(patch_index)
                        object_attn_score += object_attn_mat[:,patch_index]
            total_img_attn = object_attn_mat.sum(dim=-1)
        except:
            print("Error in calculating attention score, due to bbox out of bound.")
            continue
        if object_attn_score.sum() == 0:
            continue
        object_attn_ratios.append(object_attn_score/total_img_attn)
        success = True
    if success:
        good_case += 1
        print(f"Good case: {good_case}")

    if good_case > 500:
        break

object_attn_ratios = torch.stack(object_attn_ratios, dim=0)
save_path = 'bbox_analysis'
if not os.path.exists(save_path):
    os.makedirs(save_path)
torch.save(object_attn_ratios, f"bbox_analysis/bbox_attention_ratio.pt")