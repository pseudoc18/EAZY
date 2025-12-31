import json
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
import inflect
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

from Projects.LVLM_hallucination.pope_loader import POPEDataSet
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

from utils.tool import *
from torchvision.utils import save_image

import matplotlib as mpl
import seaborn



MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml", 
    "llava-1.5": "eval_configs/llava-1.5_eval.yaml",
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
    "llava-1.5": "USER: <ImageHere> <question> ASSISTANT:"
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
parser.add_argument("--data_path", type=str, default="/common/home/lc1279/Projects/data/COCO/val2017/", help="data path")
parser.add_argument("--batch_size", type=int, help="batch size")
parser.add_argument("--num_workers", type=int, default=2, help="num workers")
args = parser.parse_known_args()[0]


args.model = "llava-1.5"
# args.model = "instructblip"
# args.model = "minigpt4"
# args.model = "shikra"
args.gpu_id = "3"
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
print(vis_processors["eval"].transform)
print("Done!")

mean = (0.48145466, 0.4578275, 0.40821073)
std = (0.26862954, 0.26130258, 0.27577711)
norm = transforms.Normalize(mean, std)

# load the detection result
detection_path = "/common/home/lc1279/Projects/hallucination/OPERA/log/annotation/object_hallucination_dataset_v1.json"
data_path = "/common/home/lc1279/Projects/data/COCO/val2014/"
with open(detection_path, "r") as f:
    detection_result = json.load(f)

key_list = list(detection_result.keys())
print(len(key_list))

top_k_list = [1,3,5,8,10]

# oberserve the image and text


for top_k in top_k_list:
    total_hall_objects = 0
    total_images = len(key_list)
    hall_objects_list = []
    object_hall_after_zero_out = 0
    clean_image = 0
    mitigated_image = 0

    persist_object_list = []
    persist_image_list = []

    for i in range(len(key_list)):
        print("index: ", i)
        print(f"id:{key_list[i]}")
        object_hall_after_zero_out_ = 0
        # zero_out_list_ = detection_result[key_list[i]]["att_token_list"]
        object_hall_list = detection_result[key_list[i]]["hall_objects"]
        hall_objects_list += object_hall_list
        total_hall_objects += len(object_hall_list)
        
        
        image_url = detection_result[key_list[i]]["image_url"]
        image_file_name = image_url.split("/")[-1]
        image_path = os.path.join(data_path, image_file_name)
        raw_image = Image.open(image_path)
        # plt.imshow(raw_image)
        # plt.show()
        raw_image = raw_image.convert("RGB")
        image = vis_processors["eval"](raw_image).unsqueeze(0) # (1, 3, 336, 336)
        image = image.to(device)

        # qu = "Please describe this image in detail. This is the abract meaning representation of the image: " + amr_s
        qu = "Please describe this image in detail."

        template = INSTRUCTION_TEMPLATE[args.model]
        qu = template.replace("<question>", qu)
        
        
        # inital response
    
        with torch.inference_mode():
            with torch.no_grad():
                out_, att_, key_pos_, output_ids_, input_ids_ = model.generate(
                    {"image": norm(image), "prompt":qu}, 
                    use_nucleus_sampling=False, 
                    num_beams=1,
                    max_new_tokens=512,
                    output_attentions=True,
                    output_scores=True,
                    return_dict_in_generate=True,
                    return_dict=True,
                    zero_out_list=None
                )
                
        hall_token_indexes = []  
        for hall_object in object_hall_list:
            # hall_token_indexes_ = find_token_indexes(detection_result[key_list[i]]["output"], hall_object, model.llama_tokenizer)
            hall_token_indexes_ = find_token_indexes(out_[0], hall_object, model.llama_tokenizer)
            
            hall_token_indexes.extend(hall_token_indexes_)

        att_token_list = []
        layer_att = get_layer_attention(att_, layer_idx=14)
        for i, hall_token in enumerate(hall_token_indexes):
            # att_value_list = get_topk_img_token_indices(layer_att, hall_token, top_k, return_values=True)
            # if i == 0:
            #     heap = MaxHeap(input_list=att_value_list[1])
            # else:
            #     heap.update(att_value_list[1])
            att_token_list.extend(get_topk_img_token_indices(layer_att, hall_token, top_k, return_values=False))

        zero_out_list = list(set(att_token_list))
      

        # print(att_token_list)
        # print(heap.get_top_k(top_k))
                
        # zero out response
        with torch.inference_mode():
            with torch.no_grad():
                out, att, key_pos, output_ids, input_ids = model.generate(
                    {"image": norm(image), "prompt":qu}, 
                    use_nucleus_sampling=False, 
                    num_beams=1,
                    max_new_tokens=512,
                    output_attentions=True,
                    output_scores=True,
                    return_dict_in_generate=True,
                    return_dict=True,
                    zero_out_list=zero_out_list
                )
                
        zero_out_output = out[0]

        original_output = detection_result[key_list[i]]["output"]
        
        for object in object_hall_list:
            if object not in zero_out_output:
                object_hall_after_zero_out_ += 1
            else:
                print('unwashed object:', object)
                persist_object_list.append(object)

        if object_hall_after_zero_out_ == len(object_hall_list):
            clean_image += 1
        
        if object_hall_after_zero_out_ <= len(object_hall_list) and object_hall_after_zero_out_ > 0:
            mitigated_image += 1   
        
        if object_hall_after_zero_out_ == 0:
            persist_image_list.append(key_list[i])
            
        object_hall_after_zero_out += object_hall_after_zero_out_
        
    mitigated_image_ratio = mitigated_image / total_images
    print("Top k: ", top_k)
    print("Ratio of mitigated images: ", mitigated_image_ratio)
    print("Ratio of clean images: ", clean_image / total_images)
    print("Ratio of clean objects: ", (object_hall_after_zero_out) / total_hall_objects)
    print("=====================================")