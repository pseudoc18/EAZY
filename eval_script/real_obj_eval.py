'''
This is the script to check how zero-out will impact the real objects in the images.
Dataset: Hall-COCO
'''


import json
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
import inflect
import argparse
import os
import random
import inflect
import json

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
parser.add_argument("--data_path", type=str, default="/common/users/lc1279/Projects/data/COCO/val2017/", help="data path")
parser.add_argument("--batch_size", type=int, help="batch size")
parser.add_argument("--num_workers", type=int, default=2, help="num workers")
args = parser.parse_known_args()[0]


args.model = "llava-1.5"
# args.model = "instructblip"
# args.model = "minigpt4"
# args.model = "shikra"
args.gpu_id = "2"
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

id2annotation_path = "/common/users/lc1279/Projects/hallucination/OPERA/dataset/id2annotations_val2014.json"
with open(id2annotation_path, "r") as f:
    id2annotation = json.load(f)
p = inflect.engine()


data_path = "/common/users/lc1279/Projects/data/COCO/val2014/"

counter = 0
woCategory_list = []
final_output = []
total_object_num = 0
removed_object_num = 0

total_images_count = 0
safe_images_count = 0

problematic_image_ids = []

top_k_list = [1,3,5,8,10]

randomly_selected_image_ids = random.sample(list(id2annotation.keys()), 500)

# for k,v in id2annotation.items():
for top_k in top_k_list:
    for k in randomly_selected_image_ids:
        v = id2annotation[k]

        if 'category_ids' not in v or v["category_ids"] == []:
            
            continue

        counter += 1
        removed_counter = 0
        
        image_url = v["coco_url"]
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
                    zero_out_list=None
                )
        # print("Original output:")
        # print(out[0])
        layer_att = get_layer_attention(att, layer_idx=14)
        
        
        object_list = list(set(v['category_ids']))
        for object in object_list:
            total_object_num += 1
            token_indexes = find_token_indexes(out[0], object, model.llama_tokenizer)
            
            if object not in out[0]:
                continue
            
        
            zero_out_tokens = []
            for token in token_indexes:
                zero_out_tokens.extend(get_topk_img_token_indices(layer_att, token, top_k, return_values=False))
                
            zero_out_tokens = list(set(zero_out_tokens))
                
            with torch.inference_mode():
                with torch.no_grad():
                    out_, att_, key_pos_, output_id_, input_ids_ = model.generate(
                        {"image": norm(image), "prompt":qu}, 
                        use_nucleus_sampling=False, 
                        num_beams=1,
                        max_new_tokens=512,
                        output_attentions=True,
                        output_scores=True,
                        return_dict_in_generate=True,
                        return_dict=True,
                        zero_out_list=zero_out_tokens
                    )
            zero_out_tokens = []
            
            if object not in out_[0] and  p.plural(object) not in out_[0]:
                removed_object_num += 1
                removed_counter += 1
                if k not in problematic_image_ids:
                    problematic_image_ids.append(k)
                print("removed object: ", object)
                print(image_url)
                
            print(f"topk:{top_k} - removed object number:{removed_object_num}, total_object_num:{total_object_num}")
            print(f"topk:{top_k} - problematic image number:{len(set(problematic_image_ids))}")
            
            
    # if counter == 100:
    #     break


    result = f"topk:{top_k} - removed object ratio: {removed_object_num / total_object_num}"
    final_output.append(result)
    # print(len(set(problematic_image_ids)))

for result in final_output:
    print(result)
    print("\n")