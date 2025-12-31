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

import time
from itertools import chain
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn
import json
from utils.tool import *
from utils.chair_detector import *
from utils.brute_force_zero_out import *

MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml", 
    "llava-1.5": "eval_configs/llava-1.5_eval.yaml",
    "llava-next": "eval_configs/llava-next_eval.yaml",
    "llava-1.5_13b": "eval_configs/llava-1.5_13b_eval.yaml",
}


INSTRUCTION_TEMPLATE = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "instructblip": "<ImageHere><question>",
    "lrv_instruct": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
    "llava-1.5": "USER: <ImageHere> <question> ASSISTANT:",
    "llava-1.5_13b": "USER: <ImageHere> <question> ASSISTANT:",
    "llava-next": "USER: <ImageHere> <question> ASSISTANT:",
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
parser.add_argument("--data_path", type=str, default="/path/to/COCO/val2014/", help="data path")
parser.add_argument("--batch_size", type=int, default=10, help="batch size")
parser.add_argument("--num_workers", type=int, default=2, help="num workers")
parser.add_argument("--k", type=int, default=5, help="topk")
parser.add_argument("--att_layer", type=str, help="att layer indexes")


parser.add_argument("--beam", type=int)
parser.add_argument("--sample", action='store_true')
parser.add_argument("--scale_factor", type=float, default=50)
parser.add_argument("--threshold", type=int, default=15)
parser.add_argument("--num_attn_candidates", type=int, default=5)
parser.add_argument("--penalty_weights", type=float, default=1.0)
args = parser.parse_known_args()[0]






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


img_files = os.listdir(args.data_path)
random.shuffle(img_files)

# with open(args.data_path + '../annotations/instances_val2014.json', 'r') as f:
with open('/path/to/COCO/annotations/instances_val2014.json', 'r') as f:

    lines = f.readlines()
coco_anns = json.loads(lines[0])

img_dict = {}

categories = coco_anns["categories"]
category_names = [c["name"] for c in categories]
category_dict = {int(c["id"]): c["name"] for c in categories}

for img_info in coco_anns["images"]:
    img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

for ann_info in coco_anns["annotations"]:
    img_dict[ann_info["image_id"]]["anns"].append(
        category_dict[ann_info["category_id"]]
    )


# base_dir  = "./log/chair_eval_results/" + "llava-next"
base_dir  = "./log/chair_eval_results/" + args.model + "/layer_ablation/"

if not os.path.exists(base_dir):
    os.mkdir(base_dir)

# print(f'OPERA decoding: {args.opera}')
chair_detector = CHAIR_detector()
tokenizer = model.llama_tokenizer

start_time = time.time()

if args.att_layer.isdigit():
    layer_idx = int(args.att_layer)
else:
    layer_idx = [i for i in range(14,25)]

print(f"layer_idx: {layer_idx}")


for img_id in tqdm(range(len(img_files))):
    if img_id == 500:
        break
    img_file = img_files[img_id]
    img_id = int(img_file.split(".jpg")[0][-6:])
    img_info = img_dict[img_id]
    assert img_info["name"] == img_file
    img_anns = set(img_info["anns"])
    img_save = {}
    img_save["image_id"] = img_id

    image_path = args.data_path + img_file
    raw_image = Image.open(image_path).convert("RGB")
    image = vis_processors["eval"](raw_image).unsqueeze(0)
    image = image.to(device)
    
    qu = "Please describe this image in detail."
    template = INSTRUCTION_TEMPLATE[args.model]
    qu = template.replace("<question>", qu)
    
    with torch.inference_mode():
        with torch.no_grad():
            if args.model == "shikra":
                initial_response, att, key_pos = model.generate(
                {"image": image, "prompt":qu}, 
                use_nucleus_sampling=args.sample,
                do_sample=False, 
                num_beams=args.beam,
                max_new_tokens=512,
                output_attentions=True,
                opera_decoding=False,
                return_dict_in_generate=True,
                zero_out_list=None
                )
                
            else:
                initial_response, att, key_pos, output_ids, input_ids = model.generate(
                    {"image": image, "prompt":qu}, 
                    use_nucleus_sampling=args.sample,
                    do_sample=False, 
                    num_beams=args.beam,
                    max_new_tokens=512,
                    output_attentions=True,
                    opera_decoding=False,
                    return_dict_in_generate=True,
                    zero_out_list=None
                    )
    _, object_list, _, _ = chair_detector.caption_to_words(initial_response[0])
    object_list = list(set(object_list))
    obj2zero_out = get_zero_out_list_from_object(object_list, initial_response, tokenizer, att, k=args.k, model_name=args.model, object_layer=layer_idx)
    
    one_pass_zero_out_list = list(chain(*obj2zero_out.values()))
    
    with torch.inference_mode():
        with torch.no_grad():
            if args.model == "shikra":
                response_, _, _= model.generate(
                {"image": image, "prompt":qu}, 
                use_nucleus_sampling=args.sample,
                do_sample=False, 
                num_beams=args.beam,
                max_new_tokens=512,
                output_attentions=True,
                opera_decoding=False,
                return_dict_in_generate=True,
                zero_out_list=one_pass_zero_out_list
            )
            else:
                response_, _, _, _, _= model.generate(
                    {"image": image, "prompt":qu}, 
                    use_nucleus_sampling=args.sample,
                    do_sample=False, 
                    num_beams=args.beam,
                    max_new_tokens=512,
                    output_attentions=True,
                    opera_decoding=False,
                    return_dict_in_generate=True,
                    zero_out_list=one_pass_zero_out_list
                )
                
    zero_out_list_final = []
    for object,zero_out_list in obj2zero_out.items():

        if object not in response_[0]:
            zero_out_list_final.extend(zero_out_list)
        
    zero_out_list_final = list(set(zero_out_list_final))
    with torch.inference_mode():
        with torch.no_grad():
            
            if args.model == "shikra":
                out, att, key_pos = model.generate(
                {"image": image, "prompt":qu}, 
                use_nucleus_sampling=args.sample,
                do_sample=False, 
                num_beams=args.beam,
                max_new_tokens=512,
                output_attentions=True,
                opera_decoding=False,
                return_dict_in_generate=True,
                zero_out_list=zero_out_list_final
            )
            else:
            
                out, att, key_pos, output_ids, input_ids = model.generate(
                    {"image": image, "prompt":qu}, 
                    use_nucleus_sampling=args.sample,
                    do_sample=False, 
                    num_beams=args.beam,
                    max_new_tokens=512,
                    output_attentions=True,
                    opera_decoding=False,
                    return_dict_in_generate=True,
                    zero_out_list=zero_out_list_final
                )
        
            
    img_save["caption"] = out[0]

    # dump metric file
    with open(os.path.join(base_dir, 'EAZY_onepass_Top{}_numBeam{}_layer{}.jsonl'.format(args.k, args.beam, args.att_layer)), "a") as f:
        json.dump(img_save, f)
        f.write('\n')
    


end_time = time.time()

average_time = (end_time - start_time) / 500

print(f'Average time per image: {average_time}')