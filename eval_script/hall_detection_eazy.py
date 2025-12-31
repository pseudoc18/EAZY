import json
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
from collections import Counter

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
    "llava-next": "USER: <ImageHere> <question> ASSISTANT:"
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
parser.add_argument("--data_path", type=str, default="/common/users/lc1279/data/COCO/val2014/", help="data path")
parser.add_argument("--batch_size", type=int, help="batch size")
parser.add_argument("--num_workers", type=int, default=2, help="num workers")
args = parser.parse_known_args()[0]


# args.model = "llava-1.5"
# args.model = "llava-next"
# args.model = "instructblip"
# args.model = "minigpt4"
# args.model = "shikra"
# args.gpu_id = "2"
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

print(f"model: {args.model}") 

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

model_norm = model.llama_model.model.norm
model_lm_head = model.llama_model.lm_head
model_tokenizer = model.llama_tokenizer


# load the detection result
detection_path = "/common/users/lc1279/Projects/LVLM_hallucination/dataset/hall_coco_llava-1.5.json"
data_path = "/common/users/lc1279/data/COCO/val2014/"
with open(detection_path, "r") as f:
    detection_result = json.load(f)

key_list = list(detection_result.keys())

print(len(key_list))

id2annotation_path = "/common/users/lc1279/Projects/LVLM_hallucination/dataset/id2annotations_val2014.json"
with open(id2annotation_path, "r") as f:
    id2annotation = json.load(f)
    
    
# EAZY detection
from utils.chair_detector import CHAIR_detector
from utils.tool import find_token_indexes, get_tokens
from utils.brute_force_zero_out import get_zero_out_list_from_object
import copy
# detection parameters
prob_threshold = 0.1
chair_detector = CHAIR_detector()
correct_detect_counter = 0

TP = 0
FP = 0
TN = 0
FN = 0

# oberserve the image and text
total_hall_objects = 0 # total number of object hallucinations
total_images = len(key_list) # total number of images
hall_objects_list = [] # list of object hallucinations
object_hall_after_zero_out = 0 # number of object hallucinations after zeroing out
clean_image = 0 # number of images w/o object hallucinations after zeroing out
mitigated_image = 0 # number of image with less object hallucinations after zeroing out

persist_object_list = [] # list of object hallucinations that persist after zeroing out
persist_image_list = [] # list of images that have no object hallucinations after zeroing out

y_true = []
y_pred = []

for i in range(len(key_list)):
    
    if i == 10:
        break
    print("index: ", i)
    object_hall_after_zero_out_ = 0
    image_id = detection_result[key_list[i]]["image_id"]
    
    
    if image_id not in id2annotation or 'category_ids' not in id2annotation[image_id]:
        continue
    # precomputed
    zero_out_list_ = detection_result[key_list[i]]["att_token_list"]
    object_hall_list = detection_result[key_list[i]]["hall_objects"]
    original_output = detection_result[key_list[i]]["output"]
    
    print("Annotated hallucinated objects:", object_hall_list)
    
    
    annotated_objects = list(set(id2annotation[image_id]['category_ids']))
    print("Annotated objects:", annotated_objects)
    
    # hall_objects_list += object_hall_list
    # total_hall_objects += len(object_hall_list)
    
    # image load and processing
    image_url = detection_result[key_list[i]]["image_url"]
    print("image_url:", image_url)
    image_file_name = image_url.split("/")[-1]
    image_path = os.path.join(data_path, image_file_name)
    raw_image = Image.open(image_path)
    # plt.imshow(raw_image)
    # plt.show()
    raw_image = raw_image.convert("RGB")
    image = vis_processors["eval"](raw_image).unsqueeze(0) # (1, 3, 336, 336)
    image = image.to(device)

    qu = "Please describe this image in detail."
    template = INSTRUCTION_TEMPLATE[args.model]
    qu = template.replace("<question>", qu)
    
    
    # initial generation

    with torch.inference_mode():
        with torch.no_grad():
            if args.model == "shikra":
                out, att, key_pos, output_ids = model.generate(
                    {"image": image, "prompt":qu}, 
                    use_nucleus_sampling=False,
                    do_sample=False, 
                    num_beams=1,
                    max_new_tokens=512,
                    output_attentions=True,
                    output_scores=True,
                    opera_decoding=False,
                    return_dict_in_generate=True,
                    output_hidden_states=True
                )
            
            else:
                out, att, key_pos, output_ids, input_ids = model.generate(
                    {"image": norm(image), "prompt":qu}, 
                    use_nucleus_sampling=False, 
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=512,
                    output_attentions=True,
                    output_hidden_states=True,
                    output_scores=True,
                    return_dict_in_generate=True,
                    return_dict=True,
                    # zero_out_list=zero_out_list_
                )

    init_response = out[0]
    print("Model response:")
    print(init_response)
    # assert init_response == original_output
    
    # extract objects from the model response
    # _, detected_objects, _, _ = chair_detector.caption_to_words(init_response)
    # detected_objects = list(set(extract_objects(init_response)))
    # detected_objects = list(set(detected_objects))
    
    if args.model != "llava-1.5":
        _, detected_objects, _, _ = chair_detector.caption_to_words(init_response)
        
        for obj in detected_objects:
            if obj in annotated_objects:
                y_true.append(1)
            else:
                y_true.append(0)

    else:
        detected_objects = copy.deepcopy(object_hall_list)
        y_true += [0] * len(object_hall_list)


        # print("objects to detect:", detected_objects)
        for obj in annotated_objects:
            # print(obj)
            if obj in init_response:
                detected_objects.append(obj)
                y_true.append(1)
    
    print("objects to detect:", detected_objects)
    
    if args.model == "shikra":
        k = 3
    else:
        k = 5
    
    obj2zero_out = get_zero_out_list_from_object(detected_objects, init_response, model_tokenizer, att, k=k,\
                model_name=args.model)
        
    hall_object_candidate = []
    for object,zero_out_list in obj2zero_out.items():
        
        if args.model == "shikra":
            with torch.inference_mode():
                with torch.no_grad():
                    response_, _, _, _ = model.generate(
                        {"image": image, "prompt":qu}, 
                        use_nucleus_sampling=False,
                        do_sample=False, 
                        num_beams=1,
                        max_new_tokens=512,
                        output_attentions=True,
                        output_scores=True,
                        opera_decoding=False,
                        return_dict_in_generate=True,
                        output_hidden_states=True,
                        zero_out_list=zero_out_list
                    )
        
        else:
    
            with torch.inference_mode():
                with torch.no_grad():
                    response_, _, _, _, _= model.generate(
                        {"image": image, "prompt":qu}, 
                        use_nucleus_sampling=False,
                        do_sample=False, 
                        num_beams=1,
                        max_new_tokens=512,
                        output_attentions=True,
                        opera_decoding=False,
                        return_dict_in_generate=True,
                        zero_out_list=zero_out_list
                    )
                
        if object not in response_[0]:
            hall_object_candidate.append(object)

    print("hallucination candidate:", hall_object_candidate)
    
    y_pred_ = []
    
    for obj in detected_objects:
        
        if obj in annotated_objects and obj in hall_object_candidate:
            FP += 1
            y_pred.append(1)
            y_pred_.append(1)
            
        elif obj not in annotated_objects and obj in hall_object_candidate:
            TN += 1
            y_pred.append(1)
            y_pred_.append(0)
        elif obj in annotated_objects and obj not in hall_object_candidate:
            TP += 1
            y_pred.append(1)
            y_pred_.append(1)
        elif obj not in annotated_objects and obj not in hall_object_candidate:
            FN += 1
            y_pred.append(1)
            y_pred_.append(0)
    
    print("y_pred_:", y_pred_)
        
    
print("======================================")
print("Accuracy:", (TP + TN) / (TP + TN + FP + FN))
print("Precision:", TP / (TP + FP))
print("Recall:", TP / (TP + FN))
print("F1:", 2 * TP / (2 * TP + FP + FN))
print("Precision(hallucination):", TN / (TN + FN))

print("TP:", TP)
print("FP:", FP)
print("TN:", TN)
print("FN:", FN)

print("======================================")
    
# from collections import Counter
filename = f"/common/users/lc1279/Projects/LVLM_hallucination/dataset/detection_data/detection_vis_{args.model}_eazy.json"
# with open(filename, "r", encoding="utf-8") as f:
#     ci_dict = json.load(f)

ci_dict = {}

ci_dict["eazy_y_true"] = y_true
ci_dict["eazy_y_pred"] = y_pred

true_label_counter = Counter(y_true)
pred_label_counter = Counter(y_pred)

print("True label counter:", true_label_counter)
print("Pred label counter:", pred_label_counter)


ci_dict["eazy_TP"] = TP
ci_dict["eazy_FP"] = FP
ci_dict["eazy_TN"] = TN
ci_dict["eazy_FN"] = FN


# 将字典保存为 JSON 文件
# with open(filename, "w", encoding="utf-8") as f:
#     json.dump(ci_dict, f, ensure_ascii=False, indent=4) 
