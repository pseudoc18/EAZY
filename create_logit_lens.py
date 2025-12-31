import os
import sys
import argparse
from PIL import Image
from tqdm import tqdm

import argparse
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from torchvision.utils import save_image

from pope_loader import POPEDataSet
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

from torchvision.utils import save_image

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn
import json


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



current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, '..', '..', 'src')
sys.path.append(src_path)

# from src.HookedLVLM import HookedLVLM
from utils.lvlm_lens import create_interactive_logit_lens

def is_image_file(filename):
    valid_extensions = ('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')
    return filename.lower().endswith(valid_extensions)

def process_images(image_folder, save_folder, device, quantize_type, num_images, args):
    # Import Model
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    args.cfg_path = MODEL_EVAL_CONFIG_PATH[args.model]
    cfg = Config(args)
    setup_seeds(cfg)
    # device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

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
    # print("Done!")

    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    norm = transforms.Normalize(mean, std)

    # Load components needed for logit lens
    model_norm = model.llama_model.model.norm
    lm_head = model.llama_model.lm_head
    tokenizer = model.llama_tokenizer
    model_name = args.model
    # norm = model.model.language_model.model.norm
    # lm_head = model.model.language_model.lm_head
    # tokenizer = model.processor.tokenizer
    # model_name = model.model.config._name_or_path.split("/")[-1]

    # Load images
    image_files = [f for f in os.listdir(image_folder) if is_image_file(f)]
    if num_images:
        image_files = image_files[:num_images]
    
    image_paths = [os.path.join(image_folder, f) for f in image_files]
    images = {}
    for image_path in image_paths:
        try:
            # image = Image.open(image_path)
            raw_image = Image.open(image_path)
            # plt.imshow(raw_image)
            # plt.show()
            raw_image = raw_image.convert("RGB")
            image = vis_processors["eval"](raw_image).unsqueeze(0) # (1, 3, 336, 336)
            image = image.to(args.device)
        
            images[image_path] = image
        except IOError:
            print(f"Could not open image file: {image_path}")

    # Run forward pass
    text_question = "Please describe this image in detail."
    template = INSTRUCTION_TEMPLATE[args.model]
    prompt = template.replace("<question>", text_question)
    
    for image_path, image in tqdm(images.items()):
        # prompt = f"USER: <image>\n{text_question} ASSISTANT:"

        
        with torch.inference_mode():
            with torch.no_grad():
                out, att, key_pos, output_ids, input_ids = model.generate(
                    {"image": norm(image), "prompt":prompt}, 
                    use_nucleus_sampling=False, 
                    num_beams=1,
                    max_new_tokens=512,
                    output_attentions=True,
                    output_hidden_states=True,
                    output_scores=True,
                    return_dict_in_generate=True,
                    return_dict=True,
                    zero_out_list=None,
                )

        # hidden_states = model.forward(image, prompt, output_hidden_states=True).hidden_states
        hidden_states = output_ids.hidden_states[0]
        
        create_interactive_logit_lens(hidden_states, model_norm, lm_head, tokenizer, raw_image, model_name, image_path, prompt, save_folder)

def main():
    parser = argparse.ArgumentParser(description="Process images using HookedLVLM model")
    parser.add_argument("--image_folder", default="/hallucination/llava-interp/data/test_image", help="Path to the folder containing images")
    parser.add_argument("--save_folder", default="/path/to/save_result", help="Path to save the results")
    parser.add_argument("--device", default="cuda:0", help="Device to run the model on")
    parser.add_argument("--quantize_type", default="fp16", help="Quantization type")
    parser.add_argument("--num_images", type=int, help="Number of images to process (optional)")
    parser.add_argument("--model", type=str, help="model")
    parser.add_argument("--gpu-id", type=int, help="specify the gpu to load the model.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
    )
    parser.add_argument("--data_path", type=str, default="/path/to/COCO/val2017/", help="data path")
    parser.add_argument("--batch_size", type=int, help="batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="num workers")
    args = parser.parse_known_args()[0]
    # args = parser.parse_args()

    args.model = "llava-1.5"
    # args.model = "instructblip"
    # args.model = "minigpt4"
    # args.model = "shikra"
    args.gpu_id = "0"
    args.batch_size = 1
    
    # model.llama_model.model.norm = norm



    process_images(args.image_folder, args.save_folder, args.device, args.quantize_type, args.num_images, args)

if __name__ == "__main__":
    main()