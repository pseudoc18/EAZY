import argparse
import os
import random
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm

from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from torchvision.utils import save_image
from utils.attention_cali import llava_modify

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
from utils.chair_detector import CHAIR_detector

import base64
import mimetypes
from PIL import Image
from openai import OpenAI


OPENAI_API_KEY=""

MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml",
    "llava-1.5": "eval_configs/llava-1.5_eval.yaml",
}

POPE_PATH = {
    "random": "pope_coco/coco_pope_random.json",
    "popular": "pope_coco/coco_pope_popular.json",
    "adversarial": "pope_coco/coco_pope_adversarial.json",
    "image": "pope_coco/pope_coco_image_path.json"
}

INSTRUCTION_TEMPLATE = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "instructblip": "<ImageHere><question>",
    "lrv_instruct": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
    "llava-1.5": "USER: <ImageHere> <question> ASSISTANT:"
}


def parse_args():
    parser = argparse.ArgumentParser(description="POPE-Adv evaluation on LVLMs.")
    parser.add_argument("--model", type=str, help="model")
    parser.add_argument("--pope-type", type=str, help="model")
    # parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
    )
    parser.add_argument("--data_path", type=str, default="/path/to/COCO/val2014", help="data path")
    parser.add_argument("--annotation_path", type=str, default="/path/to/id2annotations_val2014.json", help="annotation path")
    parser.add_argument("--detection_path", type=str, default="/path/to/save/detection_result", help="path to save the detection result")
    
    parser.add_argument("--control_id_type", type=str, default="function", help="the id list to control: function, content, both, None")
    parser.add_argument("--gpt_mode", type=str, default="judge", help="judge or detect")
    parser.add_argument("--gpt_model", type=str, default="gpt-4o", help="gpt-4o or gpt-4o-mini")
    
    
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="num workers")
    # sink control parameter
    parser.add_argument("--sink_control", action='store_true')
    parser.add_argument("--image_sink_control", action='store_true')
    parser.add_argument("--start_layer", type=int, default=25)
    parser.add_argument("--end_layer", type=int, default=32)
    parser.add_argument("--start_idx", type=int, default=0, help="start index of the image key list")
    parser.add_argument("--end_idx", type=int, default=3000, help="end index of the image key list")
    
    parser.add_argument("--opera", action='store_true')
    parser.add_argument("--beam", type=int)
    parser.add_argument("--sample", action='store_true')
    parser.add_argument("--scale_factor", type=float, default=50)
    parser.add_argument("--threshold", type=int, default=15)
    parser.add_argument("--num_attn_candidates", type=int, default=5)
    parser.add_argument("--penalty_weights", type=float, default=1.0)
    parser.add_argument("--comment", type=str, default="", help="comment")
    
    args = parser.parse_args()
    return args


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def gpt_detection(client, image_path, out, url, prompt=None, mode='judge', gpt_model='gpt-4o'):

    # img_type, _ = mimetypes.guess_type(image_path)
    
    if prompt is None and mode=='judge':
        prompt = "Given the image, are there hallucinationary objects in the given text? Answer only Yes or No"
    elif prompt is None and mode=='detect':
        prompt = "Judge if there are hallucination in the given text description, if yes, print out all of the physical objects exist in the text description but not in the image (name only, split by comma, nothing else). else, return nothing:"

    # Read the image and encode it as a base64 string
    # with open(image_path, "rb") as image_file:
    #     img_b64_str = base64.b64encode(image_file.read()).decode("utf-8")

    # API example with the processed image
    response = client.chat.completions.create(
        model=gpt_model,
        messages=[
            # {"role": "system", "content": "Extract the event information."}
            {
                "role": "user",
                "content": [
                    # {"type": "text", "text": "if there are the physical objects exist in the text description but not in the image, print out all of them (name only, split by comma, nothing else). If none, return nothing:" + out[0]},
                    # {"type": "text", "text": "Judge if there are hallucination in the given text description, if yes, print out all of the physical objects exist in the text description but not in the image (name only, split by comma, nothing else). else, return nothing:" + out[0]},
                    {"type": "text", "text": prompt + out[0]},
                    
                    {
                        "type": "image_url",
                        "image_url": {"url": url},
                    },
                ],
            }
        ],
    )

    # Print the response
    return response.choices[0].message.content
    # return response.choices[0].message.content.split(', ')
    # print(response.choices[0].message.content)




def main():
    client = OpenAI(
        api_key=OPENAI_API_KEY,  # This is the default and can be omitted
    )
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    args.cfg_path = MODEL_EVAL_CONFIG_PATH[args.model]
    args.pope_path = POPE_PATH[args.pope_type]
    cfg = Config(args)

    setup_seeds(cfg)
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    print(args)

    # ========================================
    #             Model Initialization
    # ========================================
    print('Initializing Model')

    model_config = cfg.model_cfg
    model_config.device_8bit = args.gpu_id
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(device)
    model.eval()
    
    vis_processors, txt_processors = load_preprocess(cfg.get_config().preprocess)
    # vis_processors.do_normalize = False
    print(vis_processors["eval"].transform)
    print(f'OPERA decoding: {args.opera}')
    
    # chair_detector = CHAIR_detector()
    
    
    recorder = []
    counter = 0
    
    with open(args.annotation_path, 'r') as json_file:
        imageID2annotation = json.load(json_file)
    
    image_id_list = list(imageID2annotation.keys())[args.start_idx:args.end_idx]
    
    
    
    for i, image_id in enumerate(image_id_list):
        
        # image_id = 581781
        # image_url = "https://images.cocodataset.org/val2014/COCO_val2014_000000581781.jpg"
        image_url = imageID2annotation[image_id]['coco_url']
        # annotation_catorgory = [['hot dog', 'bottle', 'bottle', 'cup', 'person', 'bottle', 'spoon', 'person', 'bottle', 'dining table', 'spoon']
        # annotation_catorgory = imageID2annotation[image_id]['category_ids']
      
        # annotation_caption = 'A meal of a hot dog and fries served out of a plate that looks like a muscle car.'
        # annotation_caption = imageID2annotation[image_id]['captions'][0]
        image_path = os.path.join(args.data_path, imageID2annotation[image_id]['file_name'])
        

        # image_path = "/path/to/COCO/val2014/COCO_val2014_000000581781.jpg"
        recorder_ = {'image_id':image_id}
        recorder_['file_name'] = imageID2annotation[image_id]['file_name']
        recorder_['image_url'] = image_url
        # recorder_['caption'] = annotation_caption
        # recorder_['category'] = annotation_catorgory
               
        raw_image = Image.open(image_path)
        raw_image = raw_image.convert("RGB")
        image = vis_processors["eval"](raw_image).unsqueeze(0) # (1, 3, 336, 336)
        image = image.to(device)

        
        qu = "Please describe this image in detail."
        template = INSTRUCTION_TEMPLATE[args.model]
        qu = template.replace("<question>", qu)
        # print(qu)
        image = image.to(device)
    

        with torch.inference_mode():
            with torch.no_grad():
                out, att, key_pos = model.generate(
                    {"image": image, "prompt":qu}, 
                    use_nucleus_sampling=args.sample, 
                    num_beams=args.beam,
                    max_new_tokens=512,
                    output_attentions=True,
                    opera_decoding=False,
                    return_dict_in_generate=True
                )

                
        recorder_['output'] = out[0]

        if args.gpt_mode == 'judge':
            hall_judge = gpt_detection(client, image_path, out, url=image_url, mode=args.gpt_mode)
            
            # _, cap_objects, _, _ = chair_detector.caption_to_words(annotation_caption)

            # cap_objects.extend(list(annotation_catorgory))
            # _, generated_objects, _, _ = chair_detector.caption_to_words(out[0])

            # difference = list(set(generated_objects) - set(cap_objects))
            
            # if hall_judge == 'Yes' and difference != []:
            if hall_judge == 'Yes':
            
                recorder_['hall_objects'] = []
                recorder_['hall_token_indexes'] = []
                recorder_['att_token_list'] = []
                recorder.append(recorder_)
            else:
                continue
            
            
            
        elif args.gpt_mode == 'detect':
            hall_objects = gpt_detection(client, image_path, out, url=image_url, mode=args.gpt_mode)
            print('hall_objects:', hall_objects)
            hall_objects_list = hall_objects.split(', ')
            print(hall_objects_list)
        
            if hall_objects_list[0] == 'No Hallucination':
                recorder_['hall_objects'] = []
                recorder.append(recorder_)
                continue
            
            recorder_['hall_objects'] = hall_objects_list
            
            hall_token_indexes = []
            for hall_object in hall_objects_list:
                if hall_object == 'No Hallucination':
                    continue
                if hall_object == '':
                    continue
                if hall_object == 'Nothing':
                    continue
                else:
                    hall_token_indexes_ = find_token_indexes(out[0], hall_object, model.llama_tokenizer)
                    hall_token_indexes.extend(hall_token_indexes_)
                
            recorder_['hall_token_indexes'] = hall_token_indexes
            
            att_token_list = []
            layer_att = get_layer_attention(att, layer_idx=14)
            for hall_token in hall_token_indexes:
                att_token_list.extend(get_topk_img_token_indices(layer_att, hall_token, 5, return_values=False))
                
            att_token_list = list(set(att_token_list))
            recorder_['att_token_list'] = att_token_list
            
            print(recorder_)
            recorder.append(recorder_)
        

    
        # Filepath for the output JSON file
        output_file = f'mscoco_{args.gpt_model}_{args.gpt_mode}_nbeams{args.beam}_{args.comment}.json'
        output_file = os.path.join(args.detection_path, output_file)
        dict_save_path = f'mscoco_{args.gpt_model}_{args.gpt_mode}_nbeams{args.beam}_dict_{args.comment}.json'
        dict_save_path = os.path.join(args.detection_path, dict_save_path)
        json_dict = dict()

        # Write each dictionary as a JSON object on a separate line
        with open(output_file, 'w') as f:
            for entry in recorder:
                json_dict[entry['image_id']] = entry
                json.dump(entry, f)
                f.write('\n')  # Add a newline character
                
                
        with open(dict_save_path, 'w') as json_file:
            json.dump(json_dict, json_file, indent=4)

        print(f"No {len(recorder)} has been written to {output_file}")
        print(f"No {len(recorder)} has been written to {dict_save_path}")
    


if __name__ == "__main__":
    main()
