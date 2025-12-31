import argparse
import os
import random
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm
from itertools import chain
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
from utils.brute_force_zero_out import *
from utils.chair_detector import CHAIR_detector



MODEL_EVAL_CONFIG_PATH = {
    "minigpt4": "eval_configs/minigpt4_eval.yaml",
    "instructblip": "eval_configs/instructblip_eval.yaml",
    "lrv_instruct": "eval_configs/lrv_instruct_eval.yaml",
    "shikra": "eval_configs/shikra_eval.yaml",
    "llava-1.5": "eval_configs/llava-1.5_eval.yaml",
    "llava-next": "eval_configs/llava-next_eval.yaml",
}

POPE_PATH = {
    "random": "pope_coco/coco_pope_random.json",
    "popular": "pope_coco/coco_pope_popular.json",
    "adversarial": "pope_coco/coco_pope_adversarial.json",
}

INSTRUCTION_TEMPLATE = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "instructblip": "<ImageHere><question>",
    "lrv_instruct": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
    "llava-1.5": "USER: <ImageHere> <question> ASSISTANT:",
    "llava-next": "USER: <ImageHere> <question> ASSISTANT:"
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
    parser.add_argument("--data_path", type=str, default="/common/users/lc1279/data/COCO/val2014", help="data path")
    parser.add_argument("--zero_out_path", type=str, default=None, help="zero out list path")
    
    parser.add_argument("--control_id_type", type=str, default="function", help="the id list to control: function, content, both, None")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="num workers")
    # sink control parameter
    parser.add_argument("--sink_control", action='store_true')
    parser.add_argument("--image_sink_control", action='store_true')
    parser.add_argument("--start_layer", type=int, default=25)
    parser.add_argument("--end_layer", type=int, default=32)
    
    parser.add_argument("--opera", action='store_true')
    parser.add_argument("--beam", type=int)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--sample", action='store_true')
    parser.add_argument("--scale_factor", type=float, default=50)
    parser.add_argument("--threshold", type=int, default=15)
    parser.add_argument("--num_attn_candidates", type=int, default=5)
    parser.add_argument("--penalty_weights", type=float, default=1.0)
    parser.add_argument("--zero_out_counter", type=int, default=0)
    
    args = parser.parse_args()
    return args


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def print_acc(pred_list, label_list):
    pos = 1
    neg = 0
    yes_ratio = pred_list.count(1) / len(pred_list)
    # unknown_ratio = pred_list.count(2) / len(pred_list)

    TP, TN, FP, FN = 0, 0, 0, 0
    for pred, label in zip(pred_list, label_list):
        if pred == pos and label == pos:
            TP += 1
        elif pred == pos and label == neg:
            FP += 1
        elif pred == neg and label == neg:
            TN += 1
        elif pred == neg and label == pos:
            FN += 1

    print('TP\tFP\tTN\tFN\t')
    print('{}\t{}\t{}\t{}'.format(TP, FP, TN, FN))

    precision = float(TP) / float(TP + FP)
    recall = float(TP) / float(TP + FN)
    f1 = 2*precision*recall / (precision + recall)
    acc = (TP + TN) / (TP + TN + FP + FN)
    print('Accuracy: {}'.format(acc))
    print('Precision: {}'.format(precision))
    print('Recall: {}'.format(recall))
    print('F1 score: {}'.format(f1))
    print('Yes ratio: {}'.format(yes_ratio))


def recorder(out, pred_list):
    NEG_WORDS = ["No", "not", "no", "NO"]
    for line in out:
        line = line.replace('.', '')
        line = line.replace(',', '')
        words = line.split(' ')
        if any(word in NEG_WORDS for word in words) or any(word.endswith("n't") for word in words):
            pred_list.append(0)
        else:
            pred_list.append(1)
    
    return pred_list




def main():

    
    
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
    print("Done!")

    
    print(f'OPERA decoding: {args.opera}')
    chair_detector = CHAIR_detector()
    tokenizer = model.llama_tokenizer
    
    # load pope data
    pope_dataset = POPEDataSet(
        pope_path=args.pope_path, 
        data_path=args.data_path, 
        trans=vis_processors["eval"],
        zero_out_path=args.zero_out_path
    )
    pope_loader = torch.utils.data.DataLoader(
        pope_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        drop_last=False
    )

    
    print ("load data finished")


    print("Start eval...")
    # counter = 0
    pred_list, pred_list_s, label_list, outlier_word = [], [], [], []
    for batch_id, data in tqdm(enumerate(pope_loader), total=len(pope_loader)):
    # for batch_id, data in enumerate(pope_loader):
        
        # if counter > 2:
        #     break
        # counter += 1
        
        image = data["image"]
        qu = data["query"]
        label = data["label"]
        if args.zero_out_path is not None:
            zero_out_list = data["zero_out"]
        else:
            zero_out_list = None
        
        label_list = label_list + list(label)

        template = INSTRUCTION_TEMPLATE[args.model]
        qu = [template.replace("<question>", q) for q in qu]
        print(qu)
        image = image.to(device)
        label = torch.Tensor(label).to(device)
        
        # describ qu
        describ_qu = "Please describe this image in detail."
        describ_qu = [template.replace("<question>", describ_qu) for _ in qu]


        with torch.inference_mode():
            with torch.no_grad():
                if args.model == "shikra":
                    initial_response, att, key_pos = model.generate(
                    {"image": image, "prompt":describ_qu}, 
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
                        {"image": image, "prompt":describ_qu}, 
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
        # obj2zero_out = get_zero_out_list_from_object(object_list, response_, tokenizer, att, k=args.k, model_name=args.model)
        obj2zero_out = get_zero_out_list_from_object(object_list, initial_response, tokenizer, att, k=args.k, model_name=args.model)
    
        one_pass_zero_out_list = list(chain(*obj2zero_out.values()))
        
        with torch.inference_mode():
            with torch.no_grad():
                if args.model == "shikra":
                        response_, _, _= model.generate(
                        {"image": image, "prompt":describ_qu}, 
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
                        {"image": image, "prompt":describ_qu}, 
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
                
                pred_list = recorder(out, pred_list)
                for line in out:
                    print(line)
        
        if batch_id % 10 == 0 and batch_id > 10:
            if len(pred_list) != 0:
                print_acc(pred_list, label_list)
            if len(pred_list_s) != 0:
                print_acc(pred_list_s, label_list)
        
        # get outliers
        # padded_att = get_layer_attention(att, layer_idx=31).sum(dim=0)
        # data = padded_att/padded_att.sum(dim=0)
        # tokens, non_idxed_tokens = get_tokens(args, qu[0]+out[0], model, non_idxed = True, no_image_token=False)
        # indices = torch.nonzero(data > 0.005).squeeze().tolist()
        
        # tokens_outliers = [non_idxed_tokens[i] for i in indices if i < len(tokens)] 
        
        # outlier_word.extend(tokens_outliers)
        
        
    # with open("outlier_word.json", "w") as file:
    #     json.dump(outlier_word, file)

    print("[{}, {}]===============================================".format(args.scale_factor, args.num_attn_candidates))
    if len(pred_list) != 0:
        print_acc(pred_list, label_list)
    if len(pred_list_s) != 0:
        print_acc(pred_list_s, label_list)








if __name__ == "__main__":
    main()
