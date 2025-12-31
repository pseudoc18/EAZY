# Hallucinatory Image Tokens: A Training-free EAZY Approach to Detecting and Mitigating Object Hallucinations in LVLMs (ICCV 2025)

[![License: MIT](https://img.shields.io/badge/License-MIT-g.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-ICCV%202025-blue)](https://openaccess.thecvf.com/content/ICCV2025/html/Che_Hallucinatory_Image_Tokens_A_Training-free_EAZY_Approach_to_Detecting_and_ICCV_2025_paper.html)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://pseudoc18.github.io/eazyVLM/)

This repository provides the official PyTorch implementation of the paper:
> [**Hallucinatory Image Tokens: A Training-free EAZY Approach to Detecting and Mitigating Object Hallucinations in LVLMs**](https://openaccess.thecvf.com/content/ICCV2025/html/Che_Hallucinatory_Image_Tokens_A_Training-free_EAZY_Approach_to_Detecting_and_ICCV_2025_paper.html) <br>
> Liwei Che, Tony Qingze Liu, Jing Jia, Weiyi Qin, Ruixiang Tang, Vladimir Pavlovic <br>
> ICCV 2025

## Overview

EAZY is a novel training-free approach designed to detect and mitigate object hallucinations in Large Vision-Language Models (LVLMs). By identifying hallucinatory image tokens and suppressing them during the generation process, EAZY significantly improves the reliability of LVLMs without the need for additional training data or external knowledge.

## Setup

### Environment
```bash
conda env create -f environment.yml
conda activate eazy
```

### Model Modification (Important)
To enable EAZY on LLaVA models, you need to modify the `LlavaMetaForCausalLM` class in `minigpt4/models/llava_arch.py`.

1.  Find `class LlavaMetaForCausalLM` in `minigpt4/models/llava_arch.py`.
2.  Locate the `def encode_images()` function.
3.  Insert the following code after **line 240**:

```python
       if zero_out_list is not None:
            zero_out_list = [idx - 34 for idx in zero_out_list]
            for idx in zero_out_list:
                # zero-out
                image_features[:, idx, :] = 0
```

4.  **Note**: You must also ensure that the `zero_out_list` parameter is passed from the model input arguments down to the `encode_images` function.

## Evaluation

The evaluation requires the MSCOCO 2014 dataset. Please download it from [here](https://cocodataset.org/#home) and extract it to your data path.

### HallCOCO Dataset
The HallCOCO dataset is included in this repository and can be found at:
`dataset/hall_coco`

### CHAIR Evaluation
To evaluate using the CHAIR metric with EAZY (One-Pass):

```bash
python eval_script/chair_eval_one_pass.py --model llava-1.5 --k 1 --gpu-id 0 --beam 1
```

### POPE Evaluation
To evaluate using the POPE benchmark:

```bash
python eval_script/pope_eval_eazy_onepass.py --model llava-1.5 --pope-type adversarial --gpu-id 0 --k 3 --beam 1
```

### Hallucination Detection
To run the hallucination detection task:

```bash
python eval_script/hall_detection_eazy.py --model llava-1.5 --gpu-id 0
```

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@InProceedings{Che_2025_ICCV,
    author    = {Che, Liwei and Liu, Tony Qingze and Jia, Jing and Qin, Weiyi and Tang, Ruixiang and Pavlovic, Vladimir},
    title     = {Hallucinatory Image Tokens: A Training-free EAZY Approach to Detecting and Mitigating Object Hallucinations in LVLMs},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {21635-21644}
}
```

## Acknowledgement

This repository is built upon the [OPERA](https://github.com/shikiw/OPERA) codebase. We thank the authors for their excellent work.
