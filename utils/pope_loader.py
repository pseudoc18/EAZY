import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image




class POPEDataSet(Dataset):
    def __init__(self, pope_path, data_path, trans, zero_out_path=None):
        self.pope_path = pope_path
        self.data_path = data_path
        self.zero_out_path = zero_out_path
        self.trans = trans

        image_list, query_list, label_list = [], [], []
        for q in open(pope_path, 'r'):
            line = json.loads(q)
            image_list.append(line['image'])
            query_list.append(line['text'])
            label_list.append(line['label'])
        
        if zero_out_path is not None:
            with open(self.zero_out_path, 'r') as json_file:
                self.img2zero_out_dict = json.load(json_file)
        else:
            self.img2zero_out_dict = None


        for i in range(len(label_list)):
            if label_list[i] == 'no':
                label_list[i] = 0
            else:
                label_list[i] = 1

        assert len(image_list) == len(query_list)
        assert len(image_list) == len(label_list)
        

        self.image_list = image_list
        self.query_list = query_list
        self.label_list = label_list


    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, index):
        image_path = os.path.join(self.data_path, self.image_list[index])
        raw_image = Image.open(image_path).convert("RGB")
        image = self.trans(raw_image)
        query = self.query_list[index]
        label = self.label_list[index]
        
        if self.zero_out_path is not None:
            zero_out = self.img2zero_out_dict[self.image_list[index]]['att_token_list']
            return {"image": image, "query": query, "label": label, "zero_out": zero_out}
        
        return {"image": image, "query": query, "label": label}
        
        