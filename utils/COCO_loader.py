import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms






class CocoDataset(Dataset):
    def __init__(self, root_dir="/path/to/COCO/train2014", \
        annotation_file="/path/to/id2annotation_train2014.json",\
        transform=None):
        """
        Args:
            root_dir (str): 图片所在的目录。
            annotation_file (str): COCO 格式的 JSON 标注文件路径。
            transform (callable, optional): 预处理/数据增强操作。
        """
        self.root_dir = root_dir
        self.transform = transform

        # 读取 COCO 格式的标注文件
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        self.images = list(self.annotations.keys())
        # # 创建图片ID到文件名的映射
        # self.image_id_to_file = {img['id']: img['file_name'] for img in self.images}
        
        # # 创建图片ID到目标标签的映射
        # self.image_id_to_annotations = {}
        # for ann in self.annotations:
        #     image_id = ann['image_id']
        #     if image_id not in self.image_id_to_annotations:
        #         self.image_id_to_annotations[image_id] = []
        #     self.image_id_to_annotations[image_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 获取图片 ID
        image_id = self.images[idx]
        image_path = os.path.join(self.root_dir, self.annotations[image_id]['file_name'])
        
        # 读取图片
        image = Image.open(image_path).convert('RGB')
        
        # 读取对应的标注信息
        annotations = self.annotations.get(image_id, [])
        
        return image, annotations


def get_coco_dataloader(batch_size=1, shuffle=False, num_workers=4):
    """
    创建 DataLoader 以加载 COCO 数据。
    """
    dataset_ = CocoDataset()
    dataloader = DataLoader(dataset_, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    
    return dataloader
