import os
import torch
from torch.utils.data import Dataset
from torchvision.transforms import transforms
import numpy as np
from PIL import Image
import csv
import random

class Imagenet(Dataset):
    """
    Dataset for SSL task construction on ImageNet-like datasets.
    Each sample generates multiple augmented views for support and query sets.
    """

    def __init__(self, root, mode, batchsz, n_way, k_shot, k_query, resize, startidx=0, m=4, m_spt=2):
        """
        :param root: root path of imagenet
        :param mode: train, val or test
        :param batchsz: number of tasks (episodes) per epoch
        :param n_way: number of classes per task
        :param k_shot: number of support samples per class
        :param k_query: number of query samples per class
        :param resize: image resize size
        :param startidx: label start index
        :param m: number of augmented views per sample
        :param m_spt: number of augmented views per sample for support set
        """
        self.batchsz = batchsz
        self.n_way = n_way
        self.k_shot = k_shot
        self.k_query = k_query
        self.setsz = self.n_way * self.k_shot * m_spt  # total support samples per task
        self.querysz = self.n_way * self.k_query * (m - m_spt)  # total query samples per task
        self.resize = resize
        self.startidx = startidx
        self.m = m
        self.m_spt = m_spt

        print('SSL Task Construction: mode=%s, batchsz=%d, %d-way, %d-shot, %d-query, resize=%d, m=%d, m_spt=%d' % (
            mode, batchsz, n_way, k_shot, k_query, resize, m, m_spt))

        # Define multiple augmentation strategies
        self.augmentations = [
            transforms.RandomResizedCrop(self.resize, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomGrayscale(p=0.2),
            transforms.GaussianBlur(kernel_size=3)
        ]
        self.base_transform = transforms.Compose([
            transforms.Resize((self.resize, self.resize)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])

        self.path = os.path.join(root, 'images')
        csvdata = self.loadCSV(os.path.join(root, mode + '.csv'))
        self.data = []
        self.img2label = {}
        for i, (k, v) in enumerate(csvdata.items()):
            self.data.append(v)
            self.img2label[k] = i + self.startidx
        self.cls_num = len(self.data)

        self.create_batch(self.batchsz)

    def loadCSV(self, csvf):
        """
        Load CSV file and return a dict: {label: [file1, file2, ...]}
        """
        dictLabels = {}
        with open(csvf) as csvfile:
            csvreader = csv.reader(csvfile, delimiter=',')
            next(csvreader, None)  # skip header
            for i, row in enumerate(csvreader):
                filename = row[0]
                label = row[1]
                if label in dictLabels.keys():
                    dictLabels[label].append(filename)
                else:
                    dictLabels[label] = [filename]
        return dictLabels
    

    def create_batch(self, batchsz):
        """
        Only sample image file names and labels for each task.
        """
        self.support_x_batch = []
        self.query_x_batch = []
        self.support_y_batch = []
        self.query_y_batch = []
        for b in range(batchsz):
            selected_cls = np.random.choice(self.cls_num, self.n_way, False)
            np.random.shuffle(selected_cls)
            support_x = []
            query_x = []
            support_y = []
            query_y = []
            for cls_idx, cls in enumerate(selected_cls):
                selected_imgs_idx = np.random.choice(len(self.data[cls]), self.k_shot + self.k_query, False)
                np.random.shuffle(selected_imgs_idx)
                imgs = np.array(self.data[cls])[selected_imgs_idx].tolist()
                for i, img in enumerate(imgs):
                    img_path = os.path.join(self.path, img)
                    if i < self.k_shot:
                        support_x.append(img_path)
                        support_y.append(cls_idx)
                    else:
                        query_x.append(img_path)
                        query_y.append(cls_idx)
            self.support_x_batch.append(support_x)
            self.query_x_batch.append(query_x)
            self.support_y_batch.append(support_y)
            self.query_y_batch.append(query_y)

    def __getitem__(self, index):
        """
        On-the-fly augmentation and image loading.
        """
        support_x = []
        query_x = []
        # For each support image, generate m_spt augmentations
        for img_path in self.support_x_batch[index]:
            for _ in range(self.m_spt):
                aug = random.choice(self.augmentations)
                transform = transforms.Compose([
                    lambda x: Image.open(x).convert('RGB'),
                    aug,
                    *self.base_transform.transforms
                ])
                support_x.append(transform(img_path))
        # For each query image, generate (m - m_spt) augmentations
        for img_path in self.query_x_batch[index]:
            for _ in range(self.m - self.m_spt):
                aug = random.choice(self.augmentations)
                transform = transforms.Compose([
                    lambda x: Image.open(x).convert('RGB'),
                    aug,
                    *self.base_transform.transforms
                ])
                query_x.append(transform(img_path))
        support_y = torch.LongTensor(np.repeat(self.support_y_batch[index], self.m_spt))
        query_y = torch.LongTensor(np.repeat(self.query_y_batch[index], self.m - self.m_spt))
        support_x = torch.stack(support_x)
        query_x = torch.stack(query_x)
        return support_x, support_y, query_x, query_y

    def __len__(self):
        """
        Return the number of tasks (episodes) in the dataset.
        """
        return self.batchsz