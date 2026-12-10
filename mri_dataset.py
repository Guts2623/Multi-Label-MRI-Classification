import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
import os

class MRIDataset(Dataset):
    def __init__(self, dataset_path_csv, images_path, transform=None):
        self.path = images_path
        self.dataset_path_csv = dataset_path_csv
        self.transform = transform
        if self.dataset_path_csv:
            data_csv = pd.read_csv(dataset_path_csv)
            self.images = data_csv["id"]
            self.labels1 = data_csv["label1"]
            self.labels2 = data_csv["label2"]
            self.labels3 = data_csv["label3"]
        else:
            self.images = sorted(f for f in os.listdir(self.path))
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        if self.dataset_path_csv:
            image = cv2.imread(os.path.join(self.path, str(self.images.iloc[idx])), 0)
            label1 = torch.tensor(self.labels1.iloc[idx], dtype = torch.float32)
            label2 = torch.tensor(self.labels2.iloc[idx], dtype = torch.float32)
            label3 = torch.tensor(self.labels3.iloc[idx], dtype = torch.float32)

            if self.transform:
                image_tensor = self.transform(image)

            return image_tensor, label1, label2, label3

        image = cv2.imread(os.path.join(self.path, self.images[idx]), 0)
        if self.transform:
            image_tensor = self.transform(image)
        return image_tensor, self.images[idx]
