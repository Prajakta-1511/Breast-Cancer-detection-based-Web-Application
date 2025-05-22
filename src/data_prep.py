import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class BreastCancerDataset(Dataset):
    def __init__(self, data_dir, transform=None, augmentations=None):
        self.data_dir = data_dir
        self.transform = transform  # Not used in Option 1, but keeping for flexibility
        self.augmentations = augmentations
        self.categories = ['benign', 'malignant', 'normal']
        self.data = []
        self.labels = []
        self.load_data()

    def load_data(self):
        for category in self.categories:
            path = os.path.join(self.data_dir, category)
            class_num = self.categories.index(category)
            for img in os.listdir(path):
                try:
                    img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_GRAYSCALE)
                    resized_img = cv2.resize(img_array, (128, 128))
                    self.data.append(resized_img)
                    self.labels.append(class_num)
                except Exception as e:
                    print(f"Error loading image: {e}")
        self.data = np.array(self.data)
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.labels[idx]

        image = image.astype(np.uint8)
        image = np.stack([image] * 3, axis=-1)  # Convert to 3-channel (H x W x C)

        if self.augmentations:
            image = self.augmentations(image=image)["image"]  # Albumentations returns dict

        return image, label


def get_dataloaders(data_dir, batch_size=32, augmentations=None):
    if augmentations is None:
        augmentations = A.Compose([
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2()
        ])

    dataset = BreastCancerDataset(data_dir, augmentations=augmentations)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
