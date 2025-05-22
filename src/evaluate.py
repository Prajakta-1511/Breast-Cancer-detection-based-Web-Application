import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from torchvision import models
from data_prep import get_dataloaders
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

# Paths and settings
data_dir = r"C:\Users\Prajakta\Desktop\Dataset_BUSI_with_GT"
batch_size = 32
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Same augmentations as training (except no random ones)
eval_transforms = A.Compose([
    A.Normalize(),
    ToTensorV2()
])

# Load test dataloader (ensure augmentations for test = only normalization)
_, test_loader = get_dataloaders(data_dir, batch_size=batch_size, augmentations=eval_transforms)

# Load model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 3)  # 3 classes
model.load_state_dict(torch.load('model.pth', map_location=device))
model = model.to(device)
model.eval()

# Evaluation
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# Metrics
print("Classification Report:\n")
print(classification_report(all_labels, all_preds, target_names=['benign', 'malignant', 'normal']))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['benign', 'malignant', 'normal'], yticklabels=['benign', 'malignant', 'normal'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
