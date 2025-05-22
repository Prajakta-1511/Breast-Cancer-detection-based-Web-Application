import torch
import torch.optim as optim
import torch.nn as nn
from data_prep import get_dataloaders
from plot_utils import plot_history
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import KFold
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import models

# Insert your dataset path here
data_dir = r"C:\Users\Prajakta\Desktop\Dataset_BUSI_with_GT"
augmentations = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Transpose(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(),
    ToTensorV2()
])
train_loader, test_loader = get_dataloaders(data_dir, batch_size=32, augmentations=augmentations)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Use Transfer Learning
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 3)  # Assuming 3 classes: benign, malignant, normal
model = model.to(device)

# Compute class weights
all_labels = []
for _, labels in train_loader:
    all_labels.extend(labels.numpy())
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(all_labels), y=all_labels)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

# Hyperparameters
learning_rate = 0.001
batch_size = 32
num_epochs = 50

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
kf = KFold(n_splits=5)

# Cross-Validation
for fold, (train_idx, val_idx) in enumerate(kf.split(train_loader.dataset)):
    print(f'Fold {fold+1}')
    train_subsampler = torch.utils.data.SubsetRandomSampler(train_idx)
    val_subsampler = torch.utils.data.SubsetRandomSampler(val_idx)

    train_dataloader = torch.utils.data.DataLoader(train_loader.dataset, batch_size=batch_size, sampler=train_subsampler)
    val_dataloader = torch.utils.data.DataLoader(train_loader.dataset, batch_size=batch_size, sampler=val_subsampler)
    
    train_losses, val_losses, accuracies = [], [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_losses.append(running_loss / len(train_dataloader))

        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for images, labels in val_dataloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
        val_losses.append(val_loss / len(val_dataloader))
        accuracies.append(correct / len(val_dataloader.dataset) * 100)

        print(f'Epoch {epoch+1}/{num_epochs}, '
              f'Train Loss: {train_losses[-1]:.4f}, '
              f'Val Loss: {val_losses[-1]:.4f}, '
              f'Accuracy: {accuracies[-1]:.2f}%')
    
    plot_history(train_losses, val_losses, accuracies)

# Final training on the entire training set
final_train_losses = []
final_val_losses = []
final_accuracies = []

model.train()
for epoch in range(num_epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    final_train_losses.append(running_loss / len(train_loader))

    model.eval()
    test_loss = 0.0
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
    final_val_losses.append(test_loss / len(test_loader))
    final_accuracies.append(correct / len(test_loader.dataset) * 100)

    print(f'Epoch {epoch+1}/{num_epochs}, '
          f'Train Loss: {final_train_losses[-1]:.4f}, '
          f'Test Loss: {final_val_losses[-1]:.4f}, '
          f'Accuracy: {final_accuracies[-1]:.2f}%')

torch.save(model.state_dict(), 'model.pth')

plot_history(final_train_losses, final_val_losses, final_accuracies)