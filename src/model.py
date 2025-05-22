# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ImprovedCNN(nn.Module):
    def __init__(self, use_global_pooling=False, num_classes=3):
        """Improved CNN with optional global pooling, batch normalization, and dropout."""
        super(ImprovedCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.use_global_pooling = use_global_pooling
        if self.use_global_pooling:
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
            final_fc_input_features = 128
        else:
            final_fc_input_features = 128 * 16 * 16  # Assumes input size 128x128
        
        self.fc1 = nn.Linear(final_fc_input_features, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        if self.use_global_pooling:
            x = self.global_pool(x)
            x = torch.flatten(x, 1)
        else:
            x = x.view(-1, 128 * 16 * 16)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

def get_model(model_type='resnet', num_classes=3, use_global_pooling=False, in_channels=3):
    """
    Returns a model based on the specified type.
    
    Args:
        model_type (str): 'resnet' or 'custom'
        num_classes (int): Number of output classes
        use_global_pooling (bool): Use global pooling in custom model
        in_channels (int): Number of input channels (1 for grayscale, 3 for RGB)
    """
    if model_type == 'resnet':
        model = models.resnet18(pretrained=True)
        if in_channels == 1:
            # Replace first conv layer for grayscale input
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    elif model_type == 'custom':
        return ImprovedCNN(use_global_pooling=use_global_pooling, num_classes=num_classes)
    else:
        raise ValueError("Unsupported model type. Choose 'resnet' or 'custom'.")
