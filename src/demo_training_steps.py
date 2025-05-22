import torch
import torch.nn.functional as F
import torchvision.models as models
import cv2
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from model import get_model  # Your custom model
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define transforms
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(),
    ToTensorV2()
])

# Load and preprocess image
def load_image(img_path):
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transformed = transform(image=image_rgb)
    return image_rgb, transformed['image'].unsqueeze(0)  # original, tensor

# Collect feature maps, maxpool outputs, and shapes
def get_intermediate_outputs(model, image_tensor):
    feature_maps = []
    pool_outputs = []
    layer_shapes = []

    def hook_fn(module, input, output):
        if isinstance(module, torch.nn.Conv2d):
            feature_maps.append(output)
            layer_shapes.append((str(module), list(output.shape)))
        elif isinstance(module, torch.nn.MaxPool2d):
            pool_outputs.append(output)
            layer_shapes.append((str(module), list(output.shape)))

    # Register hooks on Conv and MaxPool layers
    hooks = []
    for name, layer in model.named_modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.MaxPool2d)):
            hooks.append(layer.register_forward_hook(hook_fn))

    # Forward pass
    model(image_tensor.to(device))

    for h in hooks:
        h.remove()

    return feature_maps, pool_outputs, layer_shapes

# Visualize feature maps and pooled maps
def visualize_all_maps(original, image_tensor, conv_maps, pool_maps, prediction):
    total = len(conv_maps)
    columns = 4
    rows = int(np.ceil((total + 1) / columns))

    fig, axs = plt.subplots(rows, columns, figsize=(20, 4 * rows))
    axs = axs.flatten()

    axs[0].imshow(original)
    axs[0].set_title("Original Image")
    axs[0].axis('off')

    for i in range(1, total + 1):
        fmap = conv_maps[i - 1]
        axs[i].imshow(fmap[0, 0].detach().cpu().numpy(), cmap='viridis')
        axs[i].set_title(f"Conv Layer {i}")
        axs[i].axis('off')

    # Optional: visualize pooled outputs after all Conv layers
    if pool_maps:
        for j, pmap in enumerate(pool_maps):
            idx = total + j + 1
            if idx < len(axs):
                axs[idx].imshow(pmap[0, 0].detach().cpu().numpy(), cmap='magma')
                axs[idx].set_title(f"MaxPool {j+1}")
                axs[idx].axis('off')

    fig.suptitle(f"Prediction: {prediction}", fontsize=16)
    plt.tight_layout()
    plt.show()

# Print tensor shapes after every major layer
def print_tensor_shapes(layer_shapes):
    print("\n📐 Feature Map Shapes Layer-by-Layer:")
    for name, shape in layer_shapes:
        print(f"{name:<50} → shape: {shape}")

# Grad-CAM implementation (simple version)
def generate_gradcam(model, image_tensor, target_class):
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    # Use last Conv layer for CAM
    for name, layer in reversed(list(model.named_modules())):
        if isinstance(layer, torch.nn.Conv2d):
            fwd = layer.register_forward_hook(forward_hook)
            bwd = layer.register_backward_hook(backward_hook)
            break

    # Forward + backward
    output = model(image_tensor.to(device))
    model.zero_grad()
    class_loss = output[0, target_class]
    class_loss.backward()

    fwd.remove()
    bwd.remove()

    grad = gradients[0]
    act = activations[0]

    pooled_grad = torch.mean(grad, dim=[0, 2, 3])
    for i in range(act.shape[1]):
        act[:, i, :, :] *= pooled_grad[i]

    heatmap = torch.mean(act, dim=1).squeeze()
    heatmap = F.relu(heatmap)
    heatmap /= torch.max(heatmap)

    return heatmap.detach().cpu().numpy()

# Overlay heatmap on image
def overlay_gradcam(image, heatmap):
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    overlayed = np.float32(heatmap_color) / 255 + np.float32(image) / 255
    overlayed = overlayed / np.max(overlayed)
    return overlayed

def predict_and_visualize(img_path):
    model = get_model()
    model.load_state_dict(torch.load('C:/Users/Prajakta/Desktop/bcancer/model.pth', map_location=device))
    model.to(device).eval()

    original, image_tensor = load_image(img_path)

    with torch.no_grad():
        conv_maps, pool_maps, layer_shapes = get_intermediate_outputs(model, image_tensor)
        pred = model(image_tensor.to(device))
        class_names = ['benign', 'malignant', 'normal']
        _, predicted_class = torch.max(pred, 1)
        prediction = class_names[predicted_class.item()]

    print_tensor_shapes(layer_shapes)
    visualize_all_maps(original, image_tensor, conv_maps, pool_maps, prediction)

    # Grad-CAM
    heatmap = generate_gradcam(model, image_tensor, predicted_class.item())
    gradcam_overlay = overlay_gradcam(original, heatmap)

    plt.figure(figsize=(10, 5))
    plt.imshow(gradcam_overlay)
    plt.title("Grad-CAM Heatmap Overlay")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    img_path = r"C:\Users\Prajakta\Desktop\bengin2.jpg"
    predict_and_visualize(img_path)
