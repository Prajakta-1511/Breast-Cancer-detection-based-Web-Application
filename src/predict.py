import torch
import cv2
from model import get_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(),
    ToTensorV2()
])

def load_image(img_path):
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image=image)['image']
    return image.unsqueeze(0)  # Add batch dimension

def predict(img_path, model_path='model.pth'):
    model = get_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    image = load_image(img_path).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        confidence, pred = torch.max(probs, 1)

    class_names = ['benign', 'malignant', 'normal']
    predicted_class = class_names[pred.item()]
    confidence_percent = confidence.item() * 100

    return predicted_class, confidence_percent  # ⬅️ returning both values

# Debug usage
if __name__ == "__main__":
    test_image_path = r"C:\Users\Prajakta\Desktop\Dataset_BUSI_with_GT\malignant\malignant (1).png"
    pred_class, conf = predict(test_image_path)
    print(f"Predicted class: {pred_class}, Confidence: {conf:.2f}%")

