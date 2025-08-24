import torch
import torch.nn as nn
import gradio as gr

# Define CNN class (same as training)
class MultiClassImageClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(MultiClassImageClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * (28//2)**2, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# Load model
model = MultiClassImageClassifier()
model.load_state_dict(torch.load("model.pt", map_location=torch.device("cpu")))
model.eval()

classes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"]

import torchvision.transforms as transforms
from PIL import Image

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.ToTensor()
])

def predict(img):
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
    return classes[predicted.item()]

demo = gr.Interface(fn=predict, inputs=gr.Image(type="pil"), outputs="label",
                    title="Garment Classifier",
                    description="Upload a grayscale clothing image to classify.")

if __name__ == "__main__":
    demo.launch()
