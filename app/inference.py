import torch
from PIL import Image
from torchvision import transforms
from model.model import AlzheimerModel

# device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model load
model = AlzheimerModel()
model.load_state_dict(torch.load("model/alz_model.pth", map_location=device))
model.to(device)
model.eval()

# class names
classes = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

# preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# prediction function
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)

    idx = torch.argmax(probs, dim=1).item()
    label = classes[idx]
    confidence = probs[0][idx].item() * 100

    # full probability array (for graph)
    probs_list = probs.cpu().numpy()[0]

    return label, confidence, probs_list