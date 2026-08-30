import os
import tkinter as tk
from tkinter import filedialog, messagebox
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from torchvision import transforms
from torchvision.models import efficientnet_b0

IMAGE_SIZE = 224
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Backup_best_efficientnet_fruit.pth")
CLASS_NAMES = ["fresh", "rotten"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])

def create_model():
    model = efficientnet_b0(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(num_features, 2))
    return model

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    model = create_model()
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

def predict_image(image_path, model):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    confidence, prediction = torch.max(probabilities, dim=1)
    predicted_class = CLASS_NAMES[prediction.item()]
    return predicted_class, confidence.item(), probabilities[0][0].item(), probabilities[0][1].item()

class FruitClassifierApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Fruit Freshness Classifier")
        self.root.geometry("800x750")
        self.root.resizable(False, False)
        self.current_image = None

        title = tk.Label(root, text="Fruit Freshness Classifier", font=("Arial", 26, "bold"))
        title.pack(pady=(25, 5))

        subtitle = tk.Label(root, text="Upload a picture of a fruit", font=("Arial", 14))
        subtitle.pack(pady=(0, 20))

        self.image_label = tk.Label(root, text="No image selected", width=50, height=20, relief="groove", font=("Arial", 14))
        self.image_label.pack(pady=10)

        select_button = tk.Button(root, text="Choose Fruit Image", command=self.choose_image, font=("Arial", 15, "bold"), padx=20, pady=10)
        select_button.pack(pady=15)

        self.result_label = tk.Label(root, text="", font=("Arial", 24, "bold"))
        self.result_label.pack(pady=15)

        self.confidence_label = tk.Label(root, text="", font=("Arial", 15))
        self.confidence_label.pack(pady=5)

        self.probability_label = tk.Label(root, text="", font=("Arial", 13))
        self.probability_label.pack(pady=5)

    def choose_image(self):
        file_path = filedialog.askopenfilename(title="Choose a fruit image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
        if not file_path:
            return
        try:
            image = Image.open(file_path).convert("RGB")
            display_image = image.copy()
            display_image.thumbnail((500, 400))
            self.current_image = ImageTk.PhotoImage(display_image)
            self.image_label.config(image=self.current_image, text="")
            predicted_class, confidence, fresh_probability, rotten_probability = predict_image(file_path, self.model)
            if predicted_class == "fresh":
                result_text = "FRESH"
                result_color = "green"
            else:
                result_text = "ROTTEN"
                result_color = "red"
            self.result_label.config(text=result_text, fg=result_color)
            self.confidence_label.config(text=f"Confidence: {confidence * 100:.2f}%")
            self.probability_label.config(text=f"Fresh: {fresh_probability * 100:.2f}%    |    Rotten: {rotten_probability * 100:.2f}%")
        except Exception as error:
            messagebox.showerror("Error", f"Could not classify this image.\n\n{error}")

def main():
    model = load_model()
    root = tk.Tk()
    FruitClassifierApp(root, model)
    root.mainloop()

if __name__ == "__main__":
    main()
