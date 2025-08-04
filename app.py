import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import joblib
from PIL import Image

# Load trained SVM model
clf = joblib.load("svm_cat_dog_model.pkl")

# Load ResNet18 feature extractor
resnet18 = models.resnet18(pretrained=True)
feature_extractor = torch.nn.Sequential(*list(resnet18.children())[:-1])
feature_extractor.eval()

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Extract features from uploaded image
def extract_features(img):
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = feature_extractor(img_tensor).squeeze().numpy()
    return features.reshape(1, -1)

# Streamlit UI
st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")
st.title("🐶🐱 Dog vs Cat Classifier (SVM + ResNet18)")
st.write("Upload an image and let the AI guess whether it's a dog or a cat!")

uploaded_file = st.file_uploader("📤 Upload a cat or dog image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # Load and display image
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Extract features and predict
        features = extract_features(img)
        pred = clf.predict(features)[0]
        prob = clf.predict_proba(features)[0]

        label = "Cat 🐱" if pred == 0 else "Dog 🐶"
        confidence = prob[pred] * 100

        st.markdown(f"### 🧠 Prediction: {label}")
        st.markdown(f"**Confidence:** {confidence:.2f}%")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")