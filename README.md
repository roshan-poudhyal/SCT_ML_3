# 🐶🐱 Dog vs Cat Classifier — Task 3 [SVM + ResNet18 + Streamlit]

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Built%20With-Streamlit-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Project-Complete-brightgreen)
![Model](https://img.shields.io/badge/Model-SVM%20%2B%20ResNet18-blueviolet)

> ✅ Task 3 of Internship Project — AI-Powered Image Classifier for Dogs vs Cats  
> 🎯 Objective: Build a production-ready ML model using **SVM** on top of **ResNet18 features** and deploy using **Streamlit**.

---

## 📸 Demo

<img src="https://github.com/your-username/dog-vs-cat-classifier/blob/main/demo.gif" width="700"/>

> _Upload an image. Let the AI guess if it's a **Dog 🐶** or a **Cat 🐱** with confidence._

---

## ✨ What I Did in Task 3

✅ Built a **custom image classifier** that:

- Uses **PyTorch’s ResNet18** to extract high-quality features
- Trains a lightweight **Support Vector Machine (SVM)** on extracted features
- Ignores corrupted or unreadable images from the dataset
- Shows a **confusion matrix** with custom color styling
- Saves and reloads the model and features using `joblib` and `numpy`
- Creates an **interactive Streamlit app** with:
  - Image upload
  - Instant prediction + confidence score
  - Misclassified image viewer
  - CSV export of results

---

## 🛠️ Tech Stack

| Component      | Library          |
|----------------|------------------|
| 🧠 Feature Extractor | `torchvision.models.resnet18` |
| 📈 Classifier | `sklearn.svm.SVC` |
| 📊 Visualization | `matplotlib`, `seaborn` |
| 🖼️ Image I/O | `Pillow (PIL)` |
| 🌐 Web UI | `Streamlit` |
| 💾 Model Save/Load | `joblib`, `numpy` |

---

## 🔍 Dataset

**Microsoft PetImages** (via Kaggle)  
- 2 folders: `Dog` and `Cat`
- Removed unreadable images during preprocessing

---

## 🚀 How to Run

### 📦 Installation

```bash
git clone https://github.com/your-username/dog-vs-cat-classifier.git
cd dog-vs-cat-classifier
pip install -r requirements.txt
