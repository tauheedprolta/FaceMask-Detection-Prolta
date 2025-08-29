# 😷 Face Mask Detection System

A deep learning project to detect whether a person is wearing a face mask using **CNNs and transfer learning (InceptionV3, ResNet50)**.  
The project supports **image classification, real-time video detection, and a Streamlit web app interface**.

---

## 📌 Features
- Train a custom mask detector model (`train_mask_detector.py`)
- Detect masks on static images (`detect_mask_image.py`)
- Real-time detection using webcam/video (`detect_mask_video.py`)
- Streamlit-based web app (`app.py`)
- Pre-trained models included for quick testing

---

## 📂 Project Structure
```
face-mask-detection/
│── dataset/          # dataset (or link if too large)
│── models/           # trained model files
│   └── mask_detector.model
│── src/              # scripts for training & detection
│   ├── train_mask_detector.py
│   ├── detect_mask_image.py
│   ├── detect_mask_video.py
│   └── face_detector/
│── app/              # web app files (Streamlit/Flask)
│   ├── app.py
│   ├── css/
│   └── plot.png
│── requirements.txt  # dependencies
│── README.md         # project documentation
```

---

## ⚡ Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/face-mask-detection.git
cd face-mask-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Train Model
```bash
python src/train_mask_detector.py
```

### 2. Detect Mask on Image
```bash
python src/detect_mask_image.py --image images/sample.jpg
```

### 3. Detect Mask on Video/Webcam
```bash
python src/detect_mask_video.py
```

### 4. Run Web App
```bash
streamlit run app/app.py
```

---

## 📊 Results
- Training Accuracy: **XX%**  
- Validation Accuracy: **XX%**  
- ROC-AUC Score: **XX**  

📸 *Add screenshots of predictions & model training graphs here.*

---

## 🔮 Future Improvements
- Increase dataset size for better accuracy  
- Deploy model to cloud (Streamlit Cloud / Render)  
- Add mobile application support  

---

## 🛠️ Tech Stack
- **Python, OpenCV, NumPy, Pandas**
- **TensorFlow / Keras**
- **Transfer Learning (InceptionV3, ResNet50)**
- **Streamlit (for Web App)**

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
