# 🍎 Fruit Image Classifier using CNN & Flask

A complete **end-to-end Deep Learning web application** that classifies fruit images using a **Convolutional Neural Network (CNN)** trained from scratch on the **Fruits-360 dataset**, and deployed through a **Flask web interface**.

---

# 📌 Project Overview

This project demonstrates the full **machine learning lifecycle**:

* Image dataset acquisition
* Data preprocessing & augmentation
* CNN model training from scratch
* Overfitting control using **Dropout & Early Stopping**
* Model evaluation with validation accuracy
* Deployment as an **interactive web application**

The system allows a user to:

➡ Upload a fruit image
➡ Run CNN prediction
➡ View **predicted fruit name + confidence score** in browser

---

# 🧠 Technologies Used

* **Python**
* **TensorFlow / Keras** → CNN training
* **Flask** → Web backend
* **HTML + CSS** → Frontend UI
* **NumPy & Pillow** → Image preprocessing
* **Git & GitHub** → Version control & hosting

---

# 📂 Dataset Details

### Dataset Used

**Fruits-360**

### Key Characteristics

* High-quality fruit images
* Clean white background
* Single fruit centered in frame
* Multiple fine-grained classes per fruit

### Dataset Size (approx.)

* **Total images:** ~90,000
* **Number of classes:** 100+ fruit categories
* **Training split used:** 80%
* **Validation split used:** 20%

---

# 🏗️ Model Architecture

A **custom CNN trained from scratch** (no pretrained weights):

**Layers:**

1. Conv2D (32 filters) + ReLU
2. MaxPooling
3. Conv2D (64 filters) + ReLU
4. MaxPooling
5. Conv2D (128 filters) + ReLU
6. MaxPooling
7. Flatten
8. Dense (128) + ReLU
9. Dropout (0.3) → reduces overfitting
10. Dense (Softmax output for multi-class classification)

---

# 🧪 Training Configuration

* **Image size:** 100 × 100
* **Batch size:** 32
* **Optimizer:** Adam
* **Loss function:** Sparse Categorical Crossentropy
* **Epochs:** Up to 20
* **Early stopping:** Enabled (prevents overfitting)
* **Data augmentation:**

  * Random flip
  * Rotation
  * Zoom

---

# 📊 Model Performance

### Final Results

* **Training Accuracy:** ~94%
* **Validation Accuracy:** **~97.3%**
* **Validation Loss:** ~0.06

### Interpretation

* High validation accuracy indicates **strong generalization**
* Dropout + augmentation successfully **controlled overfitting**

---

# ⚠️ Real-World Limitation

The model is trained on **studio-style images** from Fruits-360.

Real-world photos may differ due to:

* Background clutter
* Lighting variation
* Multiple fruits in one image

This difference is known as:

### **Domain Shift**

Future improvement involves **adding real-world images** to training.

---

# 🌐 Web Application Features

* Upload fruit image via browser
* Real-time CNN prediction
* Displays:

  * **Predicted fruit name**
  * **Confidence percentage**
* Clean, responsive UI

---

# 📁 Project Structure

```
fruit-classifier/
│
├── app/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── model/
│   ├── train.py
│   ├── fruit_model.h5
│   └── class_names.json
│
├── requirements.txt
└── README.md
```

---

# ▶️ How to Run the Project

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the model (optional)

```bash
python model/train.py
```

## 3. Run the Flask web app

```bash
cd app
python app.py
```

## 4. Open in browser

```
http://127.0.0.1:5000
```

---

# 🚀 Future Improvements

* Add **real-world fruit images** to reduce domain shift
* Convert to **mobile app (TensorFlow Lite)**
* Deploy on **cloud (Render / AWS / Azure)**
* Use **transfer learning** for higher robustness

---

# 🎓 Academic Relevance

This project demonstrates:

* Deep Learning fundamentals
* CNN architecture design
* Overfitting mitigation
* Model evaluation
* Full-stack ML deployment

Suitable for:

* **College mini / major project**
* **Machine Learning coursework**
* **Portfolio showcase**

---

# 👨‍💻 Author

**Mobashshar Faiz**
KIIT University

---

# 📜 License

This project is for **educational and academic use**.
