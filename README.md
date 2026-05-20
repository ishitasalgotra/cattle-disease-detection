# 🐄 Smart Cattle Disease Detection System

An AI-powered cattle healthcare system that predicts and detects cattle diseases using:

* 🧠 Machine Learning
* 📸 YOLO Object Detection
* 🌐 Streamlit Web Application

The system allows farmers or veterinarians to:

* Predict diseases from symptoms
* Upload cattle images for disease detection
* Detect infected regions using bounding boxes
* View severity levels and recommendations
* Monitor prediction history

---

# 📌 Features

## ✅ Symptom-Based Disease Prediction

Uses Machine Learning to predict cattle diseases based on symptoms entered by the user.

## ✅ Image-Based Disease Detection

Uses YOLOv8 Object Detection to detect cattle diseases from uploaded images and highlight infected regions using bounding boxes.

## ✅ Multiple Algorithm Comparison

Compares multiple Machine Learning algorithms and automatically selects the best-performing model.

Algorithms compared:

* Random Forest
* Decision Tree
* SVM
* AdaBoost

## ✅ YOLO Disease Localization

Highlights disease-affected regions directly on cattle images using Computer Vision.

## ✅ Severity Analysis

Displays disease severity levels:

* Low
* Medium
* High
* Critical

## ✅ Recommendation System

Provides:

* Precautions
* Suggested medicines/actions
* Prevention tips

## ✅ Prediction History

Maintains session-based prediction history.

---

# 🛠️ Tech Stack

| Layer                | Technology      |
| -------------------- | --------------- |
| Frontend             | Streamlit       |
| Machine Learning     | Scikit-learn    |
| Computer Vision      | YOLOv8          |
| Data Processing      | Pandas, NumPy   |
| Visualization        | Matplotlib      |
| Model Storage        | Joblib, PyTorch |
| Programming Language | Python          |

---

# 🧠 Machine Learning Model

## Algorithms Evaluated

| Algorithm     | Accuracy |
| ------------- | -------- |
| Random Forest | 98%      |
| Decision Tree | 95%      |
| SVM           | 92%      |
| AdaBoost      | 89%      |

The best-performing model was automatically selected and saved for deployment.

---

# 🏆 Best Performing Models

## Symptom Prediction Model

### Random Forest Classifier

Used for symptom-based disease prediction.

### Why Random Forest?

* High accuracy
* Handles tabular symptom data efficiently
* Reduces overfitting
* Works well with binary symptom inputs

### ML Workflow

```text
Symptoms → Feature Vector → Random Forest → Disease Prediction
```

---

# 📸 Computer Vision Model

## YOLOv8 Object Detection

Used for image-based cattle disease detection and localization.

### Why YOLOv8?

* Real-time object detection
* Detects infected regions using bounding boxes
* Lightweight and fast
* Suitable for computer vision applications
* Better than simple image classification for lesion detection

### YOLO Workflow

```text
Cattle Image → YOLO Detection → Bounding Boxes → Disease Prediction
```

---

# 🧩 System Architecture

```text
                ┌──────────────────┐
                │   User Input     │
                │ Symptoms / Image │
                └────────┬─────────┘
                         ↓
                ┌──────────────────┐
                │ Streamlit UI     │
                └────────┬─────────┘
                         ↓
         ┌────────────────────────────┐
         │ If Image Uploaded?         │
         └────────────┬───────────────┘
                      │
          YES         │        NO
                      │
                      ↓
        ┌────────────────────────────┐
        │ YOLO Object Detection      │
        │ Disease Localization       │
        └────────────┬───────────────┘
                      │
                      ↓
        ┌────────────────────────────┐
        │ Bounding Boxes + Detection │
        └────────────┬───────────────┘
                      │
                      ↓
              ┌───────────────┐
              │ Final Result  │
              └──────┬────────┘
                     ↓
      ┌────────────────────────────┐
      │ Recommendations & Severity │
      └────────────────────────────┘
```

---

# 📂 Project Structure

```text
cattle-disease-project/
│
├── app.py
├── model_comparison.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── Training.csv
│
├── models/
│   └── symptom_model.pkl
│
├── yolo/
│   ├── train/
│   ├── valid/
│   ├── data.yaml
│   ├── train_yolo.py
│   └── test_yolo.py
│
├── runs/
│   └── detect/
│       └── train-4/
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone <repository-url>
cd cattle-disease-project
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

---

## 3. Activate Environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

Run the Streamlit app:

```bash
streamlit run app.py
```

The application will open in the browser:

```text
http://localhost:8501
```

---

# 📊 Dataset

The system uses:

* Symptom dataset (`Training.csv`)
* YOLO cattle disease image dataset

### Symptom Dataset Contains

* Fever
* Coughing
* Salivation
* Weight loss
* Swelling
* Ulcers
* Diarrhoea
* etc.

### Diseases Supported

* Mastitis
* Blackleg
* Foot-and-mouth
* Lumpy Skin Disease
* Anthrax
* Rabies
* Healthy
* etc.

---

# 🧪 Model Training

## Train ML Model

```bash
python train_model.py
```

This generates:

```text
models/symptom_model.pkl
```

---

## Generate Model Comparison Graph

```bash
python model_comparison.py
```

Displays comparison graph between ML algorithms.

---

## Train YOLO Model

```bash
python yolo/train_yolo.py
```

This generates trained YOLO weights inside:

```text
runs/detect/train-4/
```

---

# 📈 Prediction Workflow

## 🔹 ML Prediction Flow

```text
Symptoms → Machine Learning → Disease Prediction
```

## 🔹 Computer Vision Flow

```text
Cattle Image → YOLO Detection → Bounding Boxes → Disease Classification
```

---

# 🚨 Severity Levels

| Severity | Meaning                               |
| -------- | ------------------------------------- |
| Low      | Healthy or mild condition             |
| Medium   | Requires monitoring                   |
| High     | Serious disease risk                  |
| Critical | Immediate veterinary attention needed |

---

# 💡 Future Enhancements

* Real-time IoT sensor integration
* Mobile app deployment
* Cloud deployment
* Multi-language support
* Larger cattle disease dataset
* Real-time veterinary alerts
* Edge AI deployment for farms

---

# 🎯 Applications

* Smart Farming
* Veterinary Assistance
* Disease Monitoring
* Livestock Healthcare
* Rural Agriculture Support
* AI-based Farm Automation

---

# 📚 Algorithms Used

## Machine Learning

* Random Forest
* Decision Tree
* SVM
* AdaBoost

## Computer Vision

* YOLOv8 Object Detection

---



# 👩‍💻 Developed Using

* Python
* Streamlit
* Scikit-learn
* YOLOv8
* OpenCV
* Pandas
* NumPy
* Matplotlib

---

# 📌 Conclusion

The Smart Cattle Disease Detection System combines Machine Learning and YOLO-based Computer Vision to create an intelligent cattle healthcare platform.

The system helps in:

* Early disease detection
* Disease localization using bounding boxes
* Faster diagnosis
* Farmer assistance
* Improving livestock healthcare efficiency

This project demonstrates the practical application of Artificial Intelligence in smart agriculture and veterinary healthcare.
