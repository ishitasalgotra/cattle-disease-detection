# 🐄 Smart Cattle Disease Prediction System

An AI-powered cattle healthcare system that predicts cattle diseases using:

* 🧠 Machine Learning
* 📸 Computer Vision
* 🔗 Blockchain
* 🌐 Streamlit Web Application

The system allows farmers or veterinarians to:

* Predict diseases from symptoms
* Upload cattle images for disease detection
* View severity levels and recommendations
* Securely store predictions using blockchain

---

# 📌 Features

## ✅ Symptom-Based Disease Prediction

Uses Machine Learning to predict cattle diseases based on symptoms entered by the user.

## ✅ Image-Based Disease Detection

Uses Deep Learning (CNN) to detect diseases from uploaded cattle images.

## ✅ Multiple Algorithm Comparison

Compares multiple Machine Learning algorithms and automatically selects the best-performing model.

Algorithms compared:

* Random Forest
* Decision Tree
* SVM
* KNN

## ✅ Blockchain Storage

Stores prediction records securely using blockchain concepts.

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

| Layer                | Technology               |
| -------------------- | ------------------------ |
| Frontend             | Streamlit                |
| Machine Learning     | Scikit-learn             |
| Deep Learning        | TensorFlow / Keras       |
| CNN Architecture     | MobileNetV2              |
| Blockchain           | Custom Python Blockchain |
| Data Processing      | Pandas, NumPy            |
| Visualization        | Matplotlib               |
| Model Storage        | Joblib, H5               |
| Programming Language | Python                   |

---

# 🧠 Machine Learning Model

## Algorithms Evaluated

| Algorithm     | Accuracy |
| ------------- | -------- |
| Random Forest | 100%     |
| Decision Tree | 99.5%    |
| SVM           | 100%     |
| KNN           | 100%     |

The best-performing model was automatically selected and saved for deployment.

---

# 🏆 Best Performing Models

## Symptom Prediction Model

### Random Forest Classifier

Used for symptom-based disease prediction.

### Why Random Forest?

* High accuracy
* Handles medical tabular data efficiently
* Reduces overfitting
* Works well with binary symptom inputs

### ML Workflow

```text
Symptoms → Feature Vector → Random Forest → Disease Prediction
```

---

# 📸 Computer Vision Model

## CNN Architecture Used

### MobileNetV2

Used for image-based cattle disease detection.

### Why MobileNetV2?

* Lightweight architecture
* Fast prediction
* Suitable for real-time deployment
* Good classification accuracy

### Deep Learning Workflow

```text
Cattle Image → CNN → Disease Prediction
```

---

# 🔗 Blockchain Module

A lightweight blockchain implementation is used to securely store prediction records.

Each block contains:

* Prediction data
* Timestamp
* Previous hash
* Current hash

### Blockchain Benefits

* Tamper resistance
* Data integrity
* Transparent records
* Secure prediction history

---

# 🧩 System Architecture

```text
                ┌──────────────────┐
                │   User Input     │
                │ Symptoms + Image │
                └────────┬─────────┘
                         ↓
                ┌──────────────────┐
                │ Streamlit UI     │
                └────────┬─────────┘
                         ↓
        ┌────────────────────────────────┐
        │ Machine Learning Prediction    │
        │ Random Forest / SVM / KNN      │
        └────────────────┬───────────────┘
                         ↓
        ┌────────────────────────────────┐
        │ CNN Image Classification       │
        │ MobileNetV2                    │
        └────────────────┬───────────────┘
                         ↓
                ┌──────────────────┐
                │ Final Prediction │
                └────────┬─────────┘
                         ↓
         ┌────────────────────────────┐
         │ Recommendations & Severity │
         └────────────┬───────────────┘
                      ↓
         ┌────────────────────────────┐
         │ Blockchain Secure Storage  │
         └────────────────────────────┘
```

---

# 📂 Project Structure

```text
cattle-disease-project/
│
├── app.py
├── blockchain.py
├── model_comparison.py
├── requirements.txt
│
├── dataset/
│   ├── Training.csv
│   ├── healthy/
│   ├── lumpy/
│   └── foot-and-mouth/
│
├── models/
│   └── symptom_model.pkl
│
├── cv/
│   ├── cv_model.py
│   ├── train_cv_model.py
│   └── cv_model.h5
│
└── train_model.py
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
* Cattle disease image dataset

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
* Lumpy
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

## Train CNN Model

```bash
python cv/train_cv_model.py
```

This generates:

```text
cv/cv_model.h5
```

---

# 📈 Prediction Workflow

```text
User Inputs Symptoms + Uploads Image
                ↓
Streamlit Frontend
                ↓
Random Forest Prediction
                ↓
CNN Image Prediction
                ↓
Final Disease Detection
                ↓
Severity & Recommendations
                ↓
Blockchain Storage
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
* GPS-based cattle tracking
* Cloud deployment
* Mobile app integration
* Multi-language support
* Advanced blockchain ledger
* Real-time veterinary alerts
* Larger disease dataset

---

# 🎯 Applications

* Smart Farming
* Veterinary Assistance
* Disease Monitoring
* Livestock Healthcare
* Rural Agriculture Support
* AI-based Farm Automation

---

# 📚 Algorithms That Could Also Be Used

## Machine Learning Alternatives

* Decision Tree
* Naive Bayes
* KNN
* SVM
* XGBoost

## Deep Learning Alternatives

* ResNet50
* VGG16
* EfficientNet
* Custom CNN

---

# 📸 Application Screenshots

## Home Dashboard

(Add screenshot here)

## Disease Prediction Result

(Add screenshot here)

## Recommendation System

(Add screenshot here)

## Blockchain Record

(Add screenshot here)

## Model Comparison Graph

(Add screenshot here)

---

# 👩‍💻 Developed Using

* Python
* Streamlit
* TensorFlow
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Blockchain Concepts

---

# 📌 Conclusion

The Smart Cattle Disease Prediction System combines Machine Learning, Deep Learning, Blockchain, and Web Technologies to create an intelligent cattle healthcare platform.

The system helps in:

* Early disease detection
* Faster diagnosis
* Farmer assistance
* Secure medical record management
* Improving livestock healthcare efficiency

This project demonstrates the integration of AI and modern technologies in smart agriculture and veterinary healthcare.
