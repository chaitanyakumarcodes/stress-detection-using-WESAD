# Wearable Stress Detection using Machine Learning & Deep Learning

> A complete stress recognition pipeline built on the **WESAD Dataset**, comparing classical machine learning models against a multimodal 1D CNN using physiological signals from wearable sensors.

---

## Overview

Stress has a significant impact on mental and physical health. Continuous monitoring using wearable devices enables early intervention without requiring manual self-reporting.

This project develops an end-to-end stress detection system using physiological signals collected from wearable sensors. Both traditional machine learning and deep learning approaches are evaluated under a **Leave-One-Subject-Out (LOSO)** validation strategy to measure real-world generalization.

The project explores:

* Exploratory Data Analysis
* Feature Engineering
* Random Forest
* XGBoost
* Multimodal 1D CNN
* Subject-independent evaluation
* Model comparison

---

# Project Pipeline

```text
                     WESAD Dataset
                           │
                           ▼
               Physiological Signals
        (EDA, BVP, TEMP, ACC, Labels)
                           │
                           ▼
                 Data Cleaning & Windowing
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
 Feature Extraction                 Raw Signal Windows
          │                                 │
          ▼                                 ▼
 Random Forest                      Multi-input 1D CNN
 XGBoost                            Signal-specific CNN Branches
          │                                 │
          └──────────────┬──────────────────┘
                         ▼
          Leave-One-Subject-Out Evaluation
                         ▼
         Accuracy • F1 Score • Confusion Matrix
```

---

# Repository Structure

```text
Stress-Detection/

│
├── stress-detection-s2-exploration.ipynb
│      Exploratory data analysis
│
├── stress-detection-random-forest-xgboost.ipynb
│      Feature engineering
│      Random Forest
│      XGBoost
│      Hyperparameter tuning
│
├── stress-detection-1d-cnn.ipynb
│      Deep Learning pipeline
│      Multi-input CNN
│
├── README.md
│
└── requirements.txt
```

---

# Dataset

This project uses the **WESAD (Wearable Stress and Affect Detection)** dataset.

The dataset contains synchronized physiological recordings collected from chest-mounted and wrist-mounted wearable devices.

Signals include:

### Wrist Sensors

* Electrodermal Activity (EDA)
* Blood Volume Pulse (BVP)
* Temperature
* Accelerometer

### Chest Sensors

* ECG
* EMG
* Respiration
* Temperature
* Accelerometer

This implementation focuses primarily on the wrist sensor modalities for wearable stress detection.

The synchronized `.pkl` files contain sensor streams grouped by subject along with protocol labels for baseline, stress, amusement, and meditation. 

---

# Architecture

## Overall System

```mermaid
flowchart LR

A[WESAD Dataset]

A --> B[Signal Extraction]

B --> C[EDA]
B --> D[BVP]
B --> E[Temperature]
B --> F[Accelerometer]

C --> G[Preprocessing]
D --> G
E --> G
F --> G

G --> H1[Feature Engineering]
G --> H2[Windowed Raw Signals]

H1 --> I1[Random Forest]
H1 --> I2[XGBoost]

H2 --> J[Multi-input 1D CNN]

I1 --> K[LOSO Evaluation]
I2 --> K
J --> K

K --> L[Performance Comparison]
```

---

## Deep Learning Architecture

```mermaid
flowchart TD

EDA --> CNN1

TEMP --> CNN2

BVP --> CNN3

ACC --> CNN4

CNN1 --> CONCAT

CNN2 --> CONCAT

CNN3 --> CONCAT

CNN4 --> CONCAT

CONCAT --> Dense128

Dense128 --> Dropout

Dropout --> Dense64

Dense64 --> Dropout2

Dropout2 --> Softmax
```

Each physiological modality is processed independently using dedicated 1D convolutional layers before feature fusion and classification.

---

## Machine Learning Pipeline

```mermaid
flowchart LR

Signals

↓

Feature Extraction

↓

Feature Matrix

↓

Random Forest
&
XGBoost

↓

Hyperparameter Optimization

↓

Leave-One-Subject-Out Cross Validation

↓

Evaluation Metrics
```

---

# Exploratory Data Analysis

The exploratory notebook includes:

* Distribution of physiological signals
* Class distribution
* Sensor visualization
* Data quality inspection
* Statistical summaries

---

# Models Implemented

## Random Forest

* Ensemble learning
* Balanced class weights
* LOSO validation
* Hyperparameter tuning using GridSearchCV

---

## XGBoost

* Gradient Boosted Decision Trees
* Randomized Search
* Multi-class classification
* LOSO evaluation

---

## Multimodal 1D CNN

Separate convolutional branches are created for:

* Electrodermal Activity
* Temperature
* Blood Volume Pulse
* Accelerometer

The learned representations are fused before classification.

Architecture highlights:

* Independent feature extraction
* Feature fusion
* Dense classifier
* Dropout regularization
* Softmax output

---

# Evaluation Strategy

Instead of random train-test splitting, this project uses:

## Leave-One-Subject-Out (LOSO)

For every iteration:

* Train on N−1 subjects
* Test on the unseen subject
* Repeat for every participant

This provides a realistic estimate of performance on completely unseen individuals.

---

# Evaluation Metrics

Models are compared using

* Accuracy
* Macro F1 Score
* Precision
* Recall
* Confusion Matrix

---

# Technologies Used

| Category        | Tools               |
| --------------- | ------------------- |
| Language        | Python              |
| ML              | Scikit-learn        |
| Deep Learning   | TensorFlow / Keras  |
| Boosting        | XGBoost             |
| Visualization   | Matplotlib, Seaborn |
| Data Processing | NumPy, Pandas       |

---

# Installation

```bash
git clone https://github.com/yourusername/stress-detection.git

cd stress-detection

pip install -r requirements.txt
```

---

# Running the Project

### Exploratory Analysis

```bash
jupyter notebook stress-detection-s2-exploration.ipynb
```

### Machine Learning

```bash
jupyter notebook stress-detection-random-forest-xgboost.ipynb
```

### Deep Learning

```bash
jupyter notebook stress-detection-1d-cnn.ipynb
```

---

# Future Improvements

* Transformer-based temporal models
* LSTM/BiLSTM architectures
* Real-time wearable inference
* Mobile deployment using TensorFlow Lite
* Explainable AI using SHAP and Grad-CAM
* Domain adaptation for cross-dataset generalization

---

# References

**WESAD: WEarable Stress and Affect Detection Dataset**

Philip Schmidt et al.

International Conference on Multimodal Interaction (ICMI 2018). Dataset description and synchronized multimodal recordings are documented in the accompanying WESAD README. 

This style of README is on par with strong open-source ML repositories and presents the project well to recruiters and hiring managers.
