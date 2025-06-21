
# Federated Learning for Alzheimer's Disease Diagnosis 

This repository contains a comprehensive pipeline that applies **Federated Learning (FL)** for classifying MRI brain images to detect early signs of **Alzheimer’s Disease**. The system combines traditional machine learning models and deep learning (CNN) using **knowledge distillation** and **plasticity adaptation** to improve performance.

---

##  Key Features

- Custom PyTorch Dataset class for MRI image loading and preprocessing
- Support for multiple classical ML models: `RandomForest`, `SVM`, `KNN`, `Logistic Regression`, `MLP`
- Federated data partitioning across simulated nodes
- Central aggregation via an `Integrative Neural Network`
- CNN trained via **Knowledge Distillation** from classical ensemble
- Visualization of:
  - Training curves
  - Feature importance
  - Confusion matrix, ROC, PR curves, etc.
- Built-in logging and error tracing

---

##  Dataset Structure

Combined Dataset/
├── train/
│ ├── No Impairment/
│ ├── Very Mild Impairment/
│ ├── Mild Impairment/
│ └── Moderate Impairment/
├── test/
├── No Impairment/
└── Very Mild Impairment/


> Labels are internally mapped to binary classes:  
> `0` for No Impairment  
> `1` for Any Impairment

---

## ⚙️ Requirements

```bash
pip install -r requirements.txt

Recommended Libraries:
Python ≥ 3.8

torch ≥ 1.11

scikit-learn

OpenCV

matplotlib

seaborn

pandas

numpy
```


How to Run

python flower.py

All logs will be saved in federated_learning.log.
All output plots and evaluation metrics will be stored in the Federative/ directory.

Outputs:
The script automatically generates and saves the following visualizations:

Training Loss (CNN + IntegrativeNet)

Gradient Norms

Confusion Matrices

ROC Curves

Precision-Recall Curves

Feature Importance (for RF)

Model Metrics Table

Training Time Chart


Architecture Summary
Each local node trains a unique model type on its partitioned data

A central IntegrativeNet aggregates their learned parameters with adaptive plasticity

A CNN model learns from the integrative teacher via soft targets using Knowledge Distillation

Evaluated against a test dataset to measure real-world performance

Author
Salman Nawaz Malik
MSc Artificial Intelligence
University of Huddersfield
U2458467

Supervised by Dr. Nina Pardal

