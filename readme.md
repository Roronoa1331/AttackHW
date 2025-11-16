🏭 Casting Defect Detection + FGSM Attack

A small deep-learning project for detecting casting defects and evaluating model robustness using FGSM adversarial attacks.

📌 Project Overview

This project trains two image-classification models to detect OK vs Defective castings:

Custom CNN

Transfer Learning using Xception

It also includes a complete FGSM adversarial attack pipeline to test how easily the models can be fooled.

📂 Project Structure
project/
│
├── data/
│   └── images/                 # images used for FGSM attack
│
├── attack/
│   └── attack_riad.py          # FGSM attack script
│
└── README.md

🔧 Environment Setup

Your model was trained using TensorFlow 2.10 + Python 3.10.
To avoid load errors, use this environment:

1. Install Python 3.10
winget install Python.Python.3.10

2. Create virtual environment
py -3.10 -m venv venv_tf210
venv_tf210\Scripts\Activate.ps1

3. Install required packages
pip install tensorflow-cpu==2.10.0 numpy pandas pillow matplotlib seaborn scikit-learn

🚀 Training Models

Run the training pipeline:

python training/train_pipeline.py


Outputs include:

custom_cnn_model.h5

xception_transfer_model.h5

training curves

confusion matrices

model-performance comparison

⚡ Running the FGSM Attack

Place images inside:

data/images/


Run:

python attack/attack_fgsm.py


The script automatically:

Loads the model

Detects preprocessing

Runs FGSM

Saves results in data/images/:

adv_<filename>.png

fgsm_result.csv

attack_summary.txt

📊 Example Attack Summary
Total images: 50
Successful attacks: 31
Success rate: 0.62
Model robustness: moderate

✅ What This Project Demonstrates

Deep learning for defect detection

Transfer learning with Xception

Adversarial vulnerability (FGSM)

Automated reporting and visualization