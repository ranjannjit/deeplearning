# This script orchestrates the execution of other project scripts.

import os

project_path = '/content/drive/MyDrive/ColabNotebooks/fraud_detection_project/'
os.chdir(project_path)

print(f"Current working directory changed to: {os.getcwd()}")

print("\n--- Running Preprocessing Script ---")
os.system('python src/preprocessing.py')

print("\n--- Running Preprocessing Heatmap Script ---")
os.system('python src/preprocessing_heatmap.py')

print("\n--- Running Evaluation Script (if applicable) ---")
os.system('python src/evaluate.py') # Placeholder, update if evaluate.py needs specific args or output

print("\n--- Running Model Definition Script (if applicable) ---")
os.system('python src/model.py') # Placeholder, update if model.py needs specific args or output

print("\n--- Running Training Script ---")
os.system('python src/train.py')

print("\n--- All scripts executed via main.py ---")
