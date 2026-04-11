import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Set TensorFlow to use CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

project_path = '/content/drive/MyDrive/ColabNotebooks/fraud_detection_project/'
os.chdir(project_path)

print(f"Current working directory changed to: {os.getcwd()}")

# Ensure plots directory exists
PLOTS_DIR = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)

# --- Data Loading and Preprocessing Functions (from src/preprocessing.py) ---
def load_data(path):
    return pd.read_csv(path)

def preprocess(df, test_size_ratio=0.3, random_state=42):
    X = df.drop("class", axis=1)
    y = df["class"]

    # Drop 'ip_address' as it causes extremely high dimensionality
    # and likely memory issues for the neural network if one-hot encoded.
    if 'ip_address' in X.columns:
        print("Warning: Dropping 'ip_address' to manage dimensionality for NN training.")
        X = X.drop('ip_address', axis=1)

    categorical_cols = X.select_dtypes(include=['object']).columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns

    if not categorical_cols.empty:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    if not numeric_cols.empty:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    return train_test_split(X, y, test_size=test_size_ratio, random_state=random_state)


# --- Main training execution block ---
if __name__ == "__main__":
    data_path = os.path.join('data', 'date_frauda_full_151k.csv')

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}. Please ensure the file is present.")
    else:
        print(f"Loading data from {data_path}...")
        df = load_data(data_path)
        print("Data loaded successfully.")

        print("Preprocessing data...")
        X_train, X_test, y_train, y_test = preprocess(df)

        print(f"Preprocessing complete. X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

        print("\n--- Class Distribution ---")
        print("Training set class distribution:")
        print(y_train.value_counts(normalize=True))
        print("\nTesting set class distribution:")
        print(y_test.value_counts(normalize=True))

        # --- Neural Network Model Training ---
        print("\n--- Training Neural Network Model ---")
        with tf.device('/CPU:0'): # Explicitly run on CPU
            nn_model = tf.keras.Sequential([
                tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
                tf.keras.layers.Dropout(0.3), # Added dropout for regularization
                tf.keras.layers.Dense(64, activation='relu'),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(32, activation='relu'),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(1, activation='sigmoid')
            ])

            nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

            # Train the model
            history = nn_model.fit(X_train, y_train, epochs=5, batch_size=15, validation_split=0.2, verbose=1)

            # Evaluate Neural Network
            print("\n--- Evaluating Neural Network Model ---")
            loss, accuracy = nn_model.evaluate(X_test, y_test, verbose=0)
            print(f"Test Loss: {loss:.4f}")
            print(f"Test Accuracy: {accuracy:.4f}")

            y_pred_proba_nn = nn_model.predict(X_test)
            y_pred_nn = (y_pred_proba_nn > 0.5).astype(int)

            print(f"NN Precision: {precision_score(y_test, y_pred_nn):.4f}")
            print(f"NN Recall: {recall_score(y_test, y_pred_nn):.4f}")
            print(f"NN F1-Score: {f1_score(y_test, y_pred_nn):.4f}")
            print(f"NN ROC AUC: {roc_auc_score(y_test, y_pred_proba_nn):.4f}")

            # Plot Confusion Matrix for NN
            cm_nn = confusion_matrix(y_test, y_pred_nn)
            disp_nn = ConfusionMatrixDisplay(confusion_matrix=cm_nn)
            fig, ax = plt.subplots(figsize=(6, 6))
            disp_nn.plot(cmap=plt.cm.Blues, ax=ax)
            plt.title('Neural Network Confusion Matrix')
            plt.savefig(os.path.join(PLOTS_DIR, 'nn_confusion_matrix.png'))
            plt.close()
            print(f"Neural Network Confusion Matrix saved to {os.path.join(PLOTS_DIR, 'nn_confusion_matrix.png')}")

            # Plot ROC Curve for NN
            fpr_nn, tpr_nn, _ = roc_curve(y_test, y_pred_proba_nn)
            plt.figure(figsize=(8, 6))
            plt.plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {roc_auc_score(y_test, y_pred_proba_nn):.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Neural Network ROC Curve')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(PLOTS_DIR, 'nn_roc_curve.png'))
            plt.close()
            print(f"Neural Network ROC Curve saved to {os.path.join(PLOTS_DIR, 'nn_roc_curve.png')}")

        # --- Logistic Regression Model Training (for comparison) ---
        print("\n--- Training Logistic Regression Model (for comparison) ---")
        lr_model = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
        lr_model.fit(X_train, y_train)

        # Evaluate Logistic Regression
        print("\n--- Evaluating Logistic Regression Model ---")
        y_pred_proba_lr = lr_model.predict_proba(X_test)[:, 1]
        y_pred_lr = lr_model.predict(X_test)

        print(f"LR Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
        print(f"LR Precision: {precision_score(y_test, y_pred_lr):.4f}")
        print(f"LR Recall: {recall_score(y_test, y_pred_lr):.4f}")
        print(f"LR F1-Score: {f1_score(y_test, y_pred_lr):.4f}")
        print(f"LR ROC AUC: {roc_auc_score(y_test, y_pred_proba_lr):.4f}")

        # Plot Confusion Matrix for LR
        cm_lr = confusion_matrix(y_test, y_pred_lr)
        disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr)
        fig, ax = plt.subplots(figsize=(6, 6))
        disp_lr.plot(cmap=plt.cm.Greens, ax=ax)
        plt.title('Logistic Regression Confusion Matrix')
        plt.savefig(os.path.join(PLOTS_DIR, 'lr_confusion_matrix.png'))
        plt.close()
        print(f"Logistic Regression Confusion Matrix saved to {os.path.join(PLOTS_DIR, 'lr_confusion_matrix.png')}")

        # Plot ROC Curve for LR
        fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_pred_proba_lr):.2f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Logistic Regression ROC Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(PLOTS_DIR, 'lr_roc_curve.png'))
        plt.close()
        print(f"Logistic Regression ROC Curve saved to {os.path.join(PLOTS_DIR, 'lr_roc_curve.png')}")

        print("\n--- Training and Evaluation Complete ---")
