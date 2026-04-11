from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    preds = (preds > 0.5).astype(int)

    print(classification_report(y_test, preds))