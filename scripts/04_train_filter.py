"""Train the filter agent."""
import os
import json
import sys
# This tells Python to also look in the parent folder (the project root) for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay

# Import config to avoid hard-coded paths. 
# Check config.py to ensure MODELS_DIR and REPORTS_DIR exist and are named exactly like this.
import config 

def generate_fake_data(n_windows=1000, n_features=49):
    """Generate fake flow data of shape (n_windows, 10, n_features) with fake labels."""
    # Shape (n, 10, F) as strictly requested in the fake data rules
    fake_data = np.random.rand(n_windows, 10, n_features)
    fake_labels = np.random.randint(0, 2, size=n_windows)
    return fake_data, fake_labels

def find_best_threshold(model, X_val, y_val):
    """Find the threshold that maximizes the F1 score on the validation set."""
    probs = model.predict_proba(X_val)[:, 1]
    best_f1 = 0.0
    best_thresh = 0.5
    
    # Search for the best threshold
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            
    return best_thresh, best_f1

def train_filter():
    """Train filter agents, evaluate them, and save all required artifacts."""
    print("Generating fake data...")
    X_windows, y_windows = generate_fake_data(n_windows=1000, n_features=49)
    
    # The filter is flow-level, so we reshape (n, 10, F) to (n*10, F)
    n_windows, n_flows, n_features = X_windows.shape
    X_flows = X_windows.reshape(-1, n_features)
    y_flows = np.repeat(y_windows, n_flows)

    # Split data: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(X_flows, y_flows, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Exact parameters from the specification
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'GaussianNB': GaussianNB()
    }

    meta = {}
    comparison = []

    # Ensure output directories exist
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        # 1. Find best threshold on validation set
        best_thresh, best_val_f1 = find_best_threshold(model, X_val, y_val)

        # 2. Evaluate on test set using the chosen threshold
        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= best_thresh).astype(int)
        test_f1 = f1_score(y_test, test_preds, zero_division=0)
        cm = confusion_matrix(y_test, test_preds)

        # 3. Save model
        model_filename = f"filter_{name.lower()}.joblib"
        model_path = os.path.join(config.MODELS_DIR, model_filename)
        joblib.dump(model, model_path)

        # 4. Store metrics
        meta[name] = {
            "best_threshold": float(best_thresh),
            "val_f1": float(best_val_f1),
            "test_f1": float(test_f1),
            "model_path": model_path
        }

        comparison.append({
            "model": name,
            "threshold": float(best_thresh),
            "val_f1": float(best_val_f1),
            "test_f1": float(test_f1)
        })

        # 5. Plot and save confusion matrix
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.title(f"Confusion Matrix - {name}")
        cm_path = os.path.join(config.REPORTS_DIR, f"cm_{name.lower()}.png")
        plt.savefig(cm_path)
        plt.close()
        print(f"Saved confusion matrix to {cm_path}")

    # Save metadata and comparison CSV
    meta_path = os.path.join(config.MODELS_DIR, "filter_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)
    print(f"Saved metadata to {meta_path}")

    csv_path = os.path.join(config.REPORTS_DIR, "filter_comparison.csv")
    pd.DataFrame(comparison).to_csv(csv_path, index=False)
    print(f"Saved comparison to {csv_path}")
    print("Training complete!")

if __name__ == "__main__":
    train_filter()