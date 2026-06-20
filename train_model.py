import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("dataset/final_credit_data.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# ==========================
# Encode Categorical Columns
# ==========================
encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = pd.Series(
        encoder.fit_transform(df[col].astype(str)),
        index=df.index,
    )

print("\nCategorical Encoding Completed!")

# ==========================
# Features and Target
# ==========================
X = df.drop("Risk", axis=1)
y = df["Risk"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================
# Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================
# Train Model
# ==========================
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ==========================
# Predictions
# ==========================
y_pred = model.predict(X_test)

# ==========================
# Evaluation Metrics
# ==========================
accuracy = float(accuracy_score(y_test, y_pred))
precision = float(precision_score(y_test, y_pred))
recall = float(recall_score(y_test, y_pred))
f1 = float(f1_score(y_test, y_pred))

print("\n========== RESULTS ==========")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

# ==========================
# Confusion Matrix
# ==========================
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================
# Classification Report
# ==========================
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================
# ROC-AUC Score
# ==========================
y_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC Score:", round(roc_auc, 4))
import joblib

# Save model
joblib.dump(model, "models/credit_scoring_model.pkl")

print("\nModel saved successfully!")
# ==========================
# Save Model
# ==========================
import joblib

joblib.dump(model, "models/credit_scoring_model.pkl")

print("\nModel saved successfully!")
print("Location: models/credit_scoring_model.pkl")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

# ==========================
# Confusion Matrix Graph
# ==========================
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

plt.title("Confusion Matrix")
plt.show()

# ==========================
# ROC Curve
# ==========================
RocCurveDisplay.from_estimator(model, X_test, y_test)

plt.title("ROC Curve")
plt.show()
with open("results.txt", "w") as f:
    f.write(f"Accuracy: {accuracy}\n")
    f.write(f"Precision: {precision}\n")
    f.write(f"Recall: {recall}\n")
    f.write(f"F1 Score: {f1}\n")
    f.write(f"ROC AUC: {roc_auc}\n")

print("Results saved successfully!")