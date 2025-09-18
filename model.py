import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
file = "telecom_churn_dataset.csv"
df = pd.read_csv(file)

# Encode target (Churn: Yes/No -> 1/0)
df["Churn"] = LabelEncoder().fit_transform(df["Churn"])

# Select features
X = df[["tenure", "MonthlyCharges"]]
y = df["Churn"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM
svm_model = SVC(probability=True, kernel="linear", random_state=42)
svm_model.fit(X_train, y_train)

# Save model + scaler into pickle
with open("svm_churn_model.pkl", "wb") as f:
    pickle.dump((svm_model, scaler), f)

print("SVM churn model saved as svm_churn_model.pkl")

# -----------------------------
# Accuracy and Evaluation
# -----------------------------
# Make predictions on the test set
y_pred = svm_model.predict(X_test)

# Compute accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"SVM Model Accuracy: {accuracy*100:.2f}%")

# Detailed metrics
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
