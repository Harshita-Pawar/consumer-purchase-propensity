import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("ecommerce_propensity_dataset.csv")

print("Dataset Shape:", df.shape)

target = "Purchase"

X = df.drop(columns=[target])
y = df[target]

categorical_cols = [
    "Gender",
    "Region",
    "Device_Type",
    "Product_Category",
    "Traffic_Source",
    "Weekend_Visit",
    "Loyalty_Member"
]

numerical_cols = [
    "Time_on_Site",
    "Pages_Viewed",
    "Cart_Additions",
    "Previous_Purchases",
    "Session_Duration",
    "Avg_Order_Value"
]

# One-hot encoding
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

feature_names = X.columns.tolist()

# Train-test split FIRST (fix leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling only numerical columns
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, "purchase_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(feature_names, "feature_names.pkl")

print("\nFiles Saved Successfully!")