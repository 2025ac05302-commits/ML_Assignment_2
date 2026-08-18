import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier


DATA_FILE = "../test_data.csv"

df = pd.read_csv(DATA_FILE)

# Remove unnamed columns
df = df.drop(
    columns=[col for col in df.columns if col.lower().startswith("unnamed")],
    errors="ignore"
)

target_col = "diagnosis"

# Remove identifier
drop_cols = [col for col in ["id", "ID"] if col in df.columns]

X = df.drop(columns=[target_col] + drop_cols)
y = df[target_col].map({"M": 1, "B": 0})

# Keep the same split for every model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

models = {
    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "decision_tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "knn": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),

    "naive_bayes": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB())
    ]),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# Train and save all models
for model_name, model in models.items():

    model.fit(X_train, y_train)

    model_path = f"{model_name}.joblib"

    joblib.dump(model, model_path)

    print(f"{model_name} saved.")

# Save ONLY the held-out test data
test_data = X_test.copy()
test_data[target_col] = y_test.map({
    1: "M",
    0: "B"
})

test_data.to_csv(DATA_FILE, index=False)

print("\nTraining completed successfully.")
print("Test data saved to:", DATA_FILE)
print("Test data shape:", test_data.shape)