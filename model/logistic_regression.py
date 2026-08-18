import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


DATA_FILE = "../test_data.csv"
MODEL_FILE = "logistic_regression.joblib"

df = pd.read_csv(DATA_FILE)

# Remove unnecessary columns
df = df.drop(columns=[col for col in df.columns if col.lower().startswith("unnamed")], errors="ignore")

# Target
target_col = "diagnosis"

# Remove ID
drop_cols = [col for col in ["id", "ID"] if col in df.columns]

X = df.drop(columns=[target_col] + drop_cols)
y = df[target_col].map({"M": 1, "B": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

joblib.dump(model, MODEL_FILE)

# Save the common test dataset
test_df = X_test.copy()
test_df[target_col] = y_test.map({1: "M", 0: "B"})
test_df.to_csv(DATA_FILE, index=False)

print("Logistic Regression model saved.")