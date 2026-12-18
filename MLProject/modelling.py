import os
import sys
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

data_path = sys.argv[1] if len(sys.argv) > 1 else "../student_performance_preprocessing"

train_df = pd.read_csv(os.path.join(data_path, "train.csv"))
test_df = pd.read_csv(os.path.join(data_path, "test.csv"))

X_train = train_df.drop(columns=["GradeClass"])
y_train = train_df["GradeClass"]
X_test = test_df.drop(columns=["GradeClass"])
y_test = test_df["GradeClass"]

mlflow.sklearn.autolog(log_models=True)

with mlflow.start_run(run_name="random_forest_ci"):
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average="macro")

    mlflow.log_metric("test_accuracy", float(test_acc))
    mlflow.log_metric("test_f1_macro", float(test_f1))

    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {test_f1:.4f}")

print("Training complete.")
