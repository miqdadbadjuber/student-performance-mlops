import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess(df):
    df_clean = df.drop(columns=["StudentID"])
    X = df_clean.drop(columns=["GradeClass"])
    y = df_clean["GradeClass"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    num_cols = ["Age", "StudyTimeWeekly", "Absences", "GPA"]
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    return X_train, X_test, y_train, y_test, scaler


def save_results(X_train, X_test, y_train, y_test, scaler, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    X_train_out = X_train.copy()
    X_train_out["GradeClass"] = y_train.values
    X_train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)

    X_test_out = X_test.copy()
    X_test_out["GradeClass"] = y_test.values
    X_test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print(f"Saved preprocessing outputs to: {output_dir}")


if __name__ == "__main__":
    raw_df = load_data("Student_performance_data_.csv")
    X_tr, X_te, y_tr, y_te, fitted_scaler = preprocess(raw_df)
    save_results(X_tr, X_te, y_tr, y_te, fitted_scaler, "student_performance_preprocessing")
    print("Preprocessing complete.")
