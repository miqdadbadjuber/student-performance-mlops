<div align="center">

![Project Banner](assets/banner.png)

# Student Performance MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.19.0-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

</div>

Automated preprocessing, MLflow experiment tracking, and GitHub Actions CI validation for predicting 5-tier student grade categories (GradeClass: 0=A, 1=B, 2=C, 3=D, 4=F) across 2,392 student records in `Student_performance_data_.csv`.

## Repository Workflow

```text
Student_performance_data_.csv (2,392 rows, 15 columns)
   |
   v  python automate_preprocessing.py
student_performance_preprocessing/ (train.csv, test.csv, scaler.pkl)
   |
   v  cd MLProject && mlflow run . --env-manager=local -P data_path=../student_performance_preprocessing
MLProject/modelling.py (RandomForestClassifier + MLflow autolog + test metric logging)
   |
   v  .github/workflows/ci.yml (push to main / manual dispatch)
GitHub Actions Artifact (MLProject/mlruns/) + mlflow models build-docker image verification
```

Each push to main executes `automate_preprocessing.py` and `mlflow run` from scratch, uploads `MLProject/mlruns/` as a GitHub Actions workflow artifact rather than committing bot runs back to git history, and verifies Docker model packaging via `mlflow models build-docker`.

## Exploratory Analysis & GPA Leakage Ablation

Exploratory inspection in [student_performance_experiment.ipynb](student_performance_experiment.ipynb) shows class skew toward Grade F (50.6% of records vs 4.5% in Grade A) alongside strong correlation between Absences and GPA (r = -0.92), as well as GPA and GradeClass (r = -0.78).

<p align="center">
  <img src="assets/eda-summary.png" alt="Grade class counts, correlation heatmap, and absences vs GPA scatter" width="800">
</p>

Because final GPA directly reflects academic standing at end of term, the experiment benchmarks a regularized Random Forest classifier (150 trees, max depth 10, min samples leaf 3) both with and without GPA on the stratified 80/20 split (1,913 train / 479 test):

| Feature Scope | Train Accuracy | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: |
| All 13 features (GPA included, matches modelling.py) | 0.9320 | 0.9123 | 0.8127 |
| Early-warning subset (GPA excluded, 12 features) | 0.8866 | 0.7244 | 0.5289 |

With GPA present, `MLProject/modelling.py` reaches 0.9123 test accuracy and 0.8127 macro F1 (explicitly logged via `test_accuracy` and `test_f1_macro` alongside MLflow scikit-learn autologging). Removing GPA drops test accuracy to 0.7244, reflecting realistic early-semester predictive capacity before final grades arrive.

## Dataset Schema (`Student_performance_data_.csv`)

| Feature Group | Columns | Handling |
| :--- | :--- | :--- |
| Identifier | StudentID | Dropped prior to splitting |
| Scaled Numeric | Age, StudyTimeWeekly, Absences, GPA | Fit `StandardScaler` on train split only |
| Demographics & Activities | Gender, Ethnicity, ParentalEducation, Tutoring, ParentalSupport, Extracurricular, Sports, Music, Volunteering | Passed directly as numeric indicators |
| Target | GradeClass | Integer categories 0 (A) through 4 (F) |

## Local Pipeline Run

```bash
pip install -r requirements.txt
python automate_preprocessing.py
cd MLProject
mlflow run . --env-manager=local -P data_path=../student_performance_preprocessing
```

LICENSE: [MIT](LICENSE)
