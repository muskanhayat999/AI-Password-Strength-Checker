# AI Password Strength Checker Using Machine Learning

## 1. Project Overview

The AI Password Strength Checker is a machine-learning-based academic project that classifies password-related features into three categories: Weak, Medium, and Strong.

The application uses Python, Scikit-learn, Pandas, and Streamlit to provide an interactive interface for testing dummy password examples.

## 2. Project Objectives

- Understand how machine learning can be applied to password analysis.
- Extract useful features from password examples.
- Train and compare multiple classification algorithms.
- Build an interactive web application.
- Display understandable classification and feature analysis results.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Pytest

## 4. Machine Learning Algorithms

Three classification algorithms were compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Random Forest achieved the highest validation F1 score and was selected as the final model.

## 5. Dataset Description

The project uses a synthetically generated dataset containing 5,000 records and eight columns.

### Input Features

- length
- uppercase_count
- lowercase_count
- digit_count
- special_char_count
- repetition_ratio
- common_pattern_flag

### Target Column

- strength

The target contains three classes: Weak, Medium, and Strong.

## 6. Project Architecture

The project follows this general workflow:

Dataset Generation → Data Preprocessing → Model Training → Model Evaluation → Streamlit Application

## 7. Model Training and Evaluation

The dataset was divided into:

- Training dataset: 4,000 records
- Testing dataset: 1,000 records

The training dataset was further divided into training and validation subsets:

- Model training: 3,200 records
- Validation: 800 records

Random Forest was selected using validation performance.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 1.00 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 Score | 1.00 |

These results represent performance on the synthetic test dataset, not independently verified real-world password strength.

## 8. Application Features

- Password input field for dummy examples.
- Machine-learning-based classification.
- Weak, Medium, and Strong result indicators.
- Password feature extraction.
- Feature analysis table.
- Interactive Streamlit interface.
- Clear Result functionality.

## 9. Installation and Execution

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the application

```bash
streamlit run app/app.py
```

### Step 3: Run automated tests

```bash
python -m pytest testing/test_app.py -v
```

## 10. Project Structure

```text
AI-Password-Strength-Checker/
│
├── app/
│   └── app.py
│
├── data/
│   ├── password_features.csv
│   ├── train.csv
│   └── test.csv
│
├── models/
│   └── best_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── model_comparison.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── final_confusion_matrix.png
│   └── test_report.html
│
├── src/
│   ├── generate_dataset.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── eda.py
│
├── testing/
│   └── test_app.py
│
├── requirements.txt
└── README.md
```

## 11. Limitations

- The dataset is synthetically generated.
- Labels are generated using predefined rules.
- Model results should not be interpreted as proof of real-world password security.
- The application is an academic demonstration rather than a production security tool.

## 12. Future Improvements

- Use carefully sourced and appropriately licensed real-world password-strength datasets.
- Improve feature engineering.
- Evaluate generalization using independent datasets.
- Add additional password-security checks.
- Improve application usability and accessibility.

## 13. Conclusion

This project demonstrates the complete development workflow of a machine-learning classification application, from synthetic dataset generation and preprocessing to model training, evaluation, automated testing, and interactive deployment using Streamlit.

**Project:** AI Password Strength Checker Using Machine Learning

**Purpose:** Academic and educational demonstration.