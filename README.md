# Machine Learning Classification Models

## a. Problem Statement

The objective of this assignment is to implement multiple classification machine learning models on a selected classification dataset and evaluate their performance using different evaluation metrics.

The implemented models are demonstrated through an interactive Streamlit web application. The application allows users to upload test data, select a classification model, and view the model's evaluation results.

## b. Dataset Description

**Dataset Name:** Breast Cancer Wisconsin (Diagnostic) Dataset

**Dataset Source:** Kaggle

**Problem Type:** Binary Classification

**Number of Instances:** 569

**Number of Features:** 30

**Target Variable:** `diagnosis`

The target variable contains two classes:

* `B` — Benign
* `M` — Malignant

The dataset contains numerical features representing measurements derived from digitized images of breast mass samples. The identifier column is not used for model training.

The dataset satisfies the assignment requirement of having at least 500 instances and at least 12 features.

## c. GitHub Repository Link

**GitHub Repository:** https://github.com/2025ac05302-commits/ML_Assignment_2

The repository contains the complete source code, `requirements.txt`, `README.md`, test data, and saved model files as required in the assignment.

## d. Models Used

The following classification models were implemented on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor Classifier (kNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

The assignment requires evaluation using the following metrics:

* Accuracy
* AUC
* Precision
* Recall
* F1 Score
* Matthews Correlation Coefficient (MCC)

### Comparison Table

| ML Model Name            | Accuracy |    AUC | Precision | Recall |     F1 |    MCC |
| ------------------------ | -------: | -----: | --------: | -----: | -----: | -----: |
| Logistic Regression      |   0.9649 | 0.9960 |    0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree            |   0.9211 | 0.9448 |    0.9459 | 0.8333 | 0.8861 | 0.8299 |
| kNN                      |   0.9561 | 0.9823 |    0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes              |   0.9211 | 0.9891 |    0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest (Ensemble) |   0.9649 | 0.9942 |    1.0000 | 0.9048 | 0.9500 | 0.9258 |

### Observations on Model Performance

| ML Model Name            | Observation about model performance                                                                                                                                                                                   |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic Regression      | Logistic Regression achieved an accuracy of 0.9649 and the highest AUC of 0.9960. It also achieved a strong F1 score of 0.9512, indicating a good balance between precision and recall.                               |
| Decision Tree            | Decision Tree achieved an accuracy of 0.9211 and the lowest AUC of 0.9448 among the five models. Its recall of 0.8333 was also the lowest, indicating comparatively lower performance in identifying malignant cases. |
| kNN                      | kNN achieved an accuracy of 0.9561 with an AUC of 0.9823. Its precision of 0.9744 and recall of 0.9048 indicate strong and relatively balanced classification performance.                                            |
| Naive Bayes              | Naive Bayes achieved an accuracy of 0.9211. Although its AUC was relatively high at 0.9891, its accuracy, F1 score, and MCC were lower than those of Logistic Regression, kNN, and Random Forest.                     |
| Random Forest (Ensemble) | Random Forest achieved an accuracy of 0.9649 and the highest MCC of 0.9258. It also achieved the highest precision of 1.0000, while maintaining a strong F1 score of 0.9500 and AUC of 0.9942.                        |

### Overall Winner for your dataset?

**Random Forest (Ensemble)**

Random Forest is selected as the overall winner based on the combined evaluation results. It achieved the highest MCC score of **0.9258**, the highest precision of **1.0000**, and tied with Logistic Regression for the highest accuracy of **0.9649**.

Logistic Regression performed slightly better in AUC (**0.9960**) and F1 score (**0.9512**), but Random Forest provided the strongest overall performance across the evaluation metrics considered.
