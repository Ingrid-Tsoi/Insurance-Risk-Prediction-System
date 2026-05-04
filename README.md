## 1. Project Overview

This project aims to develop a machine learning pipeline for predicting whether a policyholder will file a claim within the next six months. The problem is formulated as a binary classification task, with the target variable (OUTCOME) derived from structured tabular data.

Multiple models are trained and evaluated, and the best-performing model is selected and saved for prediction.

---

## 2. How to Run the Code

### 2.1 Requirements

Install the required Python libraries before running:

pip install numpy pandas scikit-learn xgboost joblib matplotlib

---

### 2.2 Training the Model

Run the training script:

python train.ipynb

Main steps performed:

* Load training dataset
* Perform feature engineering
* Split data into training and validation sets
* Apply preprocessing (imputation, scaling, encoding)
* Train multiple models with hyperparameter tuning:

  * Logistic Regression
  * Random Forest
  * Gradient Boosting (HistGradientBoosting)
  * XGBoost
* Evaluate models using Accuracy, Precision, Recall, and F1-score
* Select the best model based on F1-score
* Save the final model as:

final_model.pkl

---

### 2.3 Testing / Prediction

Run the testing script:

python test.ipynb

Main steps performed:

* Load trained model (final_model.pkl)
* Load test dataset (test.csv)
* Apply the same feature engineering as training
* Generate predictions
* If ground truth exists, compute evaluation metrics
* Save predictions to:

result.csv

---

## 3. Training Data Description

The training data is loaded from:

train.csv 

### 3.1 Target Variable

* OUTCOME: Binary classification label (e.g., 0 or 1)

### 3.2 Feature Types

#### Numerical Features

Examples include:

* ANNUAL_MILEAGE
* SPEEDING_VIOLATIONS
* PAST_ACCIDENTS
* DUIS
* CREDIT_SCORE

#### Categorical Features

* Any column with object/category dtype is treated as categorical
* Encoded using One-Hot Encoding

---

### 3.3 Feature Engineering

Additional features are created to improve model performance:

#### Ratio Features

* violations_per_mile
* accidents_per_mile
* duis_per_mile

#### Interaction Features

* speeding_x_accidents
* duis_x_accidents
* duis_x_speeding

#### Binary Indicators

* has_dui
* many_accidents
* high_mileage

#### Risk-Based Features

* risk_score (weighted combination of violations, accidents, DUIs)

#### Log Transformations

* log_mileage
* log_speeding

#### Credit Risk

* credit_risk = 1 / (CREDIT_SCORE + 1)

---

### 3.4 Data Preprocessing

#### Numerical Processing

* Missing values: KNN Imputation
* Scaling: StandardScaler (for Logistic Regression only)

#### Categorical Processing

* Missing values: Most frequent value
* Encoding: OneHotEncoder

---

### 3.5 Train/Validation Split

* 80% training, 20% validation
* Stratified sampling based on OUTCOME

---

## 4. Model Selection

Models evaluated:

* Logistic Regression (with elastic net regularization)
* Random Forest
* HistGradientBoostingClassifier
* XGBoost

Hyperparameter tuning is performed using GridSearchCV with:

* 5-fold cross-validation
* F1-score as the optimization metric

The best model is selected based on validation F1-score.

---

## 5. Output Files

* final_model.pkl → Saved trained model
* result.csv → Prediction results on test data

---

## 6. Notes

* Feature engineering must be consistent between training and testing.
* The pipeline ensures preprocessing is applied automatically.
* Class imbalance is handled in XGBoost using scale_pos_weight.

---
