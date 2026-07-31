# Customer Churn Prediction Pipeline

## Project Overview

This project uses machine learning to predict whether a bank customer is likely to leave the bank.

The model analyses customer information such as credit score, age, geography, account balance, number of bank products, and account activity. It then predicts whether the customer is likely to:

* Stay with the bank
* Leave the bank

The project includes a complete machine-learning pipeline, a saved trained model, and an interactive Streamlit web application.

## Live Demo
- **Try the application here:** [Customer Churn Predictor](https://customer-churn-prediction-malekas.streamlit.app/)

---

## Project Workflow

```text
Customer Churn Dataset
          ↓
Data Cleaning
          ↓
Feature Selection
          ↓
Train-Test Split
          ↓
Data Preprocessing
          ↓
Machine Learning Models
          ↓
Model Evaluation
          ↓
Best Model Selection
          ↓
Save Model Using Joblib
          ↓
Streamlit Web Application
```

---

## Dataset

The dataset contains information about **10,000 bank customers**.

The target variable is:

```text
Exited

0 → Customer stayed with the bank

1 → Customer left the bank
```

The model uses the following features:

* Credit Score
* Geography
* Gender
* Age
* Tenure
* Account Balance
* Number of Products
* Credit Card Status
* Active Membership Status
* Estimated Salary

The following identifier columns were removed:

* `RowNumber`
* `CustomerId`
* `Surname`

These columns were removed because they do not provide meaningful information about customer behaviour.

---

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Joblib
* Streamlit
* Jupyter Notebook
* VS Code

---

## Machine-Learning Pipeline

The project uses Scikit-learn's `Pipeline` and `ColumnTransformer`.

### Numerical Features

Numerical features are processed using:

```python
StandardScaler()
```

### Categorical Features

Categorical features are processed using:

```python
OneHotEncoder(
    handle_unknown="ignore"
)
```

The preprocessing steps and machine-learning model are combined into one pipeline.

This ensures that new customer data is processed in the same way as the training data.

---

## Models Compared

The following machine-learning models were trained and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier

The models were compared using:

* Accuracy
* Precision
* Recall
* F1-score

The model with the highest F1-score was selected as the best model.

---

## Project Structure

```text
churn-pipeline/
│
├── app.py
├── customer_churn_pipeline.joblib
├── Churn_Modelling (1).csv
├── customer_churn_notebook.ipynb
├── requirements.txt
└── README.md
```

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Open the project folder

```bash
cd churn-pipeline
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

If Streamlit is not recognised, run:

```bash
python -m streamlit run app.py
```

The application should open in your browser.

---

## Streamlit Application

The application allows a user to enter customer information, including:

* Credit score
* Geography
* Gender
* Age
* Tenure
* Account balance
* Number of products
* Credit card status
* Active membership status
* Estimated salary

After clicking **Predict Churn**, the application displays:

* Whether the customer is predicted to stay or leave
* The estimated probability of customer churn

---

## Model Output

The model produces:

```text
Prediction: Customer is likely to stay

or

Prediction: Customer is likely to leave
```

It also provides an estimated churn probability.

Example:

Estimated churn probability: 94.62%


The probability is a model estimate based on patterns learned from the training data. It is not a guarantee that the customer will leave.

---

## Future Improvements

Possible improvements include:

* Hyperparameter tuning using `GridSearchCV`
* Cross-validation
* Handling class imbalance
* Adjusting the classification threshold
* Adding ROC-AUC evaluation
* Adding a confusion-matrix visualization
* Deploying the application online
* Adding model explainability using SHAP

---

## Author

**Maleka Shellton**

Aspiring Data Scientist | Machine Learning | Python | SQL | Power BI
