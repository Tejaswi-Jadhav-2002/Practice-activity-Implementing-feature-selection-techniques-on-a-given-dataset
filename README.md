# Feature Selection using Backward Elimination, Forward Selection, and LASSO

## Overview

This project demonstrates three widely used **feature selection techniques** in machine learning:

* Backward Elimination
* Forward Selection
* LASSO (Least Absolute Shrinkage and Selection Operator)

The objective is to identify the most important features that contribute to predicting the target variable while removing redundant or insignificant features. Feature selection helps simplify machine learning models, reduce overfitting, improve computational efficiency, and enhance interpretability.

---

## Objectives

* Implement Backward Elimination using statistical significance (p-values).
* Implement Forward Selection based on model performance.
* Apply LASSO Regression for automatic feature selection.
* Compare different feature selection techniques.
* Improve model simplicity and predictive performance.
* Understand the advantages and limitations of each approach.

---

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Statsmodels

---

## Project Structure

```text
Feature-Selection-Techniques/
│
├── feature_selection.py
├── README.md
└── requirements.txt
```

---

## Dataset

The sample dataset predicts whether a student passes based on study habits and previous academic performance.

| Study Hours | Previous Exam Score | Pass |
| ----------- | ------------------- | ---- |
| 1           | 30                  | 0    |
| 2           | 40                  | 0    |
| 3           | 45                  | 0    |
| 4           | 50                  | 0    |
| 5           | 60                  | 0    |
| 6           | 65                  | 1    |
| 7           | 70                  | 1    |
| 8           | 75                  | 1    |
| 9           | 80                  | 1    |
| 10          | 85                  | 1    |

### Features

* **StudyHours**
* **PrevExamScore**

### Target Variable

* **Pass**

  * 0 = Fail
  * 1 = Pass

---

# Feature Selection Techniques

## 1. Backward Elimination

### Description

Backward Elimination begins with all available features and iteratively removes the least statistically significant feature until only important features remain.

### Workflow

1. Add an intercept (constant).
2. Train an Ordinary Least Squares (OLS) model.
3. Calculate p-values.
4. Remove the feature with the highest p-value (> 0.05).
5. Retrain the model.
6. Repeat until all remaining features are statistically significant.

Example:

```python
X = sm.add_constant(X)
model = sm.OLS(y, X).fit()
```

### Advantages

* Produces statistically significant models.
* Improves interpretability.
* Removes unnecessary variables.

### Limitations

* Computationally expensive for large datasets.
* Sensitive to multicollinearity.

---

## 2. Forward Selection

### Description

Forward Selection starts with an empty model and gradually adds the feature that most improves model performance.

### Workflow

1. Start with no features.
2. Test each remaining feature.
3. Add the best-performing feature.
4. Repeat until no further improvement occurs.

Example:

```python
selected_features = []
remaining_features = set(X.columns)
```

### Advantages

* Faster than backward elimination for datasets with many features.
* Builds compact models.
* Easy to understand.

### Limitations

* May overlook combinations of important features.
* Decisions made early cannot be reversed.

---

## 3. LASSO Regression

### Description

LASSO is a regularization technique that performs feature selection by shrinking less important feature coefficients toward zero.

Features with zero coefficients are automatically removed from the model.

### Workflow

1. Split the dataset.
2. Initialize the LASSO model.
3. Train the model.
4. Evaluate coefficients.
5. Remove features with zero coefficients.

Example:

```python
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)
```

### Advantages

* Automatic feature selection.
* Reduces overfitting.
* Works well with high-dimensional datasets.
* Improves model generalization.

### Limitations

* Requires tuning of the alpha parameter.
* May remove correlated but useful features.

---

## Model Workflow

```text
Load Dataset
      │
      ▼
Prepare Features
      │
      ▼
Apply Backward Elimination
      │
      ▼
Apply Forward Selection
      │
      ▼
Apply LASSO Regression
      │
      ▼
Compare Selected Features
      │
      ▼
Build Optimized Model
```

---

## Model Evaluation

The selected features can be evaluated using:

* R² Score
* Mean Squared Error (MSE)
* Regression Coefficients
* p-values (Backward Elimination)
* Selected Feature List
* LASSO Coefficients

These metrics help determine how effectively each feature selection method improves model performance.

---

## Comparison of Feature Selection Methods

| Technique            | Selection Method | Removes Features               | Best For                            |
| -------------------- | ---------------- | ------------------------------ | ----------------------------------- |
| Backward Elimination | Highest p-value  | Yes                            | Statistical analysis                |
| Forward Selection    | Best improvement | No (adds features)             | Small to medium datasets            |
| LASSO                | Regularization   | Yes (coefficients become zero) | Large and high-dimensional datasets |

---

## Benefits of Feature Selection

* Reduces overfitting
* Improves model accuracy
* Simplifies machine learning models
* Reduces training time
* Eliminates redundant features
* Improves interpretability
* Enhances generalization on unseen data

---

## Key Learning Outcomes

After completing this project, you will understand:

* Feature Selection Fundamentals
* Backward Elimination
* Forward Selection
* LASSO Regression
* Ordinary Least Squares (OLS)
* Statistical Significance Testing
* Regularization Techniques
* Model Optimization
* Improving Machine Learning Performance

---

## Applications

Feature Selection techniques are widely used in:

* Predictive Analytics
* Healthcare Diagnosis
* Financial Risk Analysis
* Customer Churn Prediction
* Credit Scoring
* Marketing Analytics
* Educational Performance Prediction
* Fraud Detection
* High-Dimensional Machine Learning

---

## Future Enhancements

* Apply the techniques to real-world datasets.
* Compare additional feature selection methods such as:

  * Recursive Feature Elimination (RFE)
  * Ridge Regression
  * Elastic Net
  * Principal Component Analysis (PCA)
* Perform hyperparameter tuning for LASSO.
* Integrate feature selection into a complete machine learning pipeline.
* Visualize feature importance using charts and correlation analysis.

---

## Conclusion

This project demonstrates three powerful feature selection techniques—Backward Elimination, Forward Selection, and LASSO Regression. Each method provides a different approach to identifying the most relevant features for a predictive model. By reducing unnecessary variables, these techniques improve model efficiency, interpretability, and generalization while minimizing overfitting.

---

## Author

**Tejaswi**
Salesforce Developer | AI/ML Enthusiast | Aspiring Data Scientist

---

## License

This project is licensed under the MIT License.
