# AI Regression Comparison (Manual vs Library)

This project compares **manual (from-scratch)** implementations versus **library-based (scikit-learn)** implementations of:

- **Linear Regression**
- **Logistic Regression**

The objective is to analyze differences in:
- Model performance metrics
- Training time
- Convergence behavior of gradient descent
- Visual interpretability using Plotly

---

## Project Structure

```
ai_regression_comparison/
  README.md
  data/
    linear_1.csv
    linear_2.csv
    logistic_1.csv
    logistic_2.csv
  notebooks/
    00_generate_datasets.ipynb
    01_linear_regression.ipynb
    02_logistic_regression.ipynb
  results/
    linear_results_1.csv
    linear_results_2.csv
    logistic_results_1.csv
    logistic_results_2.csv
  report/
    REPORT.md
```

---

## Requirements

- Python 3.9 or higher
- JupyterLab or Jupyter Notebook

Python packages:
- numpy
- pandas
- plotly
- scikit-learn

Install dependencies:
```bash
pip install numpy pandas plotly scikit-learn
```

---

## How to Run the Project

### 1. Generate datasets
Run the notebook:
- `notebooks/00_generate_datasets.ipynb`

This creates four CSV datasets in the `data/` directory.

### 2. Linear Regression experiments
Run:
- `notebooks/01_linear_regression.ipynb`

This notebook:
- Implements linear regression manually using gradient descent
- Trains a scikit-learn LinearRegression model
- Compares metrics and training time
- Produces interactive Plotly visualizations

### 3. Logistic Regression experiments
Run:
- `notebooks/02_logistic_regression.ipynb`

This notebook:
- Implements logistic regression manually using gradient descent
- Trains a scikit-learn LogisticRegression model
- Compares classification metrics and training time
- Produces Plotly visualizations including decision boundaries

### 4. Final Report
Read the final analysis in:
- `report/REPORT.md`

---

## Metrics Used

### Linear Regression
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

### Logistic Regression
- Log Loss
- Accuracy
- Precision
- Recall
- F1 Score

---

## Key Learning Outcomes

- Feature scaling is essential for stable gradient descent
- Manual implementations provide insight into optimization mechanics
- Library implementations are faster and more numerically robust
- Dataset difficulty and noise significantly impact model performance

---

## Author

Sonny Nguyen  
GitHub Repository: https://github.com/17s-sonnynguyen/ai-regression-comparison
