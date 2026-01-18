# Manual vs Imported Regression Models (Linear & Logistic)

## Project overview
This project compares **manual implementations** of Linear Regression and Logistic Regression (written from scratch using only basic Python/NumPy operations) against **imported implementations** using **scikit-learn**, across **four synthetic datasets**:

- **Linear regression:** `linear_1.csv`, `linear_2.csv`
- **Logistic regression:** `logistic_1.csv`, `logistic_2.csv`

For each dataset, we compare:
1. **Model quality** using standard metrics
2. **Runtime performance** using measured training time
3. **Visual behavior** (loss curves, prediction plots, confusion matrices, decision boundaries) produced with Plotly in the notebooks

---

## Experimental setup (what was kept consistent)
- Same feature columns (`x1`, `x2`) and target column (`y`).
- Same train/test split logic and seed.
- Same feature standardization (mean/std from training data applied to both train and test).
- Manual models trained with gradient descent (GD) for a fixed number of epochs.

> Note: scikit-learn typically uses optimized solvers written in compiled code (and may solve linear regression via a closed-form/least-squares routine), so runtime differences are expected.

---

## Results

### Linear regression results

#### Dataset: `linear_1.csv`
| Model | MSE | RMSE | MAE | R² | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| Manual GD | 1.068084 | 1.033481 | 0.809502 | 0.991884 | 0.054161 |
| Sklearn | 1.068084 | 1.033481 | 0.809502 | 0.991884 | 0.015368 |

#### Dataset: `linear_2.csv`
| Model | MSE | RMSE | MAE | R² | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| Manual GD | 9.934851 | 3.151960 | 2.123361 | 0.930906 | 0.058313 |
| Sklearn | 9.934851 | 3.151960 | 2.123361 | 0.930906 | 0.002251 |

**Interpretation (Linear):**
- The **manual GD model and scikit-learn model achieved identical metrics** on both linear datasets.
- This strongly suggests that the manual gradient descent implementation **converged successfully to the same optimum** that scikit-learn found.
- Runtime is where the main difference appears:
  - On `linear_1`, sklearn was ~**3.5× faster** (0.015s vs 0.054s).
  - On `linear_2`, sklearn was ~**26× faster** (0.002s vs 0.058s).
- The performance drop from `linear_1` to `linear_2` (MSE jumps from ~1.07 to ~9.93, R² drops from ~0.99 to ~0.93) matches expectations for a dataset with **more noise and outliers**.

---

### Logistic regression results

#### Dataset: `logistic_1.csv`
| Model | LogLoss | Accuracy | Precision | Recall | F1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Manual GD | 0.410137 | 0.8500 | 0.815789 | 0.861111 | 0.837838 | 0.269402 |
| Sklearn | 0.390402 | 0.8375 | 0.810811 | 0.833333 | 0.821918 | 0.032070 |

#### Dataset: `logistic_2.csv`
| Model | LogLoss | Accuracy | Precision | Recall | F1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Manual GD | 0.154367 | 0.9250 | 0.888889 | 0.941176 | 0.914286 | 0.226827 |
| Sklearn | 0.169835 | 0.9250 | 0.888889 | 0.941176 | 0.914286 | 0.009748 |

**Interpretation (Logistic):**
- On `logistic_1`, **manual GD achieved slightly higher accuracy and F1**, while sklearn achieved **slightly better (lower) log loss**.
  - Manual: higher classification metrics (0.85 accuracy vs 0.8375)
  - Sklearn: better probability calibration/log loss (0.390 vs 0.410)
- On `logistic_2`, both approaches achieved **identical classification metrics** (Accuracy/Precision/Recall/F1), but manual GD achieved **lower log loss**.
- Runtime differences are substantial:
  - `logistic_1`: sklearn ~**8× faster** (0.032s vs 0.269s)
  - `logistic_2`: sklearn ~**23× faster** (0.0097s vs 0.227s)

**Why you can see metric differences in logistic but not in linear:**
- Linear regression (with squared error) has a convex objective and scikit-learn can solve it very directly; your GD also converged to the same point.
- Logistic regression also has a convex objective, but:
  - different solvers (GD vs sklearn’s default solver) can converge to *slightly different* optima depending on stopping criteria, regularization defaults, and numerical behavior.
  - sklearn’s defaults may include regularization and solver-specific tolerance, which can shift log loss slightly while leaving accuracy similar.

---

## Key findings

### 1) Imported models are consistently faster
Across all datasets, scikit-learn is significantly faster (roughly **3× to 26×** on linear; **8× to 23×** on logistic).

**Reason:** sklearn uses highly optimized linear algebra (compiled code), and often better solvers than plain Python-level loops.

### 2) Manual implementations can match quality if trained properly
- Linear regression: manual GD matched sklearn exactly (metrics identical).
- Logistic regression: manual GD was competitive and sometimes better on accuracy/F1 or log loss, depending on dataset.

**Implication:** your manual code is correct and converging.

### 3) Dataset characteristics strongly affect results
- `linear_2` has much worse error metrics than `linear_1`, consistent with **added noise + outliers**.
- Logistic results vary by dataset difficulty and probability structure.

---

## Optimization notes (what you can do to improve manual training)

### A) Improve speed (runtime)
1. **Use early stopping**
   - Stop training when improvement in loss becomes tiny (e.g., change < 1e-6 for N checks).
2. **Vectorize everything** (you already mostly do)
   - Avoid Python loops over samples.
3. **Tune epochs**
   - If convergence happens early, fewer epochs reduces time a lot.

### B) Improve convergence stability (especially for GD)
1. **Learning rate tuning**
   - Try a small sweep like: `0.001, 0.01, 0.05, 0.1, 0.2`.
   - Symptoms:
     - too high → loss explodes/oscillates
     - too low → loss decreases very slowly
2. **Standardization is essential**
   - Without scaling, GD may converge slowly or fail.

### C) Improve robustness (linear regression with outliers)
1. **Use a robust loss (extension)**
   - Huber loss or MAE are less sensitive to outliers than MSE.
2. **Detect outliers**
   - Try clipping target values or removing extreme residual points (careful: only for experimentation).

### D) Improve logistic regression probability quality (log loss)
1. **Add L2 regularization (extension)**
   - Penalize large weights to reduce overconfidence and improve calibration.
2. **Tune the classification threshold**
   - Accuracy/F1 can improve if you adjust threshold away from 0.5.

---

## What to include from your Plotly visuals (for a strong final submission)
In your report, include screenshots or export links for these plots:

### Linear
- **Actual vs Predicted** scatter (manual vs sklearn)
- **Loss curve** (manual GD): shows convergence

### Logistic
- **Confusion matrices** (manual vs sklearn)
- **Loss curve** (manual GD)
- **Decision boundary** (manual vs sklearn)

---

## Conclusion
- **Accuracy/quality:** Manual implementations can match or closely compete with imported implementations when trained correctly.
- **Efficiency:** Imported implementations (scikit-learn) are dramatically faster due to optimized numerical solvers.
- **Best practical takeaway:**
  - Use manual implementations to understand the math and training behavior.
  - Use library implementations for real-world work where speed, stability, and solver quality matter.

---

## Appendix: raw results files used
- `linear_results_1.csv`
- `linear_results_2.csv`
- `logistic_results_1.csv`
- `logistic_results_2.csv`
