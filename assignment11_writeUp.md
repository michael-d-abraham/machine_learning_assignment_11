# Assignment 11 

gitrepo: https://github.com/michael-d-abraham/machine_learning_assignment_11

## 1. Problem and Setup

The goal of this assignment is to predict **`churn_risk`** (0 = no churn, 1 = churn) using a SaaS customer dataset.

- The dataset includes both numeric and categorical features, with some missing values.
- We compare a **linear baseline model** to a **small neural network (MLP)**.

### Data Split
- 60% Train / 20% Validation / 20% Test
- Stratified split (same class distribution)
- Random seed = 42

### Preprocessing (fit on training data only)
- Numeric:
  - Median imputation
  - Standard scaling
- Categorical:
  - Mode imputation
  - One-hot encoding

This same preprocessing is used for both models to keep the comparison fair.

---

## 2. Models

### Baseline Model
- Logistic Regression (`max_iter=5000`)
- Linear model → cannot capture complex relationships

### MLP (Base)
- Architecture: `[32, 16]`
- Activation: ReLU
- Loss: BCEWithLogitsLoss
- Optimizer: Adam (lr = 0.001)
- Batch size: 64
- Early stopping (patience = 10)

### MLP (Variation)
- Same setup
- Only change: `[32, 16] → [64, 32]` (increased model size)

---

## 3. Validation Results

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|------|--------|---------|----------|--------|----|
| Logistic Regression | 0.651 | 0.684 | 0.616 | 0.333 | 0.433 |
| MLP [32,16] | 0.663 | 0.680 | 0.581 | 0.403 | 0.476 |
| MLP [64,32] | 0.675 | 0.684 | 0.586 | 0.429 | 0.495 |

### Key Takeaways
- MLP performs better than Logistic Regression on ROC-AUC
- Larger MLP ([64,32]) performs best overall
- Baseline has higher precision but very low recall
- MLP improves recall and F1 score

---

## 4. Training Dynamics

Training curves show:

- Training loss steadily decreases → model is learning
- Validation loss decreases early, then starts increasing

### Interpretation
- The model **converges early**
- After that, it begins to **overfit**
- This is shown by:
  - training loss going down
  - validation loss going up

Early stopping helps prevent excessive overfitting.

---

## 5. Controlled Variation

### What Changed
- Hidden layers: `[32,16] → [64,32]`

### What Stayed the Same
- Learning rate
- Optimizer
- Batch size
- Early stopping
- Preprocessing

### Result
- ROC-AUC improved from **0.663 → 0.675**
- Slight improvement in recall and F1

### Conclusion
- Increasing model size improved performance
- Shows that more capacity helped capture nonlinear patterns

---

## 6. Final Model and Test Results

### Selected Model
- MLP with `[64,32]` (best validation ROC-AUC)

### Test Results (evaluated once)

| Metric | Value |
|--------|------|
| Accuracy | 0.648 |
| Precision | 0.519 |
| Recall | 0.364 |
| F1 | 0.427 |
| ROC-AUC | 0.637 |

### Observation
- Test ROC-AUC is lower than validation (0.637 vs 0.675)
- This is normal and suggests slight overfitting

---

## 7. Reflection

- Logistic Regression is simple and interpretable but limited to linear relationships
- MLP can learn **nonlinear patterns**, which improved performance
- Neural networks require:
  - proper preprocessing
  - more tuning
  - careful training

- Increasing model size helped, but also increased risk of overfitting
- Early stopping was important for controlling training

---

## 8. Files

- `assignment11_part_a.py` — full implementation  
- `training_curves_mlp_base.png`  
- `training_curves_mlp_variation.png`  