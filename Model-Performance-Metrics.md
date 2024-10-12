# Overview of Model Performance/Error Metrics

## Regression

<details>
<summary><b>TBD</b></summary>

For example, but not limited to, the following:
- MAE vs MSE vs RMSE: when to use which (e.g. MSE penalizes outliers more than MAE)
- MAPE
- SMAPE
- MALE: mean-log-absolute-error

</details>

## Classification

### Confusion matrix

| \                   | Actual positives | Actual negatives |
|---------------------|------------------|------------------|
| Predicted positives | TP               | FP               |
| Predicted negatives | FN               | FN               |

- **Accuracy** = $\frac{𝑇𝑃+𝑇𝑁}{𝑇𝑃+𝐹𝑃+𝐹𝑁+𝑇𝑁}$ \
  Good measure when target variable classes are balanced

- **Precision** = $\frac{𝑇𝑃}{𝑇𝑃+𝐹𝑃} = \frac{TP}{ \text{predicted positives} }$ \
  Minimizes False Positives

- **Recall/Sensitivity** = $TPR = \frac{𝑇𝑃}{𝑇𝑃+𝐹𝑁} = \frac{𝑇𝑃}{ \text{actual positives}}$ \
  Minimizes False Negatives

- **Specificity** = $\frac{𝑇𝑁}{𝑇𝑁+𝐹𝑃} = \frac{𝑇𝑁}{\text{actual negatives}}$ \
  Minimizes False Positives (opposite of Recall: switch classes)

- **F1-score** = $2 \frac{ \text{Precision } \times \text{ Recall}}{\text{Precision } + \text{ Recall}}$ \
  Between 0 (worst) and 1 (best)

### AUC-ROC

**ROC:** Receiver operating characteristic curve
- True positive rate:  $TPR = \frac{𝑇𝑃}{𝑇𝑃+𝐹𝑁}$
- False positive rate:  $FPR = \frac{𝐹𝑃}{𝐹𝑃+𝑇𝑁}$
- ROC curve plots $FPR$ (x-axis) versus $TPR$ (y-axis) at different classification thresholds

The ROC curve starts at $(0,0)$ (for a decision-threshold of 1, i.e. all samples classified as 0) and ends at $(1,1)$ (for a decision-threshold of 0, i.e. all samples classified as 1).

**AUC-ROC:** Area under the ROC curve
- measures area under the ROC curve, the higher the better (between 0 and 1)
- represents the probability that a random positive example is positioned to the "right" of a random negative example
- it's scale invariant and classification-threshold invariant

<details>
<summary><b>Random model AUC-ROC</b></summary>
Consider a random model that outputs confidences following a uniform distribution in $[0, 1]$.
In this case, at threshold $t \in [0, 1]$

- $\text{TPR}(t) = \frac{TP}{\text{actual positives}} = \frac{(1-t)P}{P} = 1-t$
- $\text{FPR}(t) = \frac{FP}{\text{actual negatives}} = \frac{predicted pos. - TP}{N - P} = \frac{(1-t)N - (1-t)P}{N-P} = 1-t$ 

Hence, at threshold $t$ the ROC curve plots a point at $(1-t, 1-t)$, leading to a diagonal line and AUC-ROC of $\frac{1}{2}$.
</details>

### AUC-PR

Area under the precision-recall curve, a.k.a. average precision score, see [sklearn.metrics.average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

In the precision-recall curve, the x-axis represents the recall and the y-axis the precision, at different decision-thresholds.
The goal is to maximize both.

For a decision-threshold of 1 (i.e. all samples classified as 0) the precision is technically undefined, whereas the recall is 0: 
Here, we extend the curve to the left using a constant whose value is the first well-defined precision for the largest threshold $t < 1$.
The precision-recall curve ends at $(1, \frac{\text{P}}{\text{N}})$  (for a decision-threshold of 0, i.e. all samples classified as 1), where $P$ is the number of actual positive samples and $N$ is the total number of samples.

<details>
<summary><b>Random model AUC-PR</b></summary>
Consider a random model that outputs confidences following a uniform distribution in $[0, 1]$.
In this case, at threshold $t \in [0, 1]$

- $\text{precision}(t) = \frac{TP}{\text{predicted positives}} = \frac{(1-t)P}{(1-t)(P+N)} = \frac{P}{P+N}$
- $\text{recall}(t) = \frac{TP}{\text{actual positives}} = \frac{(1-t)P}{P} = 1-t$ 

Hence, at threshold $t$ it plots a point at $(1-t, \frac{P}{P+N})$, leading to a horizontal line and AUC-PR of $\frac{P}{P+N}$.
</details>


### AUC-ROC vs. AUC-PR

1. Class imbalance:
  - ROC-AUC tends to be less sensitive to class imbalance compared to AUC-PR.
  - AUC-PR is generally recommended when dealing with highly skewed class distributions, especially when the positive class is rare.

2. Cost considerations:
  - If false positives and false negatives have similar costs, ROC-AUC may be more appropriate as it considers true positive rate and false positive rate equally.
  - If minimizing false positives or false negatives is particularly important, AUC-PR may be more suitable as it focuses on precision and recall, which directly relate to false positives and false negatives, respectively.

### Log-loss / binary cross-entropy 

Reference: [sklearn.metrics.log_loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html)

If we estimate probabilities $𝑝(𝑥_𝑖)$ for examples $(𝑥_𝑖, 𝑦_𝑖)$

$$−\frac{1}{N} \sum_{𝑖=1}^𝑁{ \left[ 𝑦_𝑖 𝑙𝑜𝑔(𝑝(𝑥_𝑖))+(1−𝑦_𝑖) 𝑙𝑜𝑔 (1−𝑝(𝑥_𝑖)) \right] }$$


