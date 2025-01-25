## Classification: K-nearest neighbors (KNN)

<details>
<summary><b>Details</b></summary>

- Calculate distances between new input all the training data points
    - typically the *Mahalanobis* distance is used ($M$ is a positive definite matrix): $d_M(x,y) := \sqrt{(x-y)^TM(x-y)}$. This is the Euclidean distance for $M=id$.
- Sort the distances and determine the $𝑘$ nearest neighbors
- Analyze the category of those neighbors and assign the category for the new data point based on majority vote

**Issues:** KNN does not work well for high dimensional inputs due to the *curse of dimensionality*. The volume of space grows exponentially fast with the dimension, so one has to look far away in space to find nearest neighbors.

</details>


## Classification (Regression): Support Vector Machines (SVM)

<details>
<summary><b>Resources</b></summary>

- "The Elements of Statistical Learning" (Hastie, Tibshirani, Friedman), chapter 12
- ["A Practical Guide to Support Vector Classification"](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)
- Linear kernel: [sklearn.svm.LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
- More general implemention: [sklearn.svm.SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)
</details>

<details>
<summary><b>Idea</b></summary>

Solving a classification problem whose data is not linearly separable. 2 approaches:

1. Allow misclassifications
2. Find a non-linear boundary by constructing a linear boundary in a higher-dimensional transformed feature space

SVM can be adapted also for regression problems (as well as multiclass classification problems)
</details>

<details>
<summary><b>Option 1: Allow misclassifications</b></summary>

Set a "margin" that should ideally be achieved in the separation of the 2 classes. 
Penalize every training point that's within this margin (both on the correct side or on the wrong side of the separating line). 
This leads to a new constraint for the optimization objective.
The sensitivity (i.e. the size of this margin) can be specified. 
An infinite sensitivity corresponds to the linearly separable case, where a low sensitivity also takes into consideration data further away from the decision boundary. 
In this way, SVM can also make a better bias-variance tradeoff.
</details>

<details>
<summary><b>Option 2: Kernel methods</b></summary>

The idea is to lift the feature space up to a higher dimensional space by applying transformation functions. 
If $`\left\{ (x_i, y_i) \right\}_{i=1}^N`$ are the training data points and we have a transformation function $h$, 
then one can try to find a linear decision boundary for the higher-dimensional data $`\left\{ (h(x_i), y_i) \right\}_{i=1}^N`$.

To solve this for more complex transformations (to possibly infinite dimensionsal spaces), SVM relies on the kernel trick: 
Due to the mathematical formulation of the problem, one finds that we don't have to perform the actual feature transformations themselves (nor even specify the transformation function $h$), 
but rather the optimization problem to solve requires only knowledge of the kernel function $K(x, x') = \langle h(x), h(x') \rangle$ that computes the inner products in the transformed space.

Three popular choices for $K$ in the SVM literature are:

- $d \text{th}$-Degree polynomial:  $K(x, x') = (1+ \langle x, x' \rangle)^d$
- Radial basis:  $K(x, x') = exp(−\gamma ||x−x'||^2)$
- Neural network:  $K(x, x') = tanh( \kappa_1 \langle x, x' \rangle + \kappa_2)$
</details>


## Classification: Logistic Regression

<details>
<summary><b>Details</b></summary>

Training observations $`\left\{ (x^i,y^i) \right\}_{i=1}^N`$, each of which having $m$ features $x^i = \left( x_1^i,..., x_m^i \right) \in \mathbb{R}^m$.
We fit a linear regression model:

$$z_i = \theta_0 + \theta_1 x_1^i +...+ \theta_𝑚 x_m^i$$
 
Our prediction will be (sigmoid function):

$$h_{\theta} \left( x^i \right) = \frac{1}{1 + e^{−z_i}}$$

The cost function to use is the log-loss / binary cross-entropy:

$$J(\theta) = −\frac{1}{N} \sum_{i=1}^N{ \left[ y_i log( h_{\theta} (x^i)) + (1−y_i) log(1 − h_{\theta}(x^i) ) \right] }$$
 
We cannot use mean squared error as a loss function, as it's non-convex in this case and has many local minima.
</details>


## Classification: How to handle imbalanced classes

<details>
<summary><b>Details</b></summary>

**Danger of imbalanced classes:**

If accuracy is the performance metric, the model might end up predicting always the same class


**Strategies to address imbalanced classes:**

- Up-sample minority class
- Down-sample majority class
- Change performance metric (i.e. AUC or precision instead of accuracy)
- Penalize algorithms: Penalize miistakes on the minority class by an amount to how under-represented it is
- Tree-based algorithms: Hierarchical structure allows them to learn signals from both classes
- Data augmentation: Up-sample minority class by creating synthetic samples that slightly perturb feature values ([SMOTE](https://arxiv.org/pdf/1106.1813))
</details>


## Classification: Multi-class classification

<details>
<summary><b>Option 1: Algorithms that natively support multi-class</b></summary>

- K-nearest neighbors
- Tree-based
- Neural networks (with multiple neurons in the output layer)
- Naive Bayes
</details>

<details>
<summary><b>Option 2: Reduce to binary classification problem</b></summary>

- **One-vs-rest:** Train one classifier per class, with the samples of that class as positive samples and all others as negatives. 
Final class is the class of the classifier reports the highest confidence score.
  - Requires base classifiers to produce real-valued confidence score, rather than just class label
  - Problem 1: Even if original class distribution is balanced, each learner will see unbalanced distributions with more negatives
  - Problem 2: Scale of confidence values may differ between the binary classifiers
- **One-vs-one:** If there are $k$ classes, train  $𝑘(𝑘−1)/2$ binary classifiers, one for each pair of classes, trained only to distinguish these two classes. 
To make the final prediction, the class that got the most votes is chosen.
  - Problem: Ambiguities in case of same number of votes for different classes
</details>
