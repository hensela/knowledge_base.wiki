## Model Calibration

In classification problems, calibration refers to the process of ensuring that the output confidences of a model reflect the true likelihood of the predicted outcomes.
Models may produce confidences that are poorly calibrated, meaning they are not reliable estimates of the true probabilities.

Let $`\left( x_i, y_i \right)_{i=1}^N`$ be a dataset consisting of $`N`$ samples from a joint distribution $\mathcal{D}(\mathcal{X}, \mathcal{Y})$, where for each sample $i$, $x_i \in \mathcal{X}$ is the input and $y_i \in \mathcal{Y}={1, 2, ..., K}$ is the ground-truth class.
Let $`\hat{p}_{i,y} = f(y | x_i)`$ be the confidence that a model $f$ predicts for a class $y$ on a given input $x_i$. 
The class that $f$ predicts for $x_i$ is computed as $`\hat{y}_i = \underset{y \in \mathcal{Y}}{\text{argmax }} \hat{p}_{i,y}`$ and the predicted confidence as $`\hat{p}_i = \underset{y \in \mathcal{Y}}{\text{max }} \hat{p}_{i,y}`$.

The model is said to be perfectly calibrated if
$$\mathbb{P} \left( \hat{y} = y | \hat{p} \right) = \hat{p}, \forall (x, y) \in \mathcal{D}$$

i.e. the probability of the predicted class is correct.

In multi-class classification problems there are also stricter notions of calibration, requiring each class confidence to be well-calibrated, not just the confidence of the predicted class.

Note: In practice it's impossible to measure model calibration exactly due to the continuous nature of $\hat{p}$ and only having finitely many samples.


## Calibration Assessment

### Visual Methods

#### Reliability Diagram

In a reliability diagram, the predicted confidences are divided into equal-length bins, and the average predicted confidence within each bin is plotted (x-axis) against the observed frequency of the outcome being positive (i.e. mean of the ground truth) within that bin (y-axis). 
A perfectly calibrated model would produce a reliability diagram where the points fall along the diagonal line. 

For a numeric error metric, a distance metric of the reliability curve to the ideal diagonal curve can be computed (e.g. sum of absolute differences).

#### Calibration Curves

This is similar to a reliability diagram, except that it separates a curve for the predicted confidences.

Similar as for the reliability diagram, the predicted confidences are sorted ascending and divided into equal-sized bins (x-axis).
Note that here the bins don't necessarily have the same length, but rather they contain (approximately) the same number of observations.
The corresponding ground truth values are sorted based on the predicted confidences as well, i.e. using the sorted indices of the predicted confidences.
On the y-axis, the average predicted confidence and ground truth within each bin is plotted, resulting in one curve for the predicted values and one curve for the ground truth values.
(The reliability diagram involves only the latter curve related to the ground truth values.)

To get a numeric error metric, a distance metric of the true and predicted calibration curve can be applied (e.g. sum of absolute differences).
The result then is equivalent to the AdaECE (see below).

### Expected Calibration Error (ECE)

The ECE is formally defined as the expected absolute difference between the model's confidence and its accuracy, i.e.:
$$ECE = \mathbb{E}_{\hat{p}} \left[ \left| \mathbb{P}(\hat{y} = y | \hat{p}) - \hat{p} \right| \right]$$

Since we only have finite samples, the ECE cannot in practice be computed using this definition. 
Instead, we divide the interval $[0, 1]$ into $M$ equispaced bins, where the $i^{\text{th}}$ bin is the interval $(\frac{i-1}{M}, \frac{i}{M}]$.
Denote:
- $B_i$ the set of samples with confidences belonging to the $i^{\text{th}}$ bin
- $A_i = \frac{1}{|B_i|} \sum_{j \in B_i} \mathbb{1}(\hat{y}_j = y_j)$ the _accuracy_ of bin $B_i$
- $C_i = \frac{1}{|B_i|} \sum_{j \in B_i} \hat{p}_j$ the average confidence of all samples in bin $B_i$

The ECE can be approximated as a weighted average of the absolute difference between the accuracy and confidence of each bin: 
$$ECE = \sum_{i=1}^M{ \frac{|B_i|}{N} \left| A_i - C_i \right| }$$

#### Maximum Calibration Error (MCE)

Similar to the ECE, the MCE is defined as the maximum absolute difference between the accuracy and confidence of each bin:
$$ECE =  \underset{i \in \{ 1, ..., M \} }{\text{max }} \left| A_i - C_i \right|$$

### Adaptive Expected Calibration Error (AdaECE)

One disadvantage of ECE is the uniform bin width. 
For a trained model, most of the samples lie within the highest confidence bins, and hence these bins dominate the value of the ECE.

For the AdaECE metric, the bin sizes are calculated so as to evenly distribute samples between bins, i.e. the bins $`\{ B_i \}_{i = 1,...,M }`$ are chosen such that $`\forall i,j: |B_i| = |B_j|`$.
Then:
$$AdaECE = \sum_{i=1}^M{ \frac{|B_i|}{N} \left| A_i - C_i \right| }$$

### Classwise Expected Calibration Error

The ECE metric only considers the probability of the predicted class, without considering the other scores in the softmax distribution in case of a multi-class problem. 
A stronger definition of calibration would require the probabilities of all the classes in the softmax distribution to be calibrated.
This can be achieved with a simple classwise extension of the ECE metric.

Denote:
- $K$ the number of classes
- $B_{ij}$ the set of samples where the confidence of the $j^{\text{th}}$ class is in the $i^{\text{th}}$ bin
- $A_{ij} = \frac{1}{|B_{ij}|} \sum_{k \in B_{ij}}{ \mathbb{1}(j = y_k) }$
- $C_{ij} = \frac{1}{|B_{ij}|} \sum_{k \in B_{ij}}{ \hat{p}_{kj} }$

Then:
$$ClasswiseECE = \frac{1}{K} \sum_{i=1}^M \sum_{j=1}^K{ \frac{|B_{ij}|}{N} \left| A_{ij} - C_{ij} \right| }$$


## References

- [Paper: Calibrating Deep Neural Networks using Focal Loss](https://proceedings.neurips.cc/paper/2020/file/aeb7b30ef1d024a76f21a1d40e30c302-Paper.pdf)
- [Medium: Metrics to Measuring Calibration in Deep-Learning](https://medium.com/codex/metrics-to-measuring-calibration-in-deep-learning-36b0b11fe816)
- [Paper: Measuring Calibration in Deep Learning](https://openaccess.thecvf.com/content_CVPRW_2019/papers/Uncertainty%20and%20Robustness%20in%20Deep%20Visual%20Learning/Nixon_Measuring_Calibration_in_Deep_Learning_CVPRW_2019_paper.pdf)
- [Blog: Confidence Calibration Problem in Machine Learning](https://dasha.ai/en-us/blog/confidence-calibration-problem-in-machine-learning)





