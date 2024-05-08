## Activation Functions in Neural Networks

### Sigmoid Function (Logistic)

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

- Range: $(0, 1)$
- Properties: Smooth gradient, output values are normalized between 0 and 1. 
However, it suffers from the vanishing gradient problem, making it less suitable for deep neural networks.


### Hyperbolic Tangent (tanh)

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

- Range: $(-1, 1)$
- Properties: It also suffers from the vanishing gradient problem, but tends to produce stronger activation than the sigmoid function, especially for inputs away from zero.
  - Zero-centered: Can help in the optimization process, as it can prevent the gradients from becoming exclusively positive or negative, which may lead to more stable training dynamics.
    When gradients are exclusively positive or negative, weight updates during training tend to push all weights in the same direction.
    This can lead to oscillations or divergence in the optimization process, as the network may struggle to find an optimal solution. 
    By keeping the gradients balanced around zero, weight updates are more likely to be stable and converge towards the optimal solution.
  - Zero-centered activation functions allow for more effective weight initialization strategies.
    With exclusive positive or negative gradients, weights initialized to small values may lead to saturation or vanishing gradients, hindering learning. 
    However, with zero-centered activations, weights initialized closer to zero are less likely to cause saturation, leading to more stable training dynamics.


## Rectified Linear Unit (ReLU)

$$\text{ReLU}(x) = max(0, x)$$

- Range: $[0, + \infty)$
- Properties: Simple and computationally efficient. 
  It overcomes the vanishing gradient problem and accelerates the convergence of stochastic gradient descent (SGD). 
  However, ReLU units can suffer from the "dying ReLU" problem where neurons output zero for all inputs.
  - Dying ReLU can occur due to the following reasons:
    - Unsuitable learning rate: If the learning rate is too high, it can cause large updates to the weights during training. 
      This can lead to a situation where the gradients push the activations into the negative region of the ReLU function, causing neurons to become inactive.
    - Large negative biases or weights: In such cases, the weighted sum of inputs along with the bias may push the neuron's output (after applying ReLU) into the inactive region.


## Leaky ReLU

$$\text{Leaky ReLU}(x) = max(a x, x) \text{ for some constant } a < 1$$

The factor $a$ can either be a constant $<1$, or it can be learned during training ("Parametric ReLU").

- Range: $(-\infty, +\infty)$
- Properties: It addresses the dying ReLU problem by allowing a small, positive gradient when the input is negative, thus ensuring that neurons are not completely inactive.
- Negative $\alpha$: Theoretically feasible, however this is a less conventional choice and may complicate the interpretation of network behaviour and may make it harder to tune hyperparameters effectively.
  Introducing negative $\alpha$'s would result in positive outputs for negative inputs, introducing a different type of non-linearity.
  Furthermore, it would result in negative gradients for negative inputs, which could lead to different optimization behaviors compared to positive $\alpha$'s.

## Exponential Linear Unit (ELU)

$`\text{ELU}(x) = 
\begin{cases}
    x & \text{ if } x > 0\\
    \alpha(e^x - 1) & \text{ if } x \leq 0
\end{cases}   
`$

The factor $\alpha$ is typically a constant, but it can also be learned during training ("Parametric ELU").

- Range: $(-\alpha, +\infty)$
- Properties: ELU smooths the transition around zero by using an exponential function for negative inputs. 
It helps alleviate the vanishing gradient problem and can lead to faster convergence compared to ReLU.


## Scaled Exponential Linear Unit (SELU)

$`\text{SELU}(x) = \lambda \times
\begin{cases}
    x & \text{ if } x > 0\\
    \alpha(e^x - 1) & \text{ if } x \leq 0
\end{cases}   
`$

where $\lambda$ is a scaling constant, typically set to $\sqrt{\frac{1}{N}}$ where $N$ is the number of input to the layer.
This scaling factor helps to maintain the mean and variance of the input data, ensuring that the activations remain within a stable range throughout the network.

The SELU activation function has the unique property of self-normalization, meaning that the activations tend to preserve a stable mean and variance as they propagate through the network.
This property allows deep neural networks with many layers to be trained effectively without the need for additional normalization techniques like batch normalization.
