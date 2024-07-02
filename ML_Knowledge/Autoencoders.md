## Autoencoders

#### Overview

Autoencoders are a class of neural networks.
The idea behind their architecture is to map the input data into a lower-dimensional latent space representation ("encoder") and then let the model learn to reconstruct the output from this representation ("decoder").

#### Architecture

- **Encoder:** The encoder is essentially an embedding layer (can consist of multiple layers), mapping the high-dimensional input to a lower-dimensional space.
- **Bottleneck:** The lower-dimensional latent space to which the input data is mapped via the encoder is known as "bottleneck".
- **Decoder:** The decoder maps lower-dimensional representation back to a higher dimension, typically the same dimension as the original input.

The model is typically trained on some variant of reconstruction error, which forces the output to be as similar as possible to the input.

[[/images/autoencoder_architecture.png|Autoencoder Architecture]]


#### Applications

- **Non-linear dimensionality reduction:** Because the input is the same as the output, no additional labels are needed.
The encoder learns an optimal nonlinear dimension reduction of the input through the embedding.
Therefore, autoencoders can be used in hard ML problems as *auxiliary learning tasks*, that learn an embedding using a large amount of unlabeled data, which can then be applied to solve the actual problem for which much less labeled data may be available.
- **Generative modeling:** Once trained, autoencoders can generate new data samples similar to training data. In particular, *variational autoencoders* (VAEs) fall in this category. The idea behind VAEs is to introduce a probabilistic approach to encoding by learning the parameters of a probability distribution (typically Gaussian) representing the latent space.The loss function includes a term for reconstruction error and a regularization term (KL divergence) to ensure the learned distribution is close to a prior distribution.
- **Data denoising:** Denoising autoencoders add noise to the input data on purpose and are trained to recover the original noise-free data.

#### Challenges

- **Overfitting:** Autoencoders are prone to overfitting, especially when the latent space is too large or the model too complex. Regularization can help mitigate this issue.
- **Interpretability:** Latent-space representations may be difficult to interpret.
- **Scalability:** Very deep autoencoders can be computationally intensive to train.



#### References

- Machine Learning Design Patterns (2021, Lakshman, Robinson, Munn): Chapter 2, Design Pattern 2: Embeddings


