## Autoencoders

### Overview

The Tranformer architecture has revolutionized NLP and is the key invention underlying modern large language models, such as GPT.
Rather than recurrent or convolutional structures, it relies entirely on the attention mechanism.
 
The core components of the Transformer architecture are:
- (Self-)Attention mechanism
- Encoder-Decoder structure

Additionally, transformers rely on embedding layers, coupled with positional encoding of input tokens.

### Architecture

- **Embedding layer with positional encoding:** Input tokens are embedded into a lower-dimensional space and a term accounting for their position in the input sequence is added. The embedding of input tokens considers one token at a time, no interactions between tokens are learned.
- **Encoder:** The encoder is composed of a stack of identical layers, each consisting of two main components:
  - **Multi-head self-attention:** The attentiion mechanism allows the model to learn the "context" of each token in relation to every other token The softmax function is applied to the output vector. The term "multi-head" relates to the fact that the attention mechanism is applied multiple times in parallel (in the same architecture but with separate trained weights) to the same input and the results are concatenated (i.e. the output vectors of the different heads are added up).
  - **Position-wise feed-forward network:** A "position" refers to the output vector of a single (embedded) token after applying the multi-head self-attention mechanism. Each position is fed through an independent multi-layer perceptron (i.e. we still get the same number of multidimensional vectors as are input to this stage, which is equal to the number of input tokens we started with).
- **Decoder:** The decoder also consists of a stack of identical layers, which are applied to the output sequence up until this point. Note that the goal of the model is to predict the next token, one at a time. Therefore, at training time, for a given complete output sequence care has to be taken to avoid target leakage from subsequent tokens following the intermediate token that is currently to be predicted.
  - **Masked multi-head self-attention:** Again, the model learns the "context" of each token in the output sequence with every other token. However, "masking" prevents attending to future tokens in the sequence during training, by setting attention logits of future tokens to minus infinity before applying softmax.
  - **Encoder-decoder attention:** This allows the decoder to attend to the encoder's output. Note that GPT is purely autoregressive and doesn't use this.
  - **Position-wise feed-forward network:** Same as in the encoder.

There are additional pieces in both the encoder and decoder, such as residual connections and layer normalization, to facilitate training.

Below, an illustration of the encoder architecture:

[[/images/transformer_encoder_architecture.png|Encoder Architecture]]

### Attention Mechanism

The attention mechanism is the core innovation of the Transformer architecture.
The scaled dot-product attention calculates attention scores using the query, key, and value matrices derived from the input data.

A single head of attention functions according to the following formula:

$$
\text{Attention}(Q, K, V) = \text{softmax} \left( \frac{Q K^T}{\sqrt{d_k}} \right) V
$$

- **Queries (Q):** Represent the current token for which the attention scores are calculated.
- **Keys (K):** Represent all tokens in the sequence against which each query's attention is calculated.
- **Values (V):** Contain the information on how to combine the original embedded token with all the attention scores.
- **$d_k$:** is the dimension of the key-query space ($k$ refers to the $k^{\text{th}}$ attention head). This is also known as the *context size*, i.e. the number of tokens to be considered at once in the attention mechanism. The factor $\frac{1}{\sqrt(d_k)}$ is helpful for numerical stability.

Parsing out the matrix multiplications in the attention mechanism: 
- A matrix of *query* weights $W_Q$ is learned and multiplied with each embedded token $E_i$, resulting in query vectors $Q_i$ (for $i = 1, ..., d_k$).
- Similarly, a matrix of *key* weights $W_K$ is learned and multiplied with each embedded token $E_i$, resulting in key vectors $K_i$.
- Note that if $d_e$ is the dimension of the embedding space, then both $W_Q$ and $W_K$ are of dimension $d_k \times d_e$.
- The dot product between each pair $E_i, K_j$ is computed and normalized by the factor $\frac{1}{d_k}$ (this is where masking is applied in the decoder).
- To each input token's output vector, the softmax function is applied.
- Similar to the query and key matrices, a matrix of *value* weights $W_V$ is learned and multiplied with each embedded token $E_i$, resulting in value vectors $V_i$. Note that $W_V$ is a square matrix of dimension $d_e \times d_e$ (in practice to avoid too many trainable weights, it is factorized into two smaller matrices of dimensions $d_e \times d_k$ and $d_k \times d_e$, respectively).
- For each embedded input token $E_i$, a weighted sum (weighted by the softmax'ed attention scores) of the value vectors is computed ($\Delta E_i$) and added to the original embedding $E_i$.

[[/images/attention_queries_keys.png|Attention: Queries and Keys]]
[[/images/attention_formula.png|Attention: Normalization and softmax]]
[[/images/attention_values.png|Attention: Values]]

The multi-head mechanism applies the above procedure multiple times in parallel, each time learning different query, key, and value matrices.
Adding results from multiple attention heads enables the model to jointly attend information from different representation subspaces.



### References

- Youtube: [But what is a GPT? Visual intro to transformers | Chapter 5, Deep Learning](https://www.youtube.com/watch?v=wjZofJX0v4M&pp=ygUlMyBibHVlIDEgYnJvd24gdHJhbnNmb3JtZXJzIGNoYXB0ZXIgMQ%3D%3D)
- Youtube: [Attention in transformers, visually explained | Chapter 6, Deep Learning](https://www.youtube.com/watch?v=eMlx5fFNoYc&pp=ygUlMyBibHVlIDEgYnJvd24gdHJhbnNmb3JtZXJzIGNoYXB0ZXIgMQ%3D%3D)


