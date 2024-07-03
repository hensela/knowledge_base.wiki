## DNN Model Tuning

### Epochs and Batch Size

DNN weights are optimized via stochastic gradient descent.
To learn optimal weights, the model typically needs to see all the training data multiple times.

- **Epoch:** Refers to one complete pass through the entire training dataset
- **Batch:** Refers to a single update of the model's weights, i.e. a single gradient descent step

Both the number of epochs and the batch size are hyperparameters to tune.

#### Tuning the number of epochs
In general, the longer the model is trained, the lower the loss on the training dataset.
However, at some point the loss on the validation dataset might stop decreasing or even start increasing in an overfitting scenario.

[[/images/dnn_tuning_training_validation_loss.png|Training vs. Validation Loss]]


Techniques to mitigate this problem:
- **Early stopping:** At the end of each epoch, calculate the validation loss and stop training training if it increases from one epoch to the next.
- **Checkpoint selection:** In some situations, DNNs are affected by the *double descent* problem, where initially, validation loss rises after having reached an local minimum, but then decreases again to a more optimal minimum.
Instead of early stopping, we can save a model's state after each epoch ("checkpoint") and after it's been trained for a set number of epochs, select the checkpointed model with the lowest validation loss.
The downside of checkpoint selection is that it's more costly than early stopping, due to the increased number of training epochs.
- **Regularization:** For a more well-behaved training process with a more stable decrease of both train and validation loss to a plateau, regularization can be applied.

#### Tuning the batch size

Trade-offs between small and large batch sizes:

| Factor                  | Small Batch Size                              | Large Batch Size                                  |
|-------------------------| --------------------------------------------- | ------------------------------------------------- |
| **Convergence speed**   | Potentially faster due to noise               | Can be slower due to stable gradients             |
| **Gradient estimation** | Noisy (more stochastic)                       | Stable (more accurate)                            |
| **Regularization**      | Acts as a regularizer (helps generalization)  | Less regularization (risk of overfitting)         |
| **Memory usage**        | Lower (but possibly inefficient hardware use) | Higher (but possibly more efficient hardware use) |
| **Learning rate**       | Typically lower                               | Can be higher                                     |

There is a trade-off between batch size and learning rate.
With a larger batch size and more stable gradient estimations, a larger learning rate can be used, which may increase training speed.
Techniques like learning rate schedules or adaptive learning rate methods can help balance this.
Typically, experimentation is necessary to find a good balance here.

#### References

- Machine Learning Design Patterns (2021, Lakshman, Robinson, Munn): Chapter 4, Design Pattern 12: Checkpoints



