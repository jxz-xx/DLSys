# DLSys

A study archive for [Deep Learning Systems (10-714)](https://dlsyscourse.org/). The main project uses Needle to train an image classifier on CIFAR-10 and a language model on Penn Treebank.

## Coursework

- [Homework 4](hw4.ipynb) covers convolution, ResNet-9, recurrent networks, and LSTMs. The notebook follows the [course assignment](https://github.com/dlsyscourse/hw4).
- [Needle](python/needle/) implements automatic differentiation, neural network layers, and optimizers. The [native backends](src/) provide CPU and CUDA array operations.
- [Applications](apps/) contains the models and training loops. [Tests](tests/) cover tensor operations, datasets, and sequence models.
- [Homework 2](zfiles/hw2/) preserves earlier implementations of autograd, data loading, and neural network layers.

## Triton experiment

The [Triton extension](python/tri_cuda/) explores elementwise addition, subtraction, multiplication, and division. It uses PyCUDA to load PTX generated from [Triton kernels](python/tri_cuda/triton_ops/triton_code/).

## Local build

With Python, NumPy, pybind11, CMake, and a C++ compiler installed, run `make` from the repository root to build the native extensions. CMake also builds the CUDA backend when it finds a CUDA toolkit. The notebook includes the original course setup instructions for Colab.
