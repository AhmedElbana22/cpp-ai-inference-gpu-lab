#ifndef WORKBENCH_NEURAL_NETWORK_HPP
#define WORKBENCH_NEURAL_NETWORK_HPP

#include "workbench/tensor.hpp"

namespace workbench
{

// Activation functions supported by the educational single-neuron module.
enum class ActivationType
{
    ReLU,
    Sigmoid,
    Tanh
};

// Applies one scalar activation function. Throws std::invalid_argument if the
// supplied enum value is not one of the supported activation types.
float activate(float value, ActivationType activation);

// Applies an activation independently to every element and preserves shape.
// The input tensor is not modified.
Tensor applyActivation(const Tensor& tensor, ActivationType activation);

// Computes dot(inputs, weights) + bias, then applies the selected activation.
// Both inputs and weights must be rank-1 tensors with equal lengths.
float neuronForward(
    const Tensor& inputs,
    const Tensor& weights,
    float bias,
    ActivationType activation);

}  // namespace workbench

#endif  // WORKBENCH_NEURAL_NETWORK_HPP
