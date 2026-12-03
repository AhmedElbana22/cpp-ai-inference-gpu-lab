#include "workbench/neural_network.hpp"

#include "workbench/tensor_ops.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace workbench
{

float activate(float value, ActivationType activation)
{
    switch (activation)
    {
    case ActivationType::ReLU:
        return value > 0.0F ? value : 0.0F;

    case ActivationType::Sigmoid:
        // Use an algebraically equivalent expression for negative inputs so
        // exp(-value) does not receive a large positive argument.
        if (value >= 0.0F)
        {
            const float exp_negative_value = std::exp(-value);
            return 1.0F / (1.0F + exp_negative_value);
        }
        else
        {
            const float exp_value = std::exp(value);
            return exp_value / (1.0F + exp_value);
        }

    case ActivationType::Tanh:
        return std::tanh(value);

    default:
        throw std::invalid_argument("Unsupported activation type.");
    }
}

Tensor applyActivation(const Tensor& tensor, ActivationType activation)
{
    std::vector<float> activated_values;
    activated_values.reserve(tensor.numel());

    for (const float value : tensor.data())
    {
        activated_values.push_back(activate(value, activation));
    }

    return Tensor(tensor.shape(), std::move(activated_values));
}

float neuronForward(
    const Tensor& inputs,
    const Tensor& weights,
    float bias,
    ActivationType activation)
{
    const float weighted_sum = dot(inputs, weights) + bias;
    return activate(weighted_sum, activation);
}

}  // namespace workbench
