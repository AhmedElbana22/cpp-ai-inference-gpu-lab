#include "workbench/neural_network.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

int checks_run = 0;
int failures = 0;

constexpr float kTolerance = 1.0e-5F;

void recordCheck(const std::string& description, bool passed)
{
    ++checks_run;

    if (passed)
    {
        std::cout << "[PASS] " << description << '\n';
    }
    else
    {
        ++failures;
        std::cout << "[FAIL] " << description << '\n';
    }
}

bool approximatelyEqual(float actual, float expected)
{
    return std::fabs(actual - expected) <= kTolerance;
}

bool tensorValuesApproximatelyEqual(
    const workbench::Tensor& tensor,
    const std::vector<float>& expected_values)
{
    if (tensor.data().size() != expected_values.size())
    {
        return false;
    }

    for (std::size_t index = 0; index < expected_values.size(); ++index)
    {
        if (!approximatelyEqual(tensor.data()[index], expected_values[index]))
        {
            return false;
        }
    }

    return true;
}

template <typename ExpectedException, typename Callable>
void expectException(const std::string& description, Callable&& operation)
{
    bool expected_exception_caught = false;

    try
    {
        operation();
    }
    catch (const ExpectedException&)
    {
        expected_exception_caught = true;
    }
    catch (...)
    {
        // A different exception type does not satisfy this test.
    }

    recordCheck(description, expected_exception_caught);
}

void testRelu()
{
    recordCheck(
        "ReLU maps negative values to zero",
        approximatelyEqual(
            workbench::activate(-2.0F, workbench::ActivationType::ReLU), 0.0F));
    recordCheck(
        "ReLU maps zero to zero",
        approximatelyEqual(
            workbench::activate(0.0F, workbench::ActivationType::ReLU), 0.0F));
    recordCheck(
        "ReLU preserves positive values",
        approximatelyEqual(
            workbench::activate(2.5F, workbench::ActivationType::ReLU), 2.5F));
}

void testSigmoid()
{
    recordCheck(
        "Sigmoid maps zero to one half",
        approximatelyEqual(
            workbench::activate(0.0F, workbench::ActivationType::Sigmoid), 0.5F));
    recordCheck(
        "Sigmoid produces the expected positive-input value",
        approximatelyEqual(
            workbench::activate(1.0F, workbench::ActivationType::Sigmoid), 0.7310586F));
    recordCheck(
        "Sigmoid produces the expected negative-input value",
        approximatelyEqual(
            workbench::activate(-1.0F, workbench::ActivationType::Sigmoid), 0.2689414F));

    const float large_positive =
        workbench::activate(1000.0F, workbench::ActivationType::Sigmoid);
    const float large_negative =
        workbench::activate(-1000.0F, workbench::ActivationType::Sigmoid);
    recordCheck(
        "Sigmoid remains finite for large-magnitude inputs",
        std::isfinite(large_positive) && std::isfinite(large_negative));
    recordCheck(
        "Sigmoid approaches the expected limits for large inputs",
        approximatelyEqual(large_positive, 1.0F) &&
            approximatelyEqual(large_negative, 0.0F));
}

void testTanh()
{
    recordCheck(
        "Tanh maps zero to zero",
        approximatelyEqual(
            workbench::activate(0.0F, workbench::ActivationType::Tanh), 0.0F));
    recordCheck(
        "Tanh produces the expected positive-input value",
        approximatelyEqual(
            workbench::activate(1.0F, workbench::ActivationType::Tanh), 0.7615942F));
    recordCheck(
        "Tanh produces the expected negative-input value",
        approximatelyEqual(
            workbench::activate(-1.0F, workbench::ActivationType::Tanh), -0.7615942F));
}

void testTensorActivation()
{
    const workbench::Tensor vector({3}, {-2.0F, 0.0F, 2.0F});
    const std::vector<float> vector_before = vector.data();
    const workbench::Tensor activated_vector =
        workbench::applyActivation(vector, workbench::ActivationType::ReLU);

    recordCheck(
        "Activation applies ReLU independently to vector elements",
        tensorValuesApproximatelyEqual(activated_vector, {0.0F, 0.0F, 2.0F}));
    recordCheck(
        "Vector activation preserves shape and rank",
        activated_vector.shape() == vector.shape() && activated_vector.rank() == 1);
    recordCheck(
        "Vector activation leaves its input unchanged",
        vector.data() == vector_before);

    const workbench::Tensor matrix({2, 2}, {-1.0F, 0.0F, 1.0F, 2.0F});
    const std::vector<float> matrix_before = matrix.data();
    const workbench::Tensor activated_matrix =
        workbench::applyActivation(matrix, workbench::ActivationType::Sigmoid);

    recordCheck(
        "Activation applies sigmoid to matrix elements",
        tensorValuesApproximatelyEqual(
            activated_matrix,
            {0.2689414F, 0.5F, 0.7310586F, 0.8807971F}));
    recordCheck(
        "Matrix activation preserves shape and rank",
        activated_matrix.shape() == matrix.shape() && activated_matrix.rank() == 2);
    recordCheck(
        "Matrix activation leaves its input unchanged",
        matrix.data() == matrix_before);
}

void testNeuronForward()
{
    const workbench::Tensor inputs({2}, {1.0F, 2.0F});
    const workbench::Tensor weights({2}, {0.5F, 0.25F});
    const std::vector<float> inputs_before = inputs.data();
    const std::vector<float> weights_before = weights.data();

    recordCheck(
        "Single-neuron forward pass returns the expected ReLU output",
        approximatelyEqual(
            workbench::neuronForward(
                inputs, weights, -0.5F, workbench::ActivationType::ReLU),
            0.5F));
    recordCheck(
        "Single-neuron forward pass returns the expected sigmoid output",
        approximatelyEqual(
            workbench::neuronForward(
                inputs, weights, -0.5F, workbench::ActivationType::Sigmoid),
            0.6224593F));
    recordCheck(
        "Single-neuron forward pass returns the expected tanh output",
        approximatelyEqual(
            workbench::neuronForward(
                inputs, weights, -0.5F, workbench::ActivationType::Tanh),
            0.4621172F));
    recordCheck(
        "Single-neuron forward pass leaves inputs and weights unchanged",
        inputs.data() == inputs_before && weights.data() == weights_before);
}

void testValidation()
{
    const workbench::Tensor short_inputs({2}, {1.0F, 2.0F});
    const workbench::Tensor long_weights({3}, {0.5F, 0.25F, 0.1F});
    const workbench::Tensor matrix({1, 2}, {1.0F, 2.0F});
    const workbench::Tensor vector({2}, {0.5F, 0.25F});

    expectException<std::invalid_argument>(
        "Neuron rejects input and weight vectors with incompatible lengths",
        [&short_inputs, &long_weights] {
            (void)workbench::neuronForward(
                short_inputs, long_weights, 0.0F, workbench::ActivationType::ReLU);
        });

    expectException<std::invalid_argument>(
        "Neuron rejects non-vector input tensors",
        [&matrix, &vector] {
            (void)workbench::neuronForward(
                matrix, vector, 0.0F, workbench::ActivationType::ReLU);
        });

    const auto unsupported = static_cast<workbench::ActivationType>(999);
    expectException<std::invalid_argument>(
        "Scalar activation rejects unsupported enum values",
        [unsupported] { (void)workbench::activate(1.0F, unsupported); });

    expectException<std::invalid_argument>(
        "Tensor activation rejects unsupported enum values",
        [&vector, unsupported] {
            (void)workbench::applyActivation(vector, unsupported);
        });

    expectException<std::invalid_argument>(
        "Neuron forward pass rejects unsupported activation values",
        [&short_inputs, &vector, unsupported] {
            (void)workbench::neuronForward(short_inputs, vector, 0.0F, unsupported);
        });
}

}  // namespace

int main()
{
    std::cout << "Running neural network fundamentals tests...\n\n";

    testRelu();
    testSigmoid();
    testTanh();
    testTensorActivation();
    testNeuronForward();
    testValidation();

    std::cout << "\nTest summary: " << (checks_run - failures) << '/' << checks_run
              << " checks passed.\n";

    if (failures != 0)
    {
        std::cout << failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All neural network fundamentals checks passed.\n";
    return 0;
}
