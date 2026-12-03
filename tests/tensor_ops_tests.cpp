#include "workbench/tensor_ops.hpp"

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

void testVectorAddition()
{
    const workbench::Tensor lhs({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor rhs({3}, {4.0F, 5.0F, 6.0F});
    const workbench::Tensor result = workbench::add(lhs, rhs);

    recordCheck(
        "Addition adds corresponding vector elements",
        tensorValuesApproximatelyEqual(result, {5.0F, 7.0F, 9.0F}));
    recordCheck(
        "Vector addition preserves the input shape",
        result.shape() == std::vector<std::size_t>{3});
}

void testMatrixAndHigherRankAddition()
{
    const workbench::Tensor lhs({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F});
    const workbench::Tensor rhs({2, 2}, {5.0F, 6.0F, 7.0F, 8.0F});
    const workbench::Tensor matrix_result = workbench::add(lhs, rhs);

    recordCheck(
        "Addition supports matrices with matching shapes",
        matrix_result.shape() == std::vector<std::size_t>{2, 2} &&
            tensorValuesApproximatelyEqual(matrix_result, {6.0F, 8.0F, 10.0F, 12.0F}));

    const workbench::Tensor volume_lhs({2, 1, 2}, {1.0F, 2.0F, 3.0F, 4.0F});
    const workbench::Tensor volume_rhs({2, 1, 2}, {10.0F, 20.0F, 30.0F, 40.0F});
    const workbench::Tensor volume_result = workbench::add(volume_lhs, volume_rhs);

    recordCheck(
        "Addition supports matching higher-dimensional tensor shapes",
        volume_result.shape() == std::vector<std::size_t>{2, 1, 2} &&
            tensorValuesApproximatelyEqual(volume_result, {11.0F, 22.0F, 33.0F, 44.0F}));
}

void testAdditionValidation()
{
    const workbench::Tensor lhs({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor different_shape({1, 3}, {4.0F, 5.0F, 6.0F});

    expectException<std::invalid_argument>(
        "Addition rejects tensors with incompatible shapes",
        [&lhs, &different_shape] { (void)workbench::add(lhs, different_shape); });
}

void testScalarMultiplication()
{
    const workbench::Tensor input({2, 2}, {1.0F, -2.0F, 3.0F, -4.0F});
    const workbench::Tensor result = workbench::scale(input, 2.5F);

    recordCheck(
        "Scalar multiplication scales every tensor element",
        tensorValuesApproximatelyEqual(result, {2.5F, -5.0F, 7.5F, -10.0F}));
    recordCheck(
        "Scalar multiplication preserves the tensor shape",
        result.shape() == input.shape());
}

void testDotProduct()
{
    const workbench::Tensor lhs({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor rhs({3}, {4.0F, 5.0F, 6.0F});

    recordCheck(
        "Dot product computes the expected vector scalar",
        approximatelyEqual(workbench::dot(lhs, rhs), 32.0F));
}

void testDotProductValidation()
{
    const workbench::Tensor short_vector({2}, {1.0F, 2.0F});
    const workbench::Tensor long_vector({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor matrix({1, 2}, {1.0F, 2.0F});

    expectException<std::invalid_argument>(
        "Dot product rejects vectors with different lengths",
        [&short_vector, &long_vector] { (void)workbench::dot(short_vector, long_vector); });

    expectException<std::invalid_argument>(
        "Dot product rejects matrix inputs",
        [&matrix] { (void)workbench::dot(matrix, matrix); });
}

void testMatrixMultiplication()
{
    const workbench::Tensor lhs(
        {2, 3},
        {1.0F, 2.0F, 3.0F,
         4.0F, 5.0F, 6.0F});
    const workbench::Tensor rhs(
        {3, 2},
        {7.0F, 8.0F,
         9.0F, 10.0F,
         11.0F, 12.0F});

    const workbench::Tensor result = workbench::matmul(lhs, rhs);

    recordCheck(
        "Matrix multiplication produces the expected shape",
        result.shape() == std::vector<std::size_t>{2, 2});
    recordCheck(
        "Matrix multiplication produces the expected row-major values",
        tensorValuesApproximatelyEqual(result, {58.0F, 64.0F, 139.0F, 154.0F}));
    recordCheck(
        "Matrix multiplication result supports row-and-column access",
        approximatelyEqual(result.at(0, 0), 58.0F) &&
            approximatelyEqual(result.at(0, 1), 64.0F) &&
            approximatelyEqual(result.at(1, 0), 139.0F) &&
            approximatelyEqual(result.at(1, 1), 154.0F));
}

void testMatrixMultiplicationValidation()
{
    const workbench::Tensor incompatible_lhs({2, 3}, std::vector<float>(6, 1.0F));
    const workbench::Tensor incompatible_rhs({2, 2}, std::vector<float>(4, 1.0F));
    const workbench::Tensor vector({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor matrix({3, 2}, std::vector<float>(6, 1.0F));

    expectException<std::invalid_argument>(
        "Matrix multiplication rejects incompatible inner dimensions",
        [&incompatible_lhs, &incompatible_rhs] {
            (void)workbench::matmul(incompatible_lhs, incompatible_rhs);
        });

    expectException<std::invalid_argument>(
        "Matrix multiplication rejects non-matrix inputs",
        [&vector, &matrix] { (void)workbench::matmul(vector, matrix); });
}

void testInputsRemainUnchanged()
{
    const workbench::Tensor vector_lhs({3}, {1.0F, 2.0F, 3.0F});
    const workbench::Tensor vector_rhs({3}, {4.0F, 5.0F, 6.0F});
    const workbench::Tensor matrix_lhs({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F});
    const workbench::Tensor matrix_rhs({2, 2}, {5.0F, 6.0F, 7.0F, 8.0F});

    const std::vector<float> vector_lhs_before = vector_lhs.data();
    const std::vector<float> vector_rhs_before = vector_rhs.data();
    const std::vector<float> matrix_lhs_before = matrix_lhs.data();
    const std::vector<float> matrix_rhs_before = matrix_rhs.data();

    (void)workbench::add(vector_lhs, vector_rhs);
    (void)workbench::scale(vector_lhs, 3.0F);
    (void)workbench::dot(vector_lhs, vector_rhs);
    (void)workbench::matmul(matrix_lhs, matrix_rhs);

    recordCheck(
        "Numerical operations do not modify any input tensor",
        vector_lhs.data() == vector_lhs_before &&
            vector_rhs.data() == vector_rhs_before &&
            matrix_lhs.data() == matrix_lhs_before &&
            matrix_rhs.data() == matrix_rhs_before);
}

}  // namespace

int main()
{
    std::cout << "Running Tensor operation tests...\n\n";

    testVectorAddition();
    testMatrixAndHigherRankAddition();
    testAdditionValidation();
    testScalarMultiplication();
    testDotProduct();
    testDotProductValidation();
    testMatrixMultiplication();
    testMatrixMultiplicationValidation();
    testInputsRemainUnchanged();

    std::cout << "\nTest summary: " << (checks_run - failures) << '/' << checks_run
              << " checks passed.\n";

    if (failures != 0)
    {
        std::cout << failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Tensor operation checks passed.\n";
    return 0;
}
