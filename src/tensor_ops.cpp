#include "workbench/tensor_ops.hpp"

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace workbench
{

Tensor add(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.shape() != rhs.shape())
    {
        throw std::invalid_argument(
            "Element-wise addition requires tensors with identical shapes.");
    }

    const std::vector<float>& lhs_values = lhs.data();
    const std::vector<float>& rhs_values = rhs.data();

    std::vector<float> result_values(lhs.numel());
    for (std::size_t index = 0; index < lhs_values.size(); ++index)
    {
        result_values[index] = lhs_values[index] + rhs_values[index];
    }

    return Tensor(lhs.shape(), std::move(result_values));  
}

Tensor scale(const Tensor& tensor, float scalar)
{
    const std::vector<float>& input_values = tensor.data();
    std::vector<float> result_values;
    result_values.reserve(input_values.size());

    for (const float value : input_values)
    {
        result_values.push_back(value * scalar);
    }

    return Tensor(tensor.shape(), std::move(result_values));
}

float dot(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.rank() != 1 || rhs.rank() != 1)
    {
        throw std::invalid_argument(
            "Dot product requires two one-dimensional tensors.");
    }

    if (lhs.numel() != rhs.numel())
    {
        throw std::invalid_argument(
            "Dot product requires vectors with the same number of elements.");
    }

    const std::vector<float>& lhs_values = lhs.data();
    const std::vector<float>& rhs_values = rhs.data();

    float result = 0.0F;
    for (std::size_t index = 0; index < lhs_values.size(); ++index)
    {
        result += lhs_values[index] * rhs_values[index];
    }

    return result;
}

Tensor matmul(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.rank() != 2 || rhs.rank() != 2)
    {
        throw std::invalid_argument(
            "Matrix multiplication requires two two-dimensional tensors.");
    }

    const std::size_t rows = lhs.shape()[0];
    const std::size_t shared_dimension = lhs.shape()[1];
    const std::size_t rhs_rows = rhs.shape()[0];
    const std::size_t columns = rhs.shape()[1];

    if (shared_dimension != rhs_rows)
    {
        throw std::invalid_argument(
            "Matrix multiplication requires lhs columns to equal rhs rows.");
    }

    // Check the output element count before multiplication so the allocation
    // size and row-major result offsets cannot wrap around std::size_t.
    if (columns != 0 && rows > std::numeric_limits<std::size_t>::max() / columns)
    {
        throw std::overflow_error(
            "Matrix multiplication result exceeds the maximum element count.");
    }

    const std::size_t result_element_count = rows * columns;
    std::vector<float> result_values;
    if (result_element_count > result_values.max_size())
    {
        throw std::length_error(
            "Matrix multiplication result exceeds the maximum vector size.");
    }
    result_values.assign(result_element_count, 0.0F);

    const std::vector<float>& lhs_values = lhs.data();
    const std::vector<float>& rhs_values = rhs.data();

    // All tensors use contiguous row-major storage. Each matrix element is
    // addressed as row * number_of_columns + column.
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            float sum = 0.0F;

            for (std::size_t inner = 0; inner < shared_dimension; ++inner)
            {
                const std::size_t lhs_index = row * shared_dimension + inner;
                const std::size_t rhs_index = inner * columns + column;
                sum += lhs_values[lhs_index] * rhs_values[rhs_index];
            }

            const std::size_t result_index = row * columns + column;
            result_values[result_index] = sum;
        }
    }

    return Tensor(
        std::vector<std::size_t>{rows, columns},
        std::move(result_values));
}

}  // namespace workbench
