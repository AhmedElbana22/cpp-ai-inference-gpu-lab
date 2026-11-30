#include "workbench/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace workbench
{
namespace
{

std::size_t calculateElementCount(const std::vector<std::size_t>& shape)
{
    if (shape.empty())
    {
        throw std::invalid_argument("Tensor shape must contain at least one dimension.");
    }

    std::size_t element_count = 1;

    for (const std::size_t dimension : shape)
    {
        if (dimension == 0)
        {
            throw std::invalid_argument("Tensor dimensions must be greater than zero.");
        }

        if (element_count > std::numeric_limits<std::size_t>::max() / dimension)
        {
            throw std::overflow_error("Tensor shape exceeds the maximum representable element count.");
        }

        element_count *= dimension;
    }

    return element_count;
}

}  // namespace

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> values)
    : shape_(std::move(shape)),
      data_(std::move(values))
{
    const std::size_t expected_element_count = calculateElementCount(shape_);

    if (data_.size() != expected_element_count)
    {
        throw std::invalid_argument(
            "Tensor data size must match the product of its dimensions.");
    }
}

const std::vector<std::size_t>& Tensor::shape() const noexcept
{
    return shape_;
}

std::size_t Tensor::rank() const noexcept
{
    return shape_.size();
}

std::size_t Tensor::numel() const noexcept
{
    // Construction guarantees that data_.size() equals the shape's product.
    return data_.size();
}

const std::vector<float>& Tensor::data() const noexcept
{
    return data_;
}

float Tensor::at(std::size_t index) const
{
    return data_.at(index);
}

float Tensor::at(std::size_t row, std::size_t column) const
{
    if (rank() != 2)
    {
        throw std::logic_error("Two-dimensional indexing requires a rank-2 tensor.");
    }

    if (row >= shape_[0] || column >= shape_[1])
    {
        throw std::out_of_range("Tensor row or column index is out of range.");
    }

    // The shape product was checked for overflow during construction, so this
    // row-major offset is representable: row * number_of_columns + column.
    const std::size_t linear_index = row * shape_[1] + column;
    return data_[linear_index];
}

}  // namespace workbench
