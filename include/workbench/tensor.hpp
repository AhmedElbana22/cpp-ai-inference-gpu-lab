#ifndef WORKBENCH_TENSOR_HPP
#define WORKBENCH_TENSOR_HPP

#include <cstddef>
#include <vector>

namespace workbench
{

// A small CPU tensor with immutable access to its shape and flat data.
// Values are stored contiguously; multidimensional indexing is row-major.
class Tensor
{
public:
    // Creates a tensor after validating its shape and the number of values.
    // Throws std::invalid_argument for an empty/zero-sized shape or a data-size
    // mismatch, and std::overflow_error if the shape's element count overflows.
    Tensor(std::vector<std::size_t> shape, std::vector<float> values);

    const std::vector<std::size_t>& shape() const noexcept;
    std::size_t rank() const noexcept;
    std::size_t numel() const noexcept;
    const std::vector<float>& data() const noexcept;

    // Retrieves an element by its offset in the flat row-major data buffer.
    // Throws std::out_of_range when index is outside the tensor.
    float at(std::size_t index) const;

    // Retrieves an element from a rank-2 tensor using row and column indices.
    // Throws std::logic_error when this tensor is not two-dimensional, and
    // std::out_of_range when either coordinate is outside the matrix.
    float at(std::size_t row, std::size_t column) const;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
};

}  // namespace workbench

#endif  // WORKBENCH_TENSOR_HPP
