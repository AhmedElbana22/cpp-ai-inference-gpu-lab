#ifndef WORKBENCH_TENSOR_OPS_HPP
#define WORKBENCH_TENSOR_OPS_HPP

#include "workbench/tensor.hpp"

namespace workbench
{

// Adds corresponding values. The input tensors must have identical shapes.
// Supports tensors of any rank and does not modify either input.
Tensor add(const Tensor& lhs, const Tensor& rhs);

// Multiplies each value by scalar and preserves the input shape.
Tensor scale(const Tensor& tensor, float scalar);

// Computes the dot product of two one-dimensional tensors of equal length.
float dot(const Tensor& lhs, const Tensor& rhs);

// Multiplies two rank-2 tensors using row-major storage. If lhs is (m, n)
// and rhs is (n, p), the result has shape (m, p).
Tensor matmul(const Tensor& lhs, const Tensor& rhs);

}  // namespace workbench

#endif  // WORKBENCH_TENSOR_OPS_HPP
