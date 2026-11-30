# Phase 06 - Tensor Fundamentals & Data Representation

## Objective

This Phase introduces a small educational CPU `Tensor` class. It establishes how tensor shape, rank, element count, and flat storage fit together before the project begins implementing numerical operations or neural-network components.

The implementation is deliberately limited: it stores `float` values, supports general positive-dimensional shapes, provides linear indexing and two-dimensional row/column indexing, and does not perform arithmetic or inference.

## What is a tensor?

A tensor is a data structure used to represent numerical data with one or more dimensions. In machine learning, tensors are used for inputs, weights, activations, and other numerical values.

Common examples are:

| Concept | Example shape | Rank | Number of elements |
| --- | --- | ---: | ---: |
| Scalar | No dimensions | 0 | 1 |
| Vector | `{3}` | 1 | 3 |
| Matrix | `{2, 3}` | 2 | 6 |
| Three-dimensional tensor | `{2, 3, 4}` | 3 | 24 |

The rank is the number of dimensions, not the number of elements. A matrix with shape `{2, 3}` therefore has rank 2 and contains 6 elements.

This milestone's constructor intentionally rejects an empty shape, as required by the project exercise. Therefore, the current class does not represent a rank-0 scalar. A one-element tensor with shape `{1}` is a rank-1 tensor, not a rank-0 scalar. Scalar support can be considered explicitly in a future change rather than inferred from an empty shape.

## Shape, rank, and number of elements

The shape records the size of each dimension:

```cpp
std::vector<std::size_t> vector_shape{3};       // Three elements
std::vector<std::size_t> matrix_shape{2, 3};    // Two rows, three columns
std::vector<std::size_t> volume_shape{2, 3, 4}; // Three dimensions
```

For a valid tensor, the number of elements is the product of all dimensions:

```text
shape {2, 3}  ->  2 * 3 = 6 elements
shape {2, 3, 4}  ->  2 * 3 * 4 = 24 elements
```

The implementation rejects an empty shape and any zero-sized dimension. It checks multiplication before performing it so a dimension product that cannot fit in `std::size_t` is rejected rather than wrapping around.

## Flat memory representation

The class stores two private vectors:

- `std::vector<std::size_t> shape_` records the dimensions.
- `std::vector<float> data_` owns all numerical values in one contiguous, flat sequence.

For example, the matrix

```text
1  2  3
4  5  6
```

is stored as:

```cpp
std::vector<float>{1, 2, 3, 4, 5, 6}
```

The values are in row-major order: all columns of row 0 appear before the columns of row 1, and so on. For a matrix with `columns` columns, the linear offset for `(row, column)` is:

```cpp
row * columns + column
```

For shape `{2, 3}`, examples are:

| Row | Column | Linear offset | Value |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 1 |
| 0 | 2 | 2 | 3 |
| 1 | 0 | 3 | 4 |
| 1 | 2 | 5 | 6 |

The shape product is checked during construction, and coordinate bounds are checked before calculating the offset.

## Why `Tensor` is a class

The `Tensor` type uses a class with private data members because its shape and data must remain consistent. A caller must not be able to change the shape after construction without also changing the data size.

The constructor enforces these invariants:

1. The shape contains at least one dimension.
2. Every dimension is greater than zero.
3. The product of dimensions fits in `std::size_t`.
4. The number of supplied values equals that product.

`shape()` and `data()` return const references. This avoids copying the vectors and prevents callers from mutating the internal vectors through the returned references. `rank()` and `numel()` return small `std::size_t` values. The `at()` operations return a `float` value and perform bounds checks.

An aggregate `struct` with public vectors would be shorter, but it would allow inconsistent states such as shape `{2, 3}` with only two values. A class is appropriate because preserving that invariant is part of the type's responsibility.

## Type and ownership decisions

- **`std::vector<std::size_t>` for shape:** dimension sizes and indices are non-negative sizes. `std::size_t` is the standard type used for container sizes and indexing.
- **`std::vector<float>` for values:** this Phase uses a common educational floating-point type suitable for demonstrating CPU tensor storage. More specialized types such as half precision, bfloat16, quantized integers, or device memory are out of scope.
- **Private members:** callers can inspect but cannot directly mutate the shape or data.
- **Constructor by value:** the constructor accepts vectors by value and moves them into the object. Callers can pass temporaries efficiently, while lvalues can be copied when that is what the caller requests.
- **Standard exceptions:** invalid shape or a mismatch between shape and data is reported with `std::invalid_argument`; an unrepresentable shape product uses `std::overflow_error`; invalid element indices use `std::out_of_range`; using matrix indexing on a non-matrix tensor uses `std::logic_error`.
- **No separate element-count member:** once construction verifies the shape product against `data_.size()`, `numel()` can return `data_.size()`. Storing the count again would duplicate state that could become inconsistent.

## Public interface

The declaration is in `include/workbench/tensor.hpp`; implementation details are in `src/tensor.cpp`.

```cpp
namespace workbench
{
class Tensor
{
public:
    Tensor(std::vector<std::size_t> shape, std::vector<float> values);

    const std::vector<std::size_t>& shape() const noexcept;
    std::size_t rank() const noexcept;
    std::size_t numel() const noexcept;
    const std::vector<float>& data() const noexcept;

    float at(std::size_t index) const;
    float at(std::size_t row, std::size_t column) const;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
};
}
```

The single-index overload addresses the flat storage directly. The two-index overload is valid only when `rank() == 2` and maps coordinates using row-major indexing.

## Usage examples

### Vector

```cpp
const workbench::Tensor vector_tensor(
    {3},
    {1.0F, 2.0F, 3.0F});

// rank() == 1
// shape() == {3}
// numel() == 3
// at(0) == 1.0F
// at(2) == 3.0F
```

### Matrix

```cpp
const workbench::Tensor matrix_tensor(
    {2, 3},
    {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

// rank() == 2
// shape() == {2, 3}
// numel() == 6
// at(1) == 2.0F       // Flat index 1
// at(1, 0) == 4.0F    // Second row, first column
// at(1, 2) == 6.0F    // Second row, third column
```

## Testing

`tests/tensor_tests.cpp` is built as `workbench_tensor_tests` and registered as a separate CTest test. Keeping it separate leaves the Phase 05 validation test executable unchanged.

The Tensor tests cover:

- Valid vector and matrix construction.
- Shape, rank, and element count.
- Flat data and linear indexing.
- Row-major matrix storage and two-dimensional indexing.
- Empty shapes and zero dimensions.
- Shape/data size mismatch.
- `std::size_t` element-count overflow.
- Out-of-range linear, row, and column indices.
- Two-dimensional access on a rank-1 tensor.
- Compile-time confirmation that shape and data accessors return const references.

The test runner uses explicit checks and returns a non-zero exit code when a check fails. It does not rely on `assert()`, so the checks remain active in Release builds.

## Alternatives and trade-offs

- **Nested vectors:** `std::vector<std::vector<float>>` can make matrix access look natural, but each row is a separate allocation and it does not directly provide one contiguous general-dimensional representation. A flat vector plus shape supports any rank and makes the storage order explicit.
- **Raw allocated arrays:** manual `new[]`/`delete[]` would require extra ownership and exception-safety code. `std::vector` already manages its allocation lifetime through RAII.
- **Public aggregate struct:** simpler, but it cannot protect the relationship between shape and data after construction.
- **Mutable data access:** would let callers update values, but mutable access to shape could invalidate the element-count invariant. This first version exposes only const access; a carefully designed mutable element API can be considered later.
- **External tensor library:** useful for optimized operations and device support, but not appropriate before the project has established the representation concepts and justified a dependency.

## Deliberately deferred

This is not a production tensor library. It does not implement tensor arithmetic, broadcasting, slicing, strides, transposition, matrix multiplication, automatic differentiation, GPU/device storage, BLAS integration, neural networks, model loading, or inference. PyTorch, CUDA, third-party tensor libraries, and numerical acceleration are not introduced in this Phase.

The implementation remains a small CPU data representation that later Phases can extend based on concrete requirements.
