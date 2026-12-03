# Phase 07 - Linear Algebra & Tensor Operations

## Objective

Phase 07 extends the educational CPU `Tensor` representation from Phase 06 with four basic numerical operations: element-wise addition, scalar multiplication, vector dot product, and matrix multiplication. The operations are a separate module; the `Tensor` class remains responsible for owning and representing its shape and flat numerical data.

The implementation uses C++17 and the existing `std::vector<float>` row-major storage. It introduces no external numerical libraries, GPU code, or inference functionality.

## Module organization and responsibilities

The public declarations are in `include/workbench/tensor_ops.hpp`, and definitions are in `src/tensor_ops.cpp`.

```cpp
namespace workbench
{
Tensor add(const Tensor& lhs, const Tensor& rhs);
Tensor scale(const Tensor& tensor, float scalar);
float dot(const Tensor& lhs, const Tensor& rhs);
Tensor matmul(const Tensor& lhs, const Tensor& rhs);
}
```

The functions accept input tensors by `const` reference, avoiding copies of their shape and data when reading them. Operations that produce tensors return new `Tensor` values. This keeps the input objects unchanged and lets the existing constructor enforce shape/data invariants for every result.

Keeping arithmetic outside `Tensor` separates two responsibilities:

- `Tensor` owns storage, shape metadata, invariant checks, and element access.
- `tensor_ops` contains computations that read tensors and produce numerical results.

This also avoids turning the Tensor class into a broad collection of unrelated operations. Free functions are sufficient for these stateless calculations; an operations class or virtual interface would add no useful behavior at this stage.

## Element-wise addition

`add(lhs, rhs)` adds values at matching flat indices. The two shapes must be exactly equal, not merely have the same element count. For example, shape `{2, 3}` is not compatible with shape `{3, 2}`.

```cpp
const Tensor a({3}, {1.0F, 2.0F, 3.0F});
const Tensor b({3}, {4.0F, 5.0F, 6.0F});
const Tensor result = add(a, b);
// result.data() is {5.0F, 7.0F, 9.0F}
```

Because matching shapes also have corresponding flat positions, this implementation works for vectors, matrices, and higher-rank tensors without a separate loop for each rank. A shape mismatch throws `std::invalid_argument`.

For `N` elements, the operation performs `N` additions and takes **O(N) time**. Its result requires **O(N) additional storage**.

## Scalar multiplication

`scale(tensor, scalar)` multiplies every stored value by one scalar and preserves the input shape.

```cpp
const Tensor input({3}, {1.0F, 2.0F, 3.0F});
const Tensor result = scale(input, 2.0F);
// result.data() is {2.0F, 4.0F, 6.0F}
```

There is no shape compatibility check because only one tensor is involved. A finite or non-finite scalar is not restricted by this educational operation; IEEE floating-point arithmetic determines the resulting values. Configuration validation rules from another part of the application are not implicitly applied to general tensor arithmetic.

For `N` elements, scalar multiplication takes **O(N) time** and uses **O(N) additional storage** for its returned tensor.

## Vector dot product

`dot(lhs, rhs)` computes the sum of pairwise products for two one-dimensional tensors:

\[
\operatorname{dot}(a,b)=\sum_{i=0}^{N-1}a_i b_i
\]

```cpp
const Tensor a({3}, {1.0F, 2.0F, 3.0F});
const Tensor b({3}, {4.0F, 5.0F, 6.0F});
const float result = dot(a, b); // 32.0F
```

Both operands must have rank 1 and the same number of elements. A matrix input or unequal vector lengths cause `std::invalid_argument` to be thrown. The result is one `float`, not a rank-0 `Tensor`; Phase 06 deliberately does not represent scalar tensors.

The dot product performs one multiply and accumulation per element, so it takes **O(N) time** and **O(1) additional storage**.

## Matrix multiplication

For a matrix `A` with shape `(m, n)` and a matrix `B` with shape `(n, p)`, their product `C` has shape `(m, p)`. The inner dimensions must match: the number of columns in `A` must equal the number of rows in `B`.

Each result element is calculated as:

\[
C_{ij}=\sum_{k=0}^{n-1} A_{ik}B_{kj}
\]

Example inputs:

```text
A = [ [1, 2, 3],
      [4, 5, 6] ]

B = [ [7,  8],
      [9, 10],
      [11, 12] ]
```

Expected result:

```text
C = [ [ 58,  64],
      [139, 154] ]
```

Usage:

```cpp
const Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
const Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
const Tensor c = matmul(a, b);
// c.shape() == {2, 2}
// c.data() == {58, 64, 139, 154}
```

Both inputs must have rank 2. A rank mismatch or incompatible inner dimensions throws `std::invalid_argument`.

### Row-major indexing

The Phase 06 Tensor stores each matrix in one flat vector. For a matrix with `columns` columns, `(row, column)` maps to:

```cpp
row * columns + column
```

The multiplication implementation applies this rule to both inputs:

- `A[row, inner]` uses `row * n + inner`.
- `B[inner, column]` uses `inner * p + column`.
- `C[row, column]` uses `row * p + column`.

The output element count `m * p` is checked for `std::size_t` overflow before the result vector is allocated. The vector's `max_size()` is also checked; allocation can still report the standard allocation exceptions if the requested memory is unavailable. The returned values and shape are passed through the existing `Tensor` constructor, so its invariants remain authoritative.

The three nested loops perform `m * p * n` multiply-accumulate steps, giving **O(m × n × p) time**. The returned matrix requires **O(m × p) additional storage**. This is the straightforward educational algorithm, not a cache-blocked or hardware-optimized implementation.

## Dimension compatibility summary

| Operation | Required ranks | Compatibility rule | Result |
| --- | --- | --- | --- |
| `add` | Any matching rank | Shapes must be identical | Tensor with the same shape |
| `scale` | Any valid rank | No second tensor | Tensor with the same shape |
| `dot` | Both rank 1 | Vector lengths must match | `float` scalar |
| `matmul` | Both rank 2 | `lhs.columns == rhs.rows` | Tensor shaped `{lhs.rows, rhs.columns}` |

Invalid rank or dimension combinations are caller/input errors and are reported with `std::invalid_argument`. The functions do not catch or hide allocation failures from the standard library.

## Engineering decisions and alternatives

- **Separate operations module:** Numerical functions are free functions in the existing `workbench` namespace. Adding member functions to `Tensor` would mix storage with computations; an operations class would be unnecessary state or indirection.
- **Const references:** Inputs are read-only and contain vectors that may be large. Passing `const Tensor&` avoids copying those vectors and documents that the inputs are not modified.
- **Return new results:** This avoids surprising mutation and preserves the simple value semantics of the current Tensor type. An in-place API could be considered separately if memory reuse becomes a measured requirement.
- **Flat iteration for addition and scaling:** These operations act on corresponding stored values and do not need to interpret each coordinate. This naturally supports all tensor ranks for addition when shapes match.
- **Explicit rank checks:** Dot product and matrix multiplication have specific mathematical dimensional requirements. The checks are performed before accessing rank-specific dimensions.
- **`std::invalid_argument`:** Incompatible shapes and ranks are rejected directly rather than silently broadcasting, truncating, or reshaping data.
- **No external libraries:** BLAS or another optimized library may become relevant for performance work, but using one now would hide the basic algorithms this Phase is meant to teach.
- **Floating-point tests:** Tests compare numerical values with a small tolerance because floating-point operations can produce rounding differences. The test executable uses explicit checks and non-zero exit status on failure, so it remains effective in Release builds.

## Testing

`tests/tensor_ops_tests.cpp` builds as `workbench_tensor_ops_tests` and is registered with CTest. It checks:

- Vector, matrix, and higher-rank element-wise addition.
- Rejection of addition with different shapes.
- Scalar multiplication and shape preservation.
- A known vector dot-product result.
- Rejection of dot products with unequal lengths or non-vector inputs.
- Matrix multiplication with the documented `(2, 3) × (3, 2)` example.
- Result shape, row-major values, and two-dimensional result access.
- Rejection of incompatible matrix dimensions and non-matrix inputs.
- Immutability of all input tensors after operations.

The existing Phase 05 validation tests and Phase 06 Tensor tests remain separate and are not replaced. All three executables are registered with CTest and use explicit test checks rather than `assert()`.

## Build and test

From the project root:

```sh
cmake -S . -B build
cmake --build build --config Release
cmake -E chdir build ctest -C Release --output-on-failure
```

## Deliberately deferred

This milestone does not add broadcasting, in-place operations, transposition, slicing, batched matrix multiplication, optimized/cache-blocked kernels, SIMD, multithreading, BLAS, CUDA, GPU storage, automatic differentiation, neural-network layers, model loading, or inference. Those features should be introduced only when a later Phase requires them and can explain their additional constraints.
