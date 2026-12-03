# Phase 08 - Neural Network Fundamentals & Single-Neuron Forward Propagation

## Objective

Phase 08 builds on the CPU `Tensor` abstraction from Phase 06 and the linear algebra operations from Phase 07. It introduces three scalar activation functions, applies them element by element to tensors, and implements the forward computation of one artificial neuron. This is an educational CPU implementation; it does not train a model or perform LLM inference.

## What is an artificial neuron?

An artificial neuron is a small computational unit. It receives input values, multiplies each input by a corresponding weight, adds the products, adds a bias, and passes the result through an activation function.

For inputs \(x_1, x_2, \ldots, x_n\), weights \(w_1, w_2, \ldots, w_n\), bias \(b\), and activation function \(f\), its computation is:

\[
z = \sum_{i=1}^{n} x_i w_i + b
\]

\[
y = f(z)
\]

The weighted sum is sometimes called the pre-activation value. The final value `y` is the neuron's output.

### Inputs, weights, and bias

- **Inputs** are the numerical values presented to the neuron.
- **Weights** determine how strongly each corresponding input contributes to the weighted sum. A positive weight preserves the input's sign in its contribution; a negative weight reverses it.
- **Bias** is an additional scalar added after the dot product. It allows the weighted sum to be shifted independently of the input values.

The implementation represents the inputs and weights as rank-1 `Tensor` objects. They must have the same length.

## Weighted sum and reuse of existing operations

The weighted sum is a vector dot product plus a bias:

```cpp
const float weighted_sum = dot(inputs, weights) + bias;
```

Phase 08 calls the existing `dot()` function from `tensor_ops.hpp`. It does not duplicate the dot-product loop. This keeps the neural-network module focused on neuron behavior and the tensor-operations module responsible for linear algebra.

## Activation functions

An activation function transforms the weighted sum into the neuron's output.

### ReLU

\[
f(x) = \max(0, x)
\]

ReLU returns zero for negative inputs and returns the input unchanged for positive inputs. It is computationally simple. At exactly zero, the result is zero.

### Sigmoid

\[
f(x) = \frac{1}{1 + e^{-x}}
\]

Sigmoid maps real-valued inputs into the interval `(0, 1)`. For example, it maps zero to `0.5`. Its output approaches zero for very negative inputs and one for very positive inputs.

The implementation evaluates sigmoid in two branches to avoid an avoidable exponential overflow:

- For `x >= 0`, it uses `1 / (1 + exp(-x))`.
- For `x < 0`, it uses `exp(x) / (1 + exp(x))`.

The two expressions are algebraically equivalent. The second form avoids evaluating `exp(-x)` when `x` is a large negative number. Floating-point underflow for very large magnitudes can still produce the mathematically expected limiting values, zero or one.

### Tanh

\[
f(x) = \tanh(x)
\]

Tanh maps real-valued inputs into the interval `(-1, 1)`. It is zero at zero and is negative for negative inputs and positive for positive inputs.

### Why nonlinearity matters

A weighted sum followed by no activation is a linear transformation plus a bias. Composing only affine transformations still produces an affine transformation, so stacking such units alone does not provide the expressive benefit of a nonlinear network. Nonlinear activation functions allow a neural network to represent more complex relationships. ReLU, sigmoid, and tanh are three common examples with different output ranges and numerical behavior.

## Tensor activation

`applyActivation()` applies the scalar `activate()` function to each value in a tensor. It keeps the input shape, creates a new result tensor, and does not modify the original:

```cpp
const Tensor values({2, 2}, {-1.0F, 0.0F, 1.0F, 2.0F});
const Tensor activated = applyActivation(values, ActivationType::ReLU);

// activated.shape() == {2, 2}
// activated.data() == {0.0F, 0.0F, 1.0F, 2.0F}
```

Because the implementation iterates over the flat data buffer, it works with vectors, matrices, and higher-dimensional tensors without needing rank-specific loops.

## Single-neuron forward propagation

The public function is:

```cpp
float neuronForward(
    const Tensor& inputs,
    const Tensor& weights,
    float bias,
    ActivationType activation);
```

It calls `dot(inputs, weights)`, adds the bias, and calls `activate()` on the weighted sum. The existing dot-product function enforces that the tensors are both one-dimensional and have equal lengths. A dimension mismatch is reported using the existing `std::invalid_argument` convention.

### Worked example

Inputs:

```text
[1.0, 2.0]
```

Weights:

```text
[0.5, 0.25]
```

Bias:

```text
-0.5
```

Weighted sum:

\[
z = (1.0 \times 0.5) + (2.0 \times 0.25) - 0.5 = 0.5
\]

The activation determines the output:

| Activation | Calculation | Expected output |
| --- | --- | ---: |
| ReLU | `max(0, 0.5)` | `0.5` |
| Sigmoid | `1 / (1 + exp(-0.5))` | approximately `0.622459` |
| Tanh | `tanh(0.5)` | approximately `0.462117` |

Example usage:

```cpp
const Tensor inputs({2}, {1.0F, 2.0F});
const Tensor weights({2}, {0.5F, 0.25F});

const float relu_output = neuronForward(
    inputs, weights, -0.5F, ActivationType::ReLU); // 0.5F
```

The input and weight tensors are passed by const reference and remain unchanged.

## Module organization

The activation enum and function declarations are in `include/workbench/neural_network.hpp`. Their definitions are in `src/neural_network.cpp`. The implementation includes `tensor_ops.hpp` and reuses `dot()` rather than implementing another dot product.

`Tensor` remains responsible for tensor shape, storage, and indexing. `tensor_ops` remains responsible for general tensor arithmetic. `neural_network` builds the single-neuron computation from those existing capabilities. This separation avoids coupling tensor storage to a particular neural-network operation.

## Engineering decisions

- **`enum class ActivationType`:** A scoped enum makes supported activation choices explicit and avoids unqualified enumerator names. A string parameter was an alternative, but would require repeated string interpretation and introduce spelling errors at call sites.
- **Free functions:** Activation and neuron computation are implemented as free functions in `workbench`, not as methods on `Tensor`. A tensor is a data container and should not own neural-network behavior.
- **`const Tensor&`:** Inputs and weights are only read. Passing by const reference avoids copying their shape and data and makes the non-mutating contract clear.
- **New Tensor result:** `applyActivation()` builds a separate result buffer and passes it to the existing `Tensor` constructor. This preserves the tensor's existing shape/data invariants and does not expose mutable internals.
- **Existing `dot()`:** `neuronForward()` composes existing numerical functionality instead of duplicating it. Its dimension checks are therefore consistent with Phase 07.
- **Standard math functions:** `std::exp()` and `std::tanh()` provide the scalar math operations. The stable two-branch sigmoid expression reduces overflow risk for large-magnitude finite inputs.
- **Exceptions:** An unsupported enum value throws `std::invalid_argument`. Invalid input/weight dimensions are reported by the existing `dot()` implementation using the same exception type.
- **Testing:** A standalone test executable uses explicit checks and floating-point tolerances. Its failures return a non-zero exit code, including in Release builds; no external test framework is needed.

An alternative would be to create a `Neuron` class holding weights, bias, and activation configuration. That would model a persistent neuron object, but this milestone only asks for one stateless forward calculation. A class would add state and lifecycle decisions without a current requirement.

## Complexity

For a vector with `N` elements:

- A scalar `activate()` call performs constant work, `O(1)`.
- `applyActivation()` processes every tensor element once, `O(N)` time and `O(N)` additional storage for the returned tensor.
- `neuronForward()` performs a dot product followed by one activation, `O(N)` time and `O(1)` additional working storage apart from library internals.

## Testing

`workbench_neural_network_tests` is registered with CTest. It covers ReLU, sigmoid, tanh, stable sigmoid behavior at large positive and negative values, vector and matrix activation, shape preservation, input immutability, the three worked neuron outputs, incompatible neuron dimensions, non-vector inputs, and unsupported activation enum values. Numerical results are compared using a floating-point tolerance.

## Intentionally deferred

This Phase implements only scalar activations, element-wise tensor activation, and one neuron's forward calculation. It does not implement multiple neurons, dense layers, complete networks, loss functions, training, backpropagation, gradient calculations, optimizers, automatic differentiation, GPU execution, CUDA, external ML libraries, model loading, or actual inference. Those features require additional design and testing in later milestones.
