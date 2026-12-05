# C++ AI Inference & GPU Acceleration Lab

**Main application:** C++ Local LLM Inference Workbench  
**Current Phase:** Phase 09 - Tokenization & Embeddings  

## Project objective

This repository is being developed incrementally into a C++ application for local large-language-model inference. Planned development includes inference-runtime integration, CPU and GPU execution, benchmarking, and CUDA experiments.

The C++ application has an interactive command-line interface (CLI), reusable application data contracts, and a modular architecture with CLI, application, and inference-backend responsibilities. The CLI supports `help`, `status`, and `exit`. The application depends on the `InferenceBackend` abstraction and receives a `MockInferenceBackend` through dependency injection. Phase 05 adds reusable configuration validation; the repository has four dependency-free CTest executables for configuration validation, Tensor representation, Tensor operations, and neural-network fundamentals. Phase 08 adds scalar activation functions, element-wise tensor activation, and a single-neuron forward calculation using the existing vector dot product. **The C++ application still has no loaded model or real inference runtime, and it does not use CUDA or external C++ libraries.** Phase 09 adds a separate, optional Python reference experiment using PyTorch and Hugging Face Transformers; it does not modify or link to the C++ application. Future work should extend this repository while preserving its project identity and established engineering decisions.

## Current data models

The data-only structures are declared in `include/workbench/models.hpp` inside the `workbench` namespace:

| Structure | Responsibility |
| --- | --- |
| `ModelConfig` | Model name, filesystem path, and context size. Empty name and path mean no model is configured. |
| `GenerationConfig` | Maximum new tokens, temperature, and top-p settings. Defaults are illustrative and configurable, not universal recommendations. |
| `InferenceRequest` | Prompt plus a composed `GenerationConfig`. |
| `InferenceResponse` | Generated text and prompt/generated token counts for a future inference result. |

Phase 04 adds `InferenceBackend`, an abstract interface for backend identity and runtime readiness, plus `MockInferenceBackend`, a placeholder that reports that real inference is not integrated and not ready. The `Application` coordinates commands through the interface, while `Cli` owns terminal input and output. The mock does not load a model or generate responses.

The structures are passive data contracts. They do not load models, validate runtime-specific settings, tokenize prompts, or perform inference. The existing `status` command uses default `ModelConfig` and `GenerationConfig` values to report that no model is configured, the default context size, and the illustrative generation settings. It does not claim that a model has been loaded or that text has been generated.

Configuration validation is declared in `include/workbench/validation.hpp` and implemented in `src/validation.cpp`. `validateModelConfig()` checks that the model name and path are not empty and that the context size is greater than zero. It deliberately does not require the model file to exist. `validateGenerationConfig()` checks the token count, finite non-negative temperature, and finite top-p value in the interval `(0, 1]`. Both functions return `std::optional<std::string>`: no value means valid, while a message describes the first validation failure.

The validation functions are independent of CLI interaction and inference execution. The default `ModelConfig{}` represents an unconfigured model, so it is expected not to pass model-configuration validation. The application continues to report that no model is configured rather than treating an absent model as a loaded or usable one.


## Tensor fundamentals

Phase 06 introduces `workbench::Tensor`, a small educational CPU tensor declared in `include/workbench/tensor.hpp` and implemented in `src/tensor.cpp`. It stores a general positive-dimensional shape as `std::vector<std::size_t>` and numerical values in one flat `std::vector<float>`. The class exposes read-only shape and data access, rank, element count, checked linear indexing, and checked two-dimensional row/column indexing using row-major layout.

The constructor rejects an empty shape, zero-sized dimensions, element-count overflow, and a mismatch between the shape product and the supplied data size. The current implementation intentionally does not represent rank-0 scalars: shape must contain at least one dimension. The `Tensor` class remains a storage and indexing abstraction without arithmetic member functions; Phases 07 and 08 add numerical behavior as separate free functions in their respective modules. Automatic differentiation, GPU storage, model loading, and inference remain out of scope.

Example:

```cpp
const workbench::Tensor vector_tensor({3}, {1.0F, 2.0F, 3.0F});
const workbench::Tensor matrix_tensor(
    {2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

const std::size_t vector_rank = vector_tensor.rank();       // 1
const std::size_t matrix_elements = matrix_tensor.numel(); // 6
const float matrix_value = matrix_tensor.at(1, 2);          // 6.0F
```

The implementation is tested separately by `workbench_tensor_tests`, while the Phase 05 validation tests remain a separate CTest target.


## Tensor operations

Phase 07 adds a separate CPU numerical-operations module in `include/workbench/tensor_ops.hpp` and `src/tensor_ops.cpp`. The existing `Tensor` class remains responsible only for shape, flat storage, and checked access. The operations accept input tensors by const reference and return new results without modifying their inputs.

| Function | Behavior | Compatibility requirement | Time complexity |
| --- | --- | --- | --- |
| `add(lhs, rhs)` | Element-wise addition | Exact shape match | O(N), where N is the element count |
| `scale(tensor, scalar)` | Multiply every element by a scalar | Any valid tensor shape | O(N) |
| `dot(lhs, rhs)` | Vector dot product | Both rank 1 and equal length | O(N) |
| `matmul(lhs, rhs)` | Standard matrix multiplication | Both rank 2; lhs columns equal rhs rows | O(m × n × p) for `(m, n)` times `(n, p)` |

All tensor values are held in a flat row-major `std::vector<float>`. Matrix multiplication uses offsets `row * columns + column` when addressing each matrix. Invalid ranks or incompatible dimensions throw `std::invalid_argument`. Matrix multiplication checks the output element-count calculation before allocating its result buffer.

Example:

```cpp
#include "workbench/tensor_ops.hpp"

const workbench::Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
const workbench::Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
const workbench::Tensor product = workbench::matmul(a, b);

// product.shape() == {2, 2}
// product.data() == {58, 64, 139, 154}
```

This milestone implements educational CPU operations only. It does not add broadcasting, transposition, optimized kernels, BLAS, parallel execution, automatic differentiation, neural-network layers, CUDA, or inference.

## Neural network fundamentals and single-neuron forward propagation

Phase 08 introduces `ActivationType` (`ReLU`, `Sigmoid`, and `Tanh`), the scalar `activate()` function, `applyActivation()` for element-wise tensor activation, and `neuronForward()` for one artificial neuron's forward calculation. These declarations are in `include/workbench/neural_network.hpp`, with implementation in `src/neural_network.cpp`. The module reuses the Phase 07 `dot()` operation: a neuron calculates `activate(dot(inputs, weights) + bias, activation)`. Both input tensors must be rank 1 with equal lengths.

The sigmoid implementation uses a two-branch equivalent expression to reduce overflow risk for large positive or negative inputs. Tensor activation returns a new tensor with the same shape, and the original tensor is not modified. Unsupported activation enum values throw `std::invalid_argument`.

Example:

```cpp
#include "workbench/neural_network.hpp"

const workbench::Tensor inputs({2}, {1.0F, 2.0F});
const workbench::Tensor weights({2}, {0.5F, 0.25F});

const float relu_output = workbench::neuronForward(
    inputs, weights, -0.5F, workbench::ActivationType::ReLU); // 0.5F
const float sigmoid_output = workbench::neuronForward(
    inputs, weights, -0.5F, workbench::ActivationType::Sigmoid); // ~0.622459F
const float tanh_output = workbench::neuronForward(
    inputs, weights, -0.5F, workbench::ActivationType::Tanh); // ~0.462117F
```

This is a single-neuron educational CPU implementation. It does not add dense layers, training, backpropagation, loss functions, optimizers, automatic differentiation, CUDA, external ML libraries, model loading, or inference. Details and trade-offs are documented in [docs/Phase-08-neural-network-fundamentals.md](docs/Phase-08-neural-network-fundamentals.md).

## Phase 09 - Tokenization & Embeddings

The current repository milestone adds an isolated Python experiment at `experiments/tokenization_embeddings/`. It uses Hugging Face `AutoTokenizer` and `AutoModel` with the default checkpoint `distilbert/distilbert-base-uncased` to inspect real WordPiece tokens, token IDs, special tokens, attention masks, the learned input embedding table, token lookup vectors, and contextualized encoder representations. The model ID and input sentence are configurable. The script runs on CPU and uses `model.eval()` with `torch.inference_mode()`; it does not train, generate text, or integrate Python into the C++ application. DistilBERT is a BERT-family encoder pretrained with masked language modeling, not a decoder-only autoregressive generator.

The Python experiment is independent of CMake and the existing C++ dependencies. It has its own `requirements.txt` and setup guide. From the repository root, the Windows setup starts with:

```powershell
cd experiments/tokenization_embeddings
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CPU build of PyTorch using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) (choose your operating system, Pip, Python, and CPU), then install the experiment requirements and run it:

```powershell
python -m pip install -r requirements.txt
python explore_tokenization_embeddings.py
python explore_tokenization_embeddings.py "Transformers turn language into numerical representations."
```

Linux and macOS commands, model selection, expected output sections, and explanations are in [experiments/tokenization_embeddings/README.md](experiments/tokenization_embeddings/README.md). The first run downloads model and tokenizer files from the Hugging Face Hub unless they are already cached. Virtual environments, caches, and downloaded weights are not included in the repository.

## Prerequisites

- CMake 3.16 or newer.
- A C++ compiler with C++17 support, such as MSVC, GCC, or Clang.
- Git, if you want to initialize and maintain the repository history.
- Python 3.11 or newer, PyTorch, and Hugging Face Transformers only if you want to run the optional Phase 09 experiment.

No third-party C++ dependencies are required.

Check the installed tools:

```sh
cmake --version
git --version
```

Check your compiler using the command appropriate to your toolchain:

```sh
# GCC
g++ --version

# Clang
clang++ --version

# MSVC (from a Visual Studio Developer Command Prompt)
cl
```

## Project structure

```text
cpp-ai-inference-gpu-lab/
├── CMakeLists.txt
├── README.md
├── .gitignore
├── experiments/
│   └── tokenization_embeddings/
│       ├── explore_tokenization_embeddings.py
│       ├── requirements.txt
│       └── README.md
├── include/
│   └── workbench/
│       ├── models.hpp
│       ├── application.hpp
│       ├── cli.hpp
│       ├── inference_backend.hpp
│       ├── mock_inference_backend.hpp
│       ├── validation.hpp
│       ├── tensor.hpp
│       ├── tensor_ops.hpp
│       └── neural_network.hpp
├── src/
│   ├── main.cpp
│   ├── application.cpp
│   ├── cli.cpp
│   ├── validation.cpp
│   ├── tensor.cpp
│   ├── tensor_ops.cpp
│   ├── neural_network.cpp
│   └── backends/
│       └── mock_inference_backend.cpp
├── tests/
│   ├── validation_tests.cpp
│   ├── tensor_tests.cpp
│   ├── tensor_ops_tests.cpp
│   └── neural_network_tests.cpp
└── docs/
    ├── Phase-01-setup.md
    ├── Phase-02-cli.md
    ├── Phase-03-data-modeling.md
    ├── Phase-04-architecture.md
    ├── Phase-05-resource-management.md
    ├── Phase-06-tensor-fundamentals.md
    ├── Phase-07-linear-algebra.md
    ├── Phase-08-neural-network-fundamentals.md
    └── phase-09-tokenization-embeddings.md
```

The repository contains only the files needed by the completed Phases. New directories and modules will be introduced when later features require them.

## Configure

Run this command from the project root:

```sh
cmake -S . -B build
```

CMake detects the available toolchain and generates build files for its selected generator. The command is intentionally portable and does not hardcode compiler paths.

## Build

```sh
cmake --build build --config Release
```

The `--config Release` option supports multi-configuration generators such as Visual Studio. It is harmless for common single-configuration generators; those generators can also select a build type during configuration with `-DCMAKE_BUILD_TYPE=Release`.

## Run the tests

The project registers four dependency-free test executables with CTest. From the project root, run:

```sh
cmake -E chdir build ctest -C Release --output-on-failure
```

This works with single- and multi-configuration generators. CTest runs four independent test executables: `workbench_validation_tests` retains the Phase 05 configuration-validation and alternative-backend checks, while `workbench_tensor_tests` covers valid vector and matrix tensors, shape/rank/element counts, row-major indexing, invalid shapes, size overflow, and invalid indexing. `workbench_tensor_ops_tests` covers addition, scalar multiplication, vector dot product, matrix multiplication, shape/rank validation, row-major result values, and input immutability. `workbench_neural_network_tests` covers ReLU, sigmoid, tanh, stable sigmoid behavior for large inputs, vector and matrix activation, shape preservation, input immutability, all three single-neuron example outputs, invalid dimensions, and unsupported activation values. All use explicit checks that remain active in Release builds and return a non-zero exit code on failure. To omit the test targets, configure with `-DBUILD_TESTING=OFF`.

## Run

The executable target is named `cpp_local_llm_inference_workbench` (with `.exe` on Windows). Its exact output directory depends on the CMake generator and platform.

**Windows PowerShell - Visual Studio generator:**

```powershell
.\build\Release\cpp_local_llm_inference_workbench.exe
```

**Windows PowerShell - single-configuration generator (for example, Ninja or MinGW Makefiles):**

```powershell
.\build\cpp_local_llm_inference_workbench.exe
```

**Linux or macOS - common single-configuration generators:**

```sh
./build/cpp_local_llm_inference_workbench
```

For a different generator or a custom configuration, locate the executable under the generated `build` directory and run that file.

## Using the CLI

After launching the application, enter a command at the `>` prompt. Commands are case-insensitive, and leading or trailing whitespace is ignored.

| Command | Description |
| --- | --- |
| `help` | Show available commands and their descriptions. |
| `status` | Display application identity, development stage, model-configuration state, default context size, illustrative generation settings, selected backend name, inference readiness, and real-runtime integration status. |
| `exit` | Exit the application gracefully. |

Empty input is ignored. An unsupported command displays an error and suggests using `help`. If the input stream reaches EOF (for example, when standard input is closed), the application shuts down gracefully.

Example interaction:

```text
Welcome to C++ Local LLM Inference Workbench!

Available commands:
- help
- status
- exit

> help

Available commands:
- help    Show available commands
- status  Display application information
- exit    Exit the application

> status

Application: C++ Local LLM Inference Workbench
Project: C++ AI Inference & GPU Acceleration Lab
Development stage: Phase 08 - Neural Network Fundamentals & Single-Neuron Forward Propagation
Status: Initialized
Model configured: No
Model name: Not configured
Model path: Not configured
Default context size: 2048 tokens
Illustrative generation defaults:
- max_new_tokens: 128
- temperature: 0.7
- top_p: 0.9
Backend: MockInferenceBackend
Inference readiness: Not ready
Real inference runtime: Not integrated

> exit

Shutting down application...
```

## Initialize Git

Run the following from the project root if this repository has not already been initialized:

```sh
git init
git add CMakeLists.txt README.md .gitignore include src tests docs experiments
git commit -m "Add Phase 09 tokenization and embeddings experiment"
```

Build output is ignored by `.gitignore`. The distributable project ZIP intentionally excludes the `.git` directory.

## Engineering decisions and Phase documentation

The Phase 09 experiment concepts and implementation are documented in [docs/phase-09-tokenization-embeddings.md](docs/phase-09-tokenization-embeddings.md). The Python-specific setup and usage guide is [experiments/tokenization_embeddings/README.md](experiments/tokenization_embeddings/README.md). The initial tooling and architecture decisions are documented in [docs/Phase-01-setup.md](docs/Phase-01-setup.md). Phase 02's function responsibilities, input handling, command flow, and design trade-offs are documented in [docs/Phase-02-cli.md](docs/Phase-02-cli.md). Phase 03's data contracts, type choices, composition, const references, and extension trade-offs are documented in [docs/Phase-03-data-modeling.md](docs/Phase-03-data-modeling.md). Phase 04's layer responsibilities, backend abstraction, polymorphism, dependency injection, and alternatives are documented in [docs/Phase-04-architecture.md](docs/Phase-04-architecture.md). Phase 05's lifetime and ownership choices, RAII, smart-pointer trade-offs, configuration validation, error-handling strategy, and CTest setup are documented in [docs/Phase-05-resource-management.md](docs/Phase-05-resource-management.md). Phase 06's tensor concepts, flat data representation, row-major indexing, class invariants, exception behavior, and testing are documented in [docs/Phase-06-tensor-fundamentals.md](docs/Phase-06-tensor-fundamentals.md). Phase 07's CPU tensor operations, compatibility rules, row-major matrix multiplication, complexity, and test coverage are documented in [docs/Phase-07-linear-algebra.md](docs/Phase-07-linear-algebra.md). Phase 08's activation functions, stable sigmoid calculation, tensor activation, single-neuron forward propagation, and testing decisions are documented in [docs/Phase-08-neural-network-fundamentals.md](docs/Phase-08-neural-network-fundamentals.md).

The project retains its CMake-based build, C++17 requirement, compiler warning settings, and original application executable target. The CLI is implemented in `src/cli.cpp`, command coordination is handled by `src/application.cpp`, and `src/main.cpp` is the composition root. The four passive data structures remain in `models.hpp`; validation is implemented separately in `validation.cpp`; and the educational Tensor is implemented in `tensor.cpp` with its declaration in `tensor.hpp`. Numerical operations are implemented separately in `tensor_ops.cpp` and declared in `tensor_ops.hpp`. Neural-network fundamentals are implemented in `neural_network.cpp` and declared in `neural_network.hpp`, reusing the existing dot product. The application depends on `InferenceBackend`, not on the mock implementation. CTest runs separate validation, Tensor, Tensor-operation, and neural-network test executables without an external framework. The C++ application and CMake build remain free of Python, PyTorch, Transformers, CUDA, llama.cpp, model files, inference libraries, and third-party C++ dependencies. Python, PyTorch, and Transformers are used only by the isolated Phase 09 reference experiment.
