#include "workbench/tensor.hpp"

#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

int checks_run = 0;
int failures = 0;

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

void testVectorTensor()
{
    const workbench::Tensor vector_tensor(
        std::vector<std::size_t>{3},
        std::vector<float>{1.0F, 2.0F, 3.0F});

    recordCheck(
        "Vector tensor preserves its shape",
        vector_tensor.shape() == std::vector<std::size_t>{3});
    recordCheck("Vector tensor has rank one", vector_tensor.rank() == 1);
    recordCheck("Vector tensor has three elements", vector_tensor.numel() == 3);
    recordCheck(
        "Vector tensor stores the supplied values",
        vector_tensor.data() == std::vector<float>{1.0F, 2.0F, 3.0F});
    recordCheck(
        "Vector tensor supports linear indexing",
        vector_tensor.at(0) == 1.0F &&
            vector_tensor.at(1) == 2.0F &&
            vector_tensor.at(2) == 3.0F);
}

void testMatrixTensor()
{
    const workbench::Tensor matrix_tensor(
        std::vector<std::size_t>{2, 3},
        std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

    recordCheck(
        "Matrix tensor preserves its shape",
        matrix_tensor.shape() == std::vector<std::size_t>{2, 3});
    recordCheck("Matrix tensor has rank two", matrix_tensor.rank() == 2);
    recordCheck("Matrix tensor has six elements", matrix_tensor.numel() == 6);

    const bool row_major_values_are_correct =
        matrix_tensor.at(0) == 1.0F &&
        matrix_tensor.at(1) == 2.0F &&
        matrix_tensor.at(2) == 3.0F &&
        matrix_tensor.at(3) == 4.0F &&
        matrix_tensor.at(4) == 5.0F &&
        matrix_tensor.at(5) == 6.0F;
    recordCheck("Matrix tensor uses the expected flat row-major order", row_major_values_are_correct);

    const bool two_dimensional_values_are_correct =
        matrix_tensor.at(0, 0) == 1.0F &&
        matrix_tensor.at(0, 1) == 2.0F &&
        matrix_tensor.at(0, 2) == 3.0F &&
        matrix_tensor.at(1, 0) == 4.0F &&
        matrix_tensor.at(1, 1) == 5.0F &&
        matrix_tensor.at(1, 2) == 6.0F;
    recordCheck("Matrix tensor supports row-and-column indexing", two_dimensional_values_are_correct);
}

void testConstructionValidation()
{
    expectException<std::invalid_argument>(
        "Tensor rejects an empty shape",
        [] {
            workbench::Tensor invalid_tensor(
                std::vector<std::size_t>{},
                std::vector<float>{1.0F});
            (void)invalid_tensor;
        });

    expectException<std::invalid_argument>(
        "Tensor rejects a zero dimension",
        [] {
            workbench::Tensor invalid_tensor(
                std::vector<std::size_t>{2, 0},
                std::vector<float>{});
            (void)invalid_tensor;
        });

    expectException<std::invalid_argument>(
        "Tensor rejects a mismatch between shape and data size",
        [] {
            workbench::Tensor invalid_tensor(
                std::vector<std::size_t>{2, 3},
                std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F});
            (void)invalid_tensor;
        });

    expectException<std::overflow_error>(
        "Tensor rejects a shape whose element count overflows size_t",
        [] {
            workbench::Tensor invalid_tensor(
                std::vector<std::size_t>{std::numeric_limits<std::size_t>::max(), 2},
                std::vector<float>{});
            (void)invalid_tensor;
        });
}

void testIndexValidation()
{
    const workbench::Tensor vector_tensor(
        std::vector<std::size_t>{3},
        std::vector<float>{1.0F, 2.0F, 3.0F});
    const workbench::Tensor matrix_tensor(
        std::vector<std::size_t>{2, 3},
        std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

    expectException<std::out_of_range>(
        "Tensor rejects an out-of-range linear index",
        [&vector_tensor] { (void)vector_tensor.at(3); });

    expectException<std::logic_error>(
        "Tensor rejects two-dimensional indexing on a vector",
        [&vector_tensor] { (void)vector_tensor.at(0, 0); });

    expectException<std::out_of_range>(
        "Matrix tensor rejects an out-of-range row",
        [&matrix_tensor] { (void)matrix_tensor.at(2, 0); });

    expectException<std::out_of_range>(
        "Matrix tensor rejects an out-of-range column",
        [&matrix_tensor] { (void)matrix_tensor.at(0, 3); });
}

void testReadOnlyAccessors()
{
    static_assert(
        std::is_same<
            decltype(std::declval<const workbench::Tensor&>().shape()),
            const std::vector<std::size_t>&>::value,
        "Tensor::shape() must return a const reference.");

    static_assert(
        std::is_same<
            decltype(std::declval<const workbench::Tensor&>().data()),
            const std::vector<float>&>::value,
        "Tensor::data() must return a const reference.");

    recordCheck("Tensor exposes shape and data through read-only references", true);
}

}  // namespace

int main()
{
    std::cout << "Running Tensor tests...\n\n";

    testVectorTensor();
    testMatrixTensor();
    testConstructionValidation();
    testIndexValidation();
    testReadOnlyAccessors();

    std::cout << "\nTest summary: " << (checks_run - failures) << '/' << checks_run
              << " checks passed.\n";

    if (failures != 0)
    {
        std::cout << failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "All Tensor checks passed.\n";
    return 0;
}
