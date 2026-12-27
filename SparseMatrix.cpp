// Восстановлено по интерфейсу SparseMatrix.h и по использованию в S2D.cpp.
// Формат хранения: CSR (values, col_idx, row_ptr); в каждой строке столбцы
// идут по возрастанию (так их записывает S2D::MatrixSetup).
#include "SparseMatrix.h"
#include <algorithm>

SparseMatrix::SparseMatrix(size_t n_, LDVector&& values_, IVector&& col_idx_, IVector&& row_ptr_)
    : n(n_), values(std::move(values_)), col_idx(std::move(col_idx_)), row_ptr(std::move(row_ptr_))
{
    if (row_ptr.size() != n + 1)
        throw std::invalid_argument("SparseMatrix: row_ptr.size() != n + 1");
    if (values.size() != col_idx.size() || row_ptr[n] != values.size())
        throw std::invalid_argument("SparseMatrix: inconsistent CSR arrays");
}

void SparseMatrix::Multiply(const long double* x, long double* out)
{
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) {
        long double s = 0.0;
        for (size_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
            s += values[p] * x[col_idx[p]];
        out[i] = s;
    }
}

void SparseMatrix::Multiply(const LDVector& x, LDVector& out)
{
    if (x.size() != n) throw std::invalid_argument("SparseMatrix::Multiply: size mismatch");
    out.resize(n);
    Multiply(x.data(), out.data());
}

LDVector SparseMatrix::Multiply(const LDVector& x)
{
    LDVector out(n);
    Multiply(x, out);
    return out;
}

long double SparseMatrix::Get(size_t i, size_t j)
{
    if (i >= n || j >= n) throw std::out_of_range("SparseMatrix::Get");
    auto b = col_idx.begin() + row_ptr[i], e = col_idx.begin() + row_ptr[i + 1];
    auto it = std::find(b, e, j);
    return it == e ? 0.0 : values[it - col_idx.begin()];
}

size_t SparseMatrix::NonZeros() { return values.size(); }
size_t SparseMatrix::Size() { return n; }
