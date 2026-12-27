#pragma once
#include <iostream>
#include <vector>
#include <stdexcept>
#include <utility>

using LDDVector = std::vector<std::vector<long double>>;
using LDVector = std::vector<long double>;
typedef std::vector<std::size_t> IVector;

class SparseMatrix
{
private:
    size_t n;

    LDVector values;
    IVector col_idx;
    IVector row_ptr;

public:
    SparseMatrix(size_t n_, LDVector&& values_, IVector&& col_idx_, IVector&& row_ptr_);
    LDVector Multiply(const LDVector& x);
    void Multiply(const LDVector& x, LDVector& out);
    void Multiply(const long double* x, long double* out);
    long double Get(size_t i, size_t j);
    //void Print();

    size_t NonZeros();
    size_t Size();
};

