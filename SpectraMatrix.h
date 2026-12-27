#pragma once
#include "SparseMatrix.h"

class SpectraMatrix
{
private:
    SparseMatrix& H;

public:
    using Scalar = long double;

    SpectraMatrix(SparseMatrix& matrix);

    int rows() const;

    int cols() const;

    void perform_op(const long double* x_in,  long double* y_out) const;
};

