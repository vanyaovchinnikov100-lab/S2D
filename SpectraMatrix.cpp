// Восстановлено по интерфейсу SpectraMatrix.h: обёртка SparseMatrix
// для Spectra::SymEigsSolver (нужны rows(), cols(), perform_op()).
#include "SpectraMatrix.h"

SpectraMatrix::SpectraMatrix(SparseMatrix& matrix) : H(matrix) {}
int SpectraMatrix::rows() const { return (int)H.Size(); }
int SpectraMatrix::cols() const { return (int)H.Size(); }
void SpectraMatrix::perform_op(const long double* x_in, long double* y_out) const { H.Multiply(x_in, y_out); }
