#pragma once
#include <cmath>
#include <optional>
#include "WKB2D.h"
#include <limits>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <string>
#include <omp.h>
#include <random>
#include <algorithm>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <Spectra/SymEigsSolver.h>
#include <Spectra/SymEigsShiftSolver.h>
#include <Spectra/MatOp/SparseSymShiftSolve.h>

#include "SparseMatrix.h"
#include "SpectraMatrix.h"
#include "DFM.h"


class S2D
{
public:
	int Ztot, Atot;
	long double deltaZ, deltaA;
	LDDVector V, Ba, Bz;
	LDVector GridZ, GridA;
	long double Vfit,Vmin,Vmax;

	
	size_t NZ, NA;
	size_t N;
	int kkk; 
	int m; //lanczos subspace 
	long double hx, hy;
	long double Lx, Ly;
	LDVector X, Y;
	LDVector Hx, Hy;
	LDVector wx, wy;

	std::vector<int> id, back;
	
	LDVector Bnode;
	
	int start, id0,id1;
	int Ecount;//# Eigvals v poiske
	long double hbar;
	long double pi, hBAR;
	long double S_sf, S_a;
	long double T_sf, T_a;

	bool Verbose;
	long double AZScale = 2L; // B_A / B_Z
	long double inverseMassScale = 1L; // Common multiplier outside the mononucleus

	S2D(int Ztot, int Atot /*int Flag, long double J, std::string filename*/);
	void UseConnectedValley();

	std::string OutputDir(const std::string& root) const;
	std::string OutputSuffix() const { return valley.empty() ? "" : "_narrow"; }
	
	long double InvMassZ(long double x, long double y);
	long double InvMassA(long double x, long double y);
	long double Potential(long double x, long double y);
	
	void Print_Potential();
	void Print_InvMassA();
	void Print_InvMassZ();

	void CalculateSteps();
	void UniformGrid();
	void PlotGrid();

	SparseMatrix MatrixSetup();
	Eigen::SparseMatrix<long double> Hsp; 
	void Test_MatrixSnippet();


	//Tridiagonalizacia
	long double Dot(const LDVector& a, const LDVector& b);
	long double Norm(const LDVector& a);
	void Orthogonalize(LDVector& v, const LDVector& q);
	void LanczosTridiagonalization();
	LDDVector basis;
	//tridiag vectors
	LDVector alpha, beta;
	//poisk EigVals
	int NegCount(long double sigma);
	long double Bisection(long double a, long double b, int target_id, long double eps = 1e-13L);
	void FirstEigVals(int n);
	void PrintEigVals();
	LDVector Eigenvals;
	void SolveTridiagonal(const LDVector& diag, const LDVector& offdiag, const LDVector& rhs, LDVector& out);
	long double ResidualNorm(long double E, const LDVector& v);
	void InverseIteration(long double En, LDVector& out); 
	void EigenVectors();

	//Spectra method
	void Spectra_Eig();
	long double GSSolver(long double V, Eigen::Matrix<long double, Eigen::Dynamic, 1>& evals, Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>& evecs, bool info=0);
	bool StitchPostBarrierTail(long double energy, Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>& evecs);
	void ReducedWF();
	long double SF_WF(int Z,int A, int id0);
	void Print_SF_MAP();
	void Half_life_MAP();
	void logger();

private:
	// Physical faces in the same coordinates as X and Y.
	LDVector zFaces, aFaces;
	std::optional<WKB2D::Result> wkb;
	void CalculateWKB(long double halfLifeScale);
	struct ValleyRow { int optimum, first, last; }; // zero-based mass indices
	std::vector<ValleyRow> valley;
	bool IsMononucleus(long double x, long double y) const;
	long double CoarsePotential(int i, int j) const;
	std::pair<int, int> FirstPostBarrierCell() const;
	void CheckValleyConnectivity(const std::vector<char>& mask) const;
	struct BarrierCut {
		long double z, a, slope;
		long double side(long double Z, long double A) const {
			return (Z - z) + slope * (A - a);
		}
	};
	BarrierCut ExitNormal() const;
	long double CellProbability(const LDDVector& psiSq, int Z, int A, const BarrierCut* cut = nullptr) const;
	
	

};

