#include "S2D.h"
#include <Eigen/SparseCholesky>
#include <Eigen/OrderingMethods>
#include <utility>

namespace {

// Shift-invert operator for Spectra: y = (H - sigma*I)^{-1} x.
// H is symmetric, so a sparse LDL^T with AMD ordering replaces the SparseLU
// used by Spectra::SparseSymShiftSolve.
class LDLTShiftSolve {
public:
	using Scalar = long double;

private:
	using SpMat = Eigen::SparseMatrix<long double>;
	using Vec = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
	const SpMat& H;
	Eigen::SimplicialLDLT<SpMat, Eigen::Lower, Eigen::AMDOrdering<int>> solver;

public:
	explicit LDLTShiftSolve(const SpMat& matrix) : H(matrix) {}
	Eigen::Index rows() const { return H.rows(); }
	Eigen::Index cols() const { return H.cols(); }

	void set_shift(const Scalar& sigma) {
		solver.setShift(-sigma);
		solver.compute(H);
		if (solver.info() != Eigen::Success || !(solver.vectorD().array() > 0).all())
			throw std::invalid_argument("LDLTShiftSolve: factorization failed");
	}

	void perform_op(const Scalar* x_in, Scalar* y_out) const {
		Eigen::Map<const Vec> x(x_in, H.cols());
		Eigen::Map<Vec> y(y_out, H.rows());
		y.noalias() = solver.solve(x);
	}
};
}

S2D::S2D(int Ztot, int Atot) : V(Ztot / 2, LDVector(Atot / 2 + 20, 0.0)), Bz(Ztot / 2, LDVector(Atot / 2 + 20, 0.0)),GridZ(Ztot/2),GridA(Atot/2+20) {
	this->Ztot = Ztot;
	this->Atot = Atot;

	deltaZ = 2.0L / Ztot;
	deltaA = 2.0L / Atot;

	hbar = 197.3269804L;


	std::ifstream f("srs/Atot_"+std::to_string(Atot) + "_Ztot_"+std::to_string(Ztot) + "/V_J_0.0_C_0.850.txt");
	for (int i{}; i < Ztot / 2; i++) {
		for (int j{}; j < Atot / 2 + 20; j++) {
			f >> V[i][j];
		}
	}
	Vmin = V[0][0];
	Vmax = V[0][0];
	for (int i{}; i < Ztot / 2; i++) {
		for (int j{}; j < Atot / 2 + 20; j++) {
			if (Vmin > V[i][j]) {
				Vmin = V[i][j];
			}
			if (Vmax < V[i][j]) {
				Vmax = V[i][j];
			}
		}
	}
	std::cout << "Vmin = " << Vmin << "\n";
	std::cout << "Vmax = " << Vmax << "\n";
	f.close();


	std::ifstream ff("srs/Atot_" + std::to_string(Atot) + "_Ztot_" + std::to_string(Ztot) + "/J_0.0_C_0.850.txt");
	for (int i{}; i < Ztot / 2; i++) {
		for (int j{}; j < Atot / 2 + 20; j++) {
			ff >> Bz[i][j];
		}
	}
	ff.close();

	std::cout << "All data read\n";

	// Coarse table row i is fragment charge Z=i+1; column j is mass A=j+1.
	for (int i=0; i < Ztot / 2; i++) {
		GridZ[i] = deltaZ * (i+1);
	}
	for (int i = 0; i < Atot / 2 + 20; i++) {
		GridA[i] = deltaA * (i+1);
	}

	Vfit = -2.75L;

	Verbose = false;
	kkk =15;
	start = -(kkk-1)/2;
	id0 = 0, id1 = 2;

	hx = deltaZ / kkk;
	hy = deltaA / kkk;

	Ecount = 10;
	Lx = GridZ[Ztot / 2 - 1];
	Ly = GridA[Atot / 2 + 20 - 1];
	UniformGrid();

	m = 400;
	basis.reserve(m);
	

	pi = std::acos(-1.0L);
	hBAR = 6.5821195690e-22L;
	std::cout << "Initial parameters:\nZ,A = "<<Ztot<<" "<<Atot<<"\nNZ, NA = " << NZ << " " << NA << "\nN : " << N << "\n" << "Ecount : " << Ecount << "\n";
}


std::string S2D::OutputDir(const std::string& root) const {
	return root + "/Atot_" + std::to_string(Atot) + "_Ztot_" + std::to_string(Ztot)
		+ (valley.empty() ? "" : "/valley");
}

void S2D::UseConnectedValley() {
	// Each row starts at its minimum. A bridge must be reachable from both
	// minima without crossing a cell excluded by the original potential.
	std::vector<ValleyRow> strip;
	for (const auto& row : V) {
		const auto m = std::min_element(row.begin(), row.end());
		if (m == row.end() || !(*m < Vmax - 1e-9L))
			throw std::runtime_error("No active valley cell at Z=" + std::to_string(strip.size() + 1));
		const int j = static_cast<int>(m - row.begin());
		strip.push_back({j, j, j});
	}

	for (int i = 1; i < static_cast<int>(strip.size()); ++i) {
		auto& left = strip[i - 1];
		auto& right = strip[i];
		const int a = left.optimum, b = right.optimum;
		const int step = (a <= b) ? 1 : -1;
		int from = a, to = b;
		while (from != b && V[i - 1][from + step] < Vmax - 1e-9L) from += step;
		while (to != a && V[i][to - step] < Vmax - 1e-9L) to -= step;
		if ((from - to) * step < 0)
			throw std::runtime_error("No active valley bridge between Z=" + std::to_string(i)
				+ " and Z=" + std::to_string(i + 1));

		// Prefer a common mass nearest the midpoint, then the lower potential sum.
		auto rank = [&](int j) {
			return std::make_pair(std::abs(2 * j - a - b), V[i - 1][j] + V[i][j]);
		};
		int bridge = std::min(from, to);
		for (int j = bridge + 1; j <= std::max(from, to); ++j)
			if (rank(j) < rank(bridge)) bridge = j;
		left.first = std::min(left.first, bridge);
		left.last = std::max(left.last, bridge);
		right.first = std::min(right.first, bridge);
		right.last = std::max(right.last, bridge);
	}
	valley = std::move(strip);
}

long double S2D::CoarsePotential(int i, int j) const {
	if (!valley.empty() && (j < valley[i].first || j > valley[i].last)) return Vmax;
	return V[i][j];
}

void S2D::CheckValleyConnectivity(const std::vector<char>& mask) const {
	// Check the actual stencil, including the special mononucleus boundary.
	std::vector<char> seen(mask.size(), 0);
	std::vector<int> nodes;
	auto visit = [&](int k) {
		if (mask[k] && !seen[k]) {
			seen[k] = 1;
			nodes.push_back(k);
		}
	};
	visit(0);
	const int stride = static_cast<int>(NA);
	for (std::size_t p = 0; p < nodes.size(); ++p) {
		const int k = nodes[p];
		if (k >= stride) visit(k - stride);
		if (k + stride < static_cast<int>(mask.size())) visit(k + stride);
		if (k % stride > 0) visit(k - 1);
		if (k % stride + 1 < stride) visit(k + 1);
	}
	if (nodes.empty() || nodes.size() != back.size())
		throw std::runtime_error("The fine-grid valley is disconnected from the mononucleus");
}

static int CellIndex(long double x, const LDVector& G, long double d) {
	const int n = (int)G.size();
	if (x < d / 2 || x >= (n + 0.5L) * d) return -1;
	int i = static_cast<int>(std::floor(x / d + 0.5L)) - 1;
	// Compute a shared face once by its half-integer coordinate. Forming
	// it separately from each neighbor's center creates gaps from rounding.
	if (x < (i + 0.5L) * d) --i;
	else if (x >= (i + 1.5L) * d) ++i;
	return i >= 0 && i < n ? i : -1;
}

bool S2D::IsMononucleus(long double x, long double y) const {
	if (x < GridZ[1] && y < GridA[1]) return true;
	// Close the half-cell gap up to the lower A face of He-3.
	if (x >= GridZ[1] - deltaZ / 2 && x < GridZ[1] &&
		y < GridA[2] - deltaA / 2 && CoarsePotential(1, 2) < Vmax - 1e-9L)
		return true;
	// Include the physical Z=1 channels.
	if (CellIndex(x, GridZ, deltaZ) != 0) return false;
	const int j = CellIndex(y, GridA, deltaA);
	return j >= 0 && V[0][j] < Vmax - 1e-9L;
}

long double S2D::Potential(long double x, long double y) {

	if (IsMononucleus(x, y)) {
		return Vfit;
	}
	if (x > GridZ[1] && y < GridA[1]) {
		return Vmax;
	}
	{
		const int i = CellIndex(x, GridZ, deltaZ);
		const int j = CellIndex(y, GridA, deltaA);
		if (i >= 0 && j >= 0) return CoarsePotential(i, j);
	}
	return Vmax;

	//return (x-0.5)*(x-0.5)+(y-0.5)*(y-0.5);
	//return x * x + y * y - 2 * x * y;
	//return 0;
}


long double S2D::InvMassZ(long double x, long double y) {
	
	if (IsMononucleus(x, y)) {
		return 0.01L*Bz[1][3];
	}
	{
		const int i = CellIndex(x, GridZ, deltaZ);
		const int j = CellIndex(y, GridA, deltaA);
		if (i >= 0 && j >= 0) return inverseMassScale * Bz[i][j];
	}
	return inverseMassScale * Bz[1][3];

	//return 2 / hbar / hbar;
}

long double S2D::InvMassA(long double x, long double y) {
	
	if (IsMononucleus(x, y)) {
		return 0.01L*2*Bz[1][3];
	}
	{
		const int i = CellIndex(x, GridZ, deltaZ);
		const int j = CellIndex(y, GridA, deltaA);
		if (i >= 0 && j >= 0) return inverseMassScale *Bz[i][j];
	}
	return inverseMassScale *Bz[1][3];

	//return 2 / hbar / hbar;
}


void S2D::Print_Potential() {
	std::string str = "/Potential" + OutputSuffix() + ".txt";
	const auto path = OutputDir("Maps");
	std::filesystem::create_directories(path);

	std::ofstream f(path+str);
	UniformGrid();
	for (int i{}; i < NZ; i++) {
		for (int j{}; j < NA; j++) {
			f << Potential(X[i], Y[j]) << " ";
		}
		f << "\n";
	}
	f.close();

}

void S2D::Print_InvMassZ() {
	std::string str = "/InvMassZ" + OutputSuffix() + ".txt";
	const auto path = OutputDir("Maps");
	std::filesystem::create_directories(path);

	std::ofstream f(path + str);
	UniformGrid();
	for (int i{}; i < NZ; i++) {
		for (int j{}; j < NA; j++) {
			f << InvMassZ(X[i], Y[j]) << " ";
		}
		f << "\n";
	}
	f.close();

}

void S2D::Print_InvMassA() {
	std::string str = "/InvMassA" + OutputSuffix() + ".txt";
	const auto path = OutputDir("Maps");
	std::filesystem::create_directories(path);

	std::ofstream f(path + str);
	UniformGrid();
	for (int i{}; i < NZ; i++) {
		for (int j{}; j < NA; j++) {
			f << InvMassA(X[i], Y[j]) << " ";
		}
		f << "\n";
	}
	f.close();

}




SparseMatrix S2D::MatrixSetup() {
	UniformGrid();
	const long double coef = hbar * hbar / 2.0;

	std::vector<long double> V(NZ * NA);
	std::vector<char>   mask(NZ * NA);
	Bnode.assign(NZ * NA, 0.0);                  
	for (int i = 0; i < NZ; ++i)
		for (int j = 0; j < NA; ++j) {
			const int k = i * NA + j;
			V[k] = Potential(X[i], Y[j]);
			Bnode[k] = InvMassZ(X[i], Y[j]);     
			mask[k] = (V[k] < Vmax - 1e-9L);
		}

	id.assign(NZ * NA, -1);
	back.clear();
	for (int k = 0; k < NZ * NA; ++k)
		if (mask[k]) { id[k] = (int)back.size(); back.push_back(k); }
	if (!valley.empty()) CheckValleyConnectivity(mask);
	const std::size_t Na = back.size();

	std::vector<long double>      values;
	std::vector<std::size_t> col_idx;
	std::vector<std::size_t> row_ptr(Na + 1);
	values.reserve(5 * Na);
	col_idx.reserve(5 * Na);

	const long double r = AZScale;
	for (int i = 0; i < NZ; ++i) {
		for (int j = 0; j < NA; ++j) {
			const int k = i * NA + j;
			if (!mask[k]) continue;
			row_ptr[id[k]] = values.size();

			const long double w = wx[i] * wy[j];
			const long double bk = Bnode[k] / w;

			// Active neighbors share a face. Masked faces carry zero flux
			// in the valley or have zero Dirichlet value in the full domain.
			const bool neumann = !valley.empty();
			auto face = [&](int neighbor, long double area,
			                long double spacing, long double width) {
				if (mask[neighbor]) return coef * area / spacing;
				return neumann ? 0.0L : coef * area / (width / 2);
			};
			const long double Kim = i > 0 ? face(k - NA, wy[j], Hx[i - 1], wx[i]) : 0.0L;
			const long double Kip = i + 1 < NZ ? face(k + NA, wy[j], Hx[i], wx[i]) : 0.0L;
			const long double Kjm = j > 0 ? r * face(k - 1, wx[i], Hy[j - 1], wy[j]) : 0.0L;
			const long double Kjp = j + 1 < NA ? r * face(k + 1, wx[i], Hy[j], wy[j]) : 0.0L;
			const long double diagonal = V[k] + bk * (Kim + Kip + Kjm + Kjp);

			auto off = [&](int nk, long double K, long double wn) {
				if (K == 0.0 || !mask[nk]) return;
				values.push_back(-K * std::sqrt(bk * Bnode[nk] / wn));
				col_idx.push_back(id[nk]);
				};

			// ������� ������� �� �����������: k-NA, k-1, k, k+1, k+NA
			if (i > 0)      off(k - NA, Kim, wx[i - 1] * wy[j]);
			if (j > 0)      off(k - 1, Kjm, wx[i] * wy[j - 1]);
			values.push_back(diagonal); col_idx.push_back(id[k]);
			if (j + 1 < NA) off(k + 1, Kjp, wx[i] * wy[j + 1]);
			if (i + 1 < NZ) off(k + NA, Kip, wx[i + 1] * wy[j]);
		}
	}
	row_ptr[Na] = values.size();

	// �� �� ������� � ������� Eigen: ����� ��� ������������ � shift-invert (GSSolver)
	std::vector<Eigen::Triplet<long double>> trip;
	trip.reserve(values.size());
	for (std::size_t r = 0; r < Na; ++r)
		for (std::size_t p = row_ptr[r]; p < row_ptr[r + 1]; ++p)
			trip.emplace_back((int)r, (int)col_idx[p], values[p]);
	Hsp.resize((int)Na, (int)Na);
	Hsp.setFromTriplets(trip.begin(), trip.end());

	return SparseMatrix(Na, std::move(values), std::move(col_idx), std::move(row_ptr));
}



long double S2D::Dot(
	const LDVector& a,
	const LDVector& b
) {
	if (a.size() != b.size())
		throw std::invalid_argument("Vector sizes differ");

	long double result = 0.0;

	for (std::size_t i = 0; i < a.size(); ++i)
		result += a[i] * b[i];

	return result;
}


long double S2D::Norm(const LDVector& a) {
	return sqrt(Dot(a, a));
}

void S2D::Orthogonalize(LDVector& v, const LDVector& q) {
	const long double projection = Dot(v, q);

	for (std::size_t i = 0; i < v.size(); ++i)
		v[i] -= projection * q[i];
}


void S2D::LanczosTridiagonalization() {
	
	auto H = MatrixSetup();
	long double eps = 1e-14L;
	size_t N = H.Size();

	LDVector q(N, 0);
	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_int_distribution<> dist(0, 1);
	for (int i{}; i < N; i++) {
		q[i] = dist(gen);
	}
	long double q_norm = Norm(q);
	for (long double& v : q)
		v /= q_norm;

	// ������ ��� ����������� ������� ��� ������ ���������������.
	
	

	LDVector q_prev(N, 0.0);
	//LDVector z(N, 0);


	long double beta_prev = 0.0;
	int cc = 1;
	for (size_t k = 0; k < m; ++k) {
		
		if (1. * k / m > cc * 0.1) {
			std::cout << "Tridiagonalization progress : " << 100. * k / m << "\n";
			cc++;
		}
		
		// ��������� ������� ������.
		basis.push_back(q);

		 //z = H*q.
		std::vector<long double> z = H.Multiply(q);
		//for (int i{}; i < N; i++) {
		//	z[i] = 0;
		//}
		//H.Multiply(q,z);

		const long double z_norm = Norm(z);

		// ��������� alpha_k.
		long double alpha_k = Dot(q, z);

		alpha.push_back(alpha_k);

		// z = H*q - alpha*q - beta_k*q_prev.
		for (size_t i = 0; i < N; ++i) {
			z[i] -= alpha_k * q[i];
			z[i] -= beta_prev * q_prev[i];
		}

		// ������ ��������� ���������������.

		for (int pass = 0; pass < 1; ++pass) {
			for (const auto& q_old : basis) {
				Orthogonalize(z, q_old);
			}
		}

		const long double beta_k = Norm(z);

		// �������� �� ���������� ��������.
		if (beta_k <= eps * std::max(1.0L, z_norm))
			break;

		// ��������� ��������: ��������� ������ ��� �� �����.
		if (k + 1 == m)
			break;

		beta.push_back(beta_k);

		// ��������� � ���������� �������.
		q_prev = std::move(q);

		q = std::move(z);

		for (long double& v : q)
			v /= beta_k;

		beta_prev = beta_k;
	}

	std::cout << "alpha,beta size = " << alpha.size() << " " << beta.size() << "\n";
	std::cout << "basis size XxY = " << basis.size() << " " << basis[0].size() << "\n";
}

void S2D::Test_MatrixSnippet() {
	std::ofstream f("trid_snippet" + OutputSuffix() + ".txt");
	
	int depth = 10;
	auto H = MatrixSetup();
	std::cout << "size = " << H.Size()<<"\n";
	
	for (int i{}; i < depth; i++) {
		for (int j{}; j < depth; j++) {
			f << H.Get(i, j) << " ";
		}
		f << "\n";
	}
	
	f.close();
}












int S2D::NegCount(long double sigma) {
	long double d = alpha[0] - sigma;
	int count = 0;
	if (d < 0) {
		count++;
	}

	long double eps = 1e-13L;

	for (int i = 1; i < m; i++) {

		if (std::abs(d) < eps) {
			d = (d >= 0.0) ? eps : -eps;
		}

		d = ((alpha[i] - sigma)) - (beta[i - 1] * beta[i - 1]) / d;

		if (d < 0) {
			count++;
		}
	}
	return count;
}

long double S2D::Bisection(long double a, long double b, int target_id, long double eps) {
	long double mid;
	while (b - a > eps) {
		mid = (b + a) / 2;
		if (NegCount(mid) > target_id) {
			b = mid;
		}
		else {
			a = mid;
		}
	}
	return (a + b) / 2;
}

void S2D::FirstEigVals(int n) {
	//MatrixSetup();
	LanczosTridiagonalization();

	
	long double Gmin = Vmin;
	long double Gmax = Vmin + 60;

	Eigenvals.assign(n,0);

	#pragma omp parallel for schedule(static)
	for (int i = 0; i < n; i++) {
		Eigenvals[i] = Bisection(Gmin, Gmax, i);
	}

}

void S2D::PrintEigVals() {
	FirstEigVals(Ecount);
	for (int i = 0; i < Ecount; i++) {
		std::cout<<"E = "<<Eigenvals[i]<<"\n";
	}
}


void S2D::SolveTridiagonal(const LDVector& diag, const LDVector& offdiag, const LDVector& rhs, LDVector& out) {

	int N = diag.size();
	out.resize(N);

	std::vector<long double> alpha(N - 1);
	std::vector<long double> beta(N);

	alpha[0] = -offdiag[0] / diag[0];
	beta[0] = rhs[0] / diag[0];

	for (int i = 0; i < N - 2; ++i) {
		long double denom = alpha[i] * offdiag[i] + diag[i + 1];
		alpha[i + 1] = -offdiag[i + 1] / denom;
		beta[i + 1] = (rhs[i + 1] - offdiag[i] * beta[i]) / denom;
	}

	long double denom = diag[N - 1] + offdiag[N - 2] * alpha[N - 2];
	beta[N - 1] = (rhs[N - 1] - offdiag[N - 2] * beta[N - 2]) / denom;

	out[N - 1] = beta[N - 1];
	for (int i = N - 2; i >= 0; i--) {
		out[i] = alpha[i] * out[i + 1] + beta[i];
	}

}

long double S2D::ResidualNorm(long double E, const LDVector& v)
{
	long double sum = 0.0;

	int N = alpha.size();
	long double r = (alpha[0] - E) * v[0] + beta[0] * v[1];
	sum += r * r;

	for (int i = 1; i < N - 1; ++i)
	{
		r = beta[i - 1] * v[i - 1]
			+ (alpha[i] - E) * v[i]
			+ beta[i] * v[i + 1];
		sum += r * r;
	}

	r = beta[N - 2] * v[N - 2]
		+ (alpha[N - 1] - E) * v[N - 1];
	sum += r * r;

	return std::sqrt(sum);
}


void S2D::InverseIteration(long double En, LDVector& out) {
	int N = alpha.size();
	LDVector v(N);
	LDVector v_prev(N);
	LDVector new_diag(N);
	v[3] = 1;
	int MAX_ITER = 100;

	long double eps = 1e-13L;

	for (int j{}; j < N; j++) {
		new_diag[j] = alpha[j] - En;
	}
	for (int i{}; i < MAX_ITER; i++) {
		v_prev = v;
		SolveTridiagonal(new_diag, beta, v_prev, v);


		long double vnorm = Norm(v);

		if (vnorm == 0.0)
			throw std::runtime_error("Inverse iteration: zero vector");

		for (int j{}; j < N; j++) {
			v[j] /= vnorm;
		}

		if (ResidualNorm(En, v) < eps) {
			break;
		}
	}

	for (int i{}; i < N; i++) {
		out[i] = v[i];
	}
}


void S2D::EigenVectors() {
	FirstEigVals(Ecount);
	std::cout << "Eigenvals calculated\n";
	for (int i = 0; i < Ecount; i++) {
		std::cout << "E_"+std::to_string(i)+" = " << Eigenvals[i] << "\n";
	}
	LDVector NormVec(Ecount, 0);
	LDDVector vecArr(N, LDVector(Ecount));
	std::cout << "N " << N << "\n";

	long double step=hx*hy;

	//NormVec.assign(Ecount, 0.0);
	//vecArr.assign(N, LDVector(Ecount));

	#pragma omp parallel for schedule(dynamic)
	for (int j = 0; j < Ecount; j++) {
		std::vector<long double> v_s(m, 0.0);
		std::vector<long double> v(N, 0.0);
		InverseIteration(Eigenvals[j], v_s);
		
		for (int i{}; i < N; i++) {
			for (int j{}; j < m; j++) {
				v[i] += basis[j][i] * v_s[j];
			}

			vecArr[i][j] = v[i] * v[i];
		}
	}

	#pragma omp parallel for schedule(dynamic)
	for (int j = 0; j < Ecount; j++) {

		long double sum = 0.0;

		for (int i = 0; i < NZ; i++) {
			for (int k = 0; k < NA; ++k)
				sum += wx[i] * wy[k] * vecArr[i * NA + k][j];
		}
		NormVec[j] = sum;
	}

	#pragma omp parallel for schedule(dynamic)
	for (int j = 0; j < Ecount; j++) {
		for (int i{}; i < N; i++) {
			vecArr[i][j] /= NormVec[j];
		}
	}
	std::cout << "Vectors normalized\n";

	const auto path = OutputDir("res");

	std::filesystem::create_directories(path);

	for (int j{}; j < Ecount; j++) {
		std::filesystem::path file_path = std::filesystem::path(path) / ("psiSq" + std::to_string(j) + OutputSuffix() + ".txt");
		std::ofstream f(file_path);

		for (int i{}; i < NZ; i++) {
			for (int k{}; k < NA; k++) {
				f << vecArr[i*NA+k][j] << " ";
			}
			f << "\n";
		}

		f.close();
		std::cout << "\nPsiSq written in " << path << "\n";
	}
	
}

void S2D::CalculateSteps() {

	Hx.assign(X.size() - 1,0);
	Hy.assign(Y.size() - 1,0);

	for (int i = 0; i < Hx.size(); ++i)
		Hx[i] = X[i + 1] - X[i];

	for (int j = 0; j < Hy.size(); ++j)
		Hy[j] = Y[j + 1] - Y[j];
}



void S2D::UniformGrid() {
	if (kkk < 1) throw std::invalid_argument("kkk must be positive");
	// Staircase jumps are at half integers. Split the interval around 2
	// at the mononucleus face as well, on both axes.
	auto makeAxis = [this](int last, long double delta, LDVector& faces,
	                       LDVector& centers, LDVector& widths) {
		faces.assign(1, 0.0L);
		auto append = [&](long double left, long double right, int count) {
			for (int n = 1; n <= count; ++n)
				faces.push_back((left + (right - left) * n / count) * delta);
		};
		const int half = kkk / 2 + kkk % 2;
		append(0, 0.5L, half);
		for (int n = 1; n < last; ++n) {
			if (n != 2) {
				append(n - 0.5L, n + 0.5L, kkk);
			} else {
				append(1.5L, 2.0L, half);
				append(2.0L, 2.5L, half);
			}
		}
		append(last - 0.5L, last, half);
		centers.resize(faces.size() - 1);
		widths.resize(centers.size());
		for (std::size_t n = 0; n < centers.size(); ++n) {
			centers[n] = (faces[n] + faces[n + 1]) / 2;
			widths[n] = faces[n + 1] - faces[n];
		}
	};
	makeAxis(Ztot / 2, deltaZ, zFaces, X, wx);
	makeAxis(Atot / 2 + 20, deltaA, aFaces, Y, wy);
	NZ = X.size();
	NA = Y.size();
	N = NZ * NA;
	hx = deltaZ / kkk;
	hy = deltaA / kkk;
	CalculateSteps();
	std::cout << "Grid arranged: " << NZ << " x " << NA << '\n';
}



void S2D::PlotGrid() {


	std::ofstream file("Grid/Grid" + OutputSuffix() + ".txt");
	
	file << std::setprecision(3);

	for (long double y : Y) {
		for (long double x : X)
			file << x << " " << y << "\n";

		file << "\n";
	}

	for (long double x : X) {
		for (long double y : Y)
			file << x << " " << y << "\n";

		file << "\n";
	}

	file.close();
}




long double S2D::GSSolver(long double V, Eigen::Matrix<long double, Eigen::Dynamic, 1>& evals, Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>& evecs, bool info) {
	using namespace Spectra;
	Vfit = V;
	auto H = MatrixSetup();          
	const int Na = back.size();
	const int nev = Ecount;         


	const long double sigma = std::min(Vmin, Vfit) - 1.0;
	const int ncv_si = std::min(Na, std::max(2 * nev + 1, 20));
	bool ok = false;
	auto shiftInvert = [&](auto& op) {
		SymEigsShiftSolver<std::decay_t<decltype(op)>> eigs(op, nev, ncv_si, sigma);
		eigs.init();
		eigs.compute(SortRule::LargestMagn, 1000, 1e-18L);
		if (eigs.info() == CompInfo::Successful) {
			evals = eigs.eigenvalues();
			evecs = eigs.eigenvectors();
			ok = true;
			if (info) {
				std::cout << "Shift-invert, sigma = " << sigma << "\n";
				std::cout << "Iterations: " << eigs.num_iterations() << '\n';
				std::cout << "Operations: " << eigs.num_operations() << '\n';
			}
		}
	};
	try {
		LDLTShiftSolve op(Hsp);
		shiftInvert(op);
	} catch (const std::invalid_argument&) {
		std::cerr << "Retrying shift-invert with SparseLU\n";
		SparseSymShiftSolve<long double> op(Hsp);
		shiftInvert(op);
	}
	if (!ok) {

		std::cout << "Shift-invert failed, fallback to regular mode\n";
		SpectraMatrix op(H);
		const int ncv = std::min(Na, 15 * Ecount);
		SymEigsSolver<SpectraMatrix> eigs(op, nev, ncv);
		eigs.init();
		eigs.compute(SortRule::SmallestAlge, 500, 1e-18L, SortRule::SmallestAlge);
		if (eigs.info() == CompInfo::Successful) {
			evals = eigs.eigenvalues();
			evecs = eigs.eigenvectors();
			ok = true;
		}
	}
	if (!ok) {
		std::cout << "Spectra did not converge!\n";
		return -100;
	}


	{
		std::vector<int> ord(evals.size());
		for (int i = 0; i < (int)ord.size(); i++) ord[i] = i;
		std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals(a) < evals(b); });
		Eigen::Matrix<long double, Eigen::Dynamic, 1> ev(evals.size());
		Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> vv(evecs.rows(), evecs.cols());
		for (int i = 0; i < (int)ord.size(); i++) { ev(i) = evals(ord[i]); vv.col(i) = evecs.col(ord[i]); }
		evals = ev; evecs = vv;
	}

	// Quadrature weights cancel in the norm of psi = q * sqrt(B/w).
	// Only the origin density is needed during fitting.
	for (int j = 0; id[0] >= 0 && j < Ecount; ++j) {
		long double norm = 0;
		for (int a = 0; a < Na; ++a) {
			const long double q = evecs(a, j);
			norm += Bnode[back[a]] * q * q;
		}
		const long double origin = evecs(id[0], j);
		if (Bnode[0] * origin * origin / (wx[0] * wy[0] * norm) > 0.01L) {
			id0 = j;
			return evals(j);
		}
	}
	std::cout << "GSSolver: no state with |psi(0,0)|^2 > 0.01\n";
	return -100;
}


// Return zero-based table indices. Keep the low-Z and low-A decay channels
// out of the SF search. Once entered, the well extends past shell peaks.
std::pair<int, int> S2D::FirstPostBarrierCell() const {
	for (int i = 10; i < Ztot / 2; ++i)
		for (int j = 10; j < Atot / 2 + 20; ++j)
			if (CoarsePotential(i, j) < 0.0L) return {i, j};
	return {-1, -1};
}

bool S2D::StitchPostBarrierTail(
	long double energy,
	Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>& evecs
) {
	if (id0 < 0 || id0 >= evecs.cols() || evecs.rows() != Hsp.rows()) {
		std::cerr << "Post-barrier solve skipped: eigenvector and Hamiltonian sizes differ.\n";
		return false;
	}

	const auto [fx, fy] = FirstPostBarrierCell();
	if (fx < 0) {
		std::cerr << "Post-barrier solve skipped: no V<0 point found.\n";
		return false;
	}

	// The stitching interface (Z=2,A=4) is independent of the SF integration cut.
	constexpr int innerCoarseZ = 1;
	constexpr int innerCoarseA = 3;
	if (innerCoarseZ + 1 >= static_cast<int>(GridZ.size()) ||
		innerCoarseA + 1 >= static_cast<int>(GridA.size())) {
		std::cerr << "Barrier/post-barrier solve skipped: configured interface is outside the coarse grid.\n";
		return false;
	}
	const long double firstZ = GridZ[innerCoarseZ];
	const long double firstA = GridA[innerCoarseA];
	const long double firstPostZ = GridZ[fx];
	const long double firstPostA = GridA[fy];
	const int activeSize = static_cast<int>(back.size());
	std::vector<int> activeToPost(activeSize, -1);
	std::vector<int> postToActive;
	postToActive.reserve(activeSize);

	// Include positive-potential cells after the first crossing as well.
	for (int a = 0; a < activeSize; ++a) {
		const int fineIndex = back[a];
		const int iz = fineIndex / static_cast<int>(NA);
		const int ia = fineIndex % static_cast<int>(NA);
		const bool inBarrierQuadrant = X[iz] >= firstZ && Y[ia] >= firstA;
		const bool inPostBarrierRegion = X[iz] >= firstPostZ && Y[ia] >= firstPostA;
		if (!inBarrierQuadrant && !inPostBarrierRegion) continue;
		activeToPost[a] = static_cast<int>(postToActive.size());
		postToActive.push_back(a);
	}

	const int postSize = static_cast<int>(postToActive.size());
	if (postSize == 0) {
		std::cerr << "Barrier/post-barrier solve skipped: the selected region has no active nodes.\n";
		return false;
	}

	using LDTriplet = Eigen::Triplet<long double>;
	std::vector<LDTriplet> triplets;
	triplets.reserve(5 * postSize);
	Eigen::Matrix<long double, Eigen::Dynamic, 1> rhs(postSize);
	rhs.setZero();

	// Hsp is the symmetric transformed Hamiltonian used by Spectra. Keeping
	// this basis means the shift-invert eigenproblem and the tail equation use
	// exactly the same discretized operator.
	for (int col = 0; col < Hsp.outerSize(); ++col) {
		for (Eigen::SparseMatrix<long double>::InnerIterator it(Hsp, col); it; ++it) {
			const int postRow = activeToPost[it.row()];
			if (postRow < 0) continue;

			const int postCol = activeToPost[it.col()];
			if (postCol >= 0) {
				long double value = it.value();
				if (it.row() == it.col()) value -= energy;
				triplets.emplace_back(postRow, postCol, value);
			}
			else {
				rhs(postRow) -= it.value() * evecs(it.col(), id0);
			}
		}
	}

	Eigen::SparseMatrix<long double> postHamiltonian(postSize, postSize);
	postHamiltonian.setFromTriplets(triplets.begin(), triplets.end());
	postHamiltonian.makeCompressed();

	using TailMatrix = Eigen::SparseMatrix<long double>;
	using TailVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
	TailVector postSolution;
	long double relativeResidual = 0;
	long double maxRowResidual = 0;
	auto solveTail = [&](auto& solver) {
		postSolution = solver.solve(rhs);
		if (solver.info() != Eigen::Success || !postSolution.allFinite()) return false;
		const TailVector residual = postHamiltonian * postSolution - rhs;
		const long double scale = postHamiltonian.norm() * postSolution.norm() + rhs.norm();
		relativeResidual = residual.norm() / std::max(scale, std::numeric_limits<long double>::min());
		// A small global residual can hide noise where the wavefunction
		// is tiny. Validate the linear solve against the scale of each row.
		TailVector rowScale = rhs.cwiseAbs();
		for (int col = 0; col < postHamiltonian.outerSize(); ++col) {
			const long double magnitude = std::abs(postSolution(col));
			for (TailMatrix::InnerIterator it(postHamiltonian, col); it; ++it)
				rowScale(it.row()) += std::abs(it.value()) * magnitude;
		}
		maxRowResidual = 0;
		for (int row = 0; row < postSize; ++row) {
			const long double relative = std::abs(residual(row)) /
				std::max(rowScale(row), std::numeric_limits<long double>::min());
			if (!std::isfinite(relative)) return false;
			maxRowResidual = std::max(maxRowResidual, relative);
		}
		return std::isfinite(relativeResidual) && maxRowResidual <= 1e-12L;
	};
	bool solved;
	{
		Eigen::SimplicialLDLT<TailMatrix> solver(postHamiltonian);
		// A negative outer-well level makes this block indefinite.
		// Accept LDLT only when the solution passes the residual check.
		solved = solver.info() == Eigen::Success && solveTail(solver);
	}
	if (!solved) {
		std::cerr << "Retrying barrier/post-barrier solve with SparseLU\n";
		Eigen::SparseLU<TailMatrix> solver;
		solver.compute(postHamiltonian);
		if (solver.info() != Eigen::Success || !solveTail(solver)) {
			std::cerr << "Tail solve failed.\n";
			return false;
		}
	}

	for (int p = 0; p < postSize; ++p)
		evecs(postToActive[p], id0) = postSolution(p);

	std::cout << "\nBarrier/post-barrier region stitched from coarse indices ("
		<< innerCoarseZ << "," << innerCoarseA << ") over " << postSize
		<< " nodes; relative residual = " << relativeResidual
		<< ", max row residual = " << maxRowResidual << "\n";
	return true;
}


void S2D::Spectra_Eig() {

	Eigen::Matrix<long double, Eigen::Dynamic, 1> evals;
	Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> evecs;
	
	std::cout << "Commencing operation\n";
	for (int it = 0; ; ++it) {
		const long double energy = GSSolver(Vfit, evals, evecs);
		if (energy == -100) throw std::runtime_error("GSSolver failed during fit");
		std::cout << "it " << it << ": Vfit = " << Vfit << ", E0 = " << energy << "\n";
		if (std::abs(energy) < 1e-15L) break;
		if (it >= 49) throw std::runtime_error("Zero-energy fit did not converge");

		// Hellmann-Feynman: dH/dVfit is the mononucleus projector.
		const auto q = evecs.col(id0);
		long double weight = 0;
		for (int a = 0; a < q.size(); ++a) {
			const int k = back[a];
			if (IsMononucleus(X[k / NA], Y[k % NA]))
				weight += q(a) * q(a);
		}
		const long double slope = weight / q.squaredNorm();
		if (!(slope > 0)) throw std::runtime_error("Invalid zero-energy fit slope");
		Vfit -= energy / slope;
	}
	const int Na = back.size();

	std::cout << "GS id: " << id0 << "\n";
	std::cout << "Eigenvalues:\n";
	std::cout << evals;
	

	

	if (id0 >= 0 && id0 < evals.size() && id0 < evecs.cols()) {
		using LDVectorX = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
		const int selectedId = id0;
		const long double selectedEnergy = evals(selectedId);
		
		LDVectorX qBefore;
		if (Verbose)
			qBefore = evecs.col(selectedId);

		const bool stitchSucceeded = StitchPostBarrierTail(selectedEnergy, evecs);
		if (!stitchSucceeded && FirstPostBarrierCell().first >= 0)
			throw std::runtime_error("Could not reconstruct the SF wavefunction tail");
		if (Verbose) {
			const auto qAfter = evecs.col(selectedId);
			const long double hamiltonianNorm = Hsp.norm();
			const LDVectorX residualBefore = Hsp * qBefore - selectedEnergy * qBefore;
			const LDVectorX residualAfter = Hsp * qAfter - selectedEnergy * qAfter;
			const LDVectorX residualChange = residualAfter - residualBefore;
			const long double residualBeforeNorm = residualBefore.norm();
			const long double residualAfterNorm = residualAfter.norm();
			const long double residualChangeNorm = residualChange.norm();
			const long double scale = hamiltonianNorm + std::abs(selectedEnergy);
			const long double residualBeforeScaled = residualBeforeNorm /
				std::max(scale * qBefore.norm(), std::numeric_limits<long double>::min());
			const long double residualAfterScaled = residualAfterNorm /
				std::max(scale * qAfter.norm(), std::numeric_limits<long double>::min());
			const long double rayleighBefore = selectedEnergy
				+ qBefore.dot(residualBefore) / qBefore.squaredNorm();
			const long double rayleighAfter = selectedEnergy
				+ qAfter.dot(residualAfter) / qAfter.squaredNorm();

			// Identify retained rows directly coupled to entries changed by stitching.
			// Their residual isolates the equation mismatch at the join.
			std::vector<char> changedNode(static_cast<std::size_t>(qBefore.size()), 0);
			std::vector<char> interfaceRow(static_cast<std::size_t>(qBefore.size()), 0);
			int changedNodeCount = 0;
			for (int i = 0; i < qBefore.size(); ++i) {
				if (qAfter(i) != qBefore(i)) {
					changedNode[i] = 1;
					++changedNodeCount;
				}
			}

			// Use |H| |q| + |E| |q| for both the changed tail and the retained interface.
			LDVectorX rowScaleBefore = std::abs(selectedEnergy) * qBefore.cwiseAbs();
			LDVectorX rowScaleAfter = std::abs(selectedEnergy) * qAfter.cwiseAbs();
			for (int col = 0; col < Hsp.outerSize(); ++col) {
				const long double beforeMagnitude = std::abs(qBefore(col));
				const long double afterMagnitude = std::abs(qAfter(col));
				for (Eigen::SparseMatrix<long double>::InnerIterator it(Hsp, col); it; ++it) {
					const long double h = std::abs(it.value());
					rowScaleBefore(it.row()) += h * beforeMagnitude;
					rowScaleAfter(it.row()) += h * afterMagnitude;
					if (changedNode[col] && !changedNode[it.row()]) interfaceRow[it.row()] = 1;
				}
			}

			long double tailRelativeBefore = 0.0L;
			long double tailRelativeAfter = 0.0L;
			int interfaceRowCount = 0;
			long double interfaceResidualBeforeSq = 0.0L;
			long double interfaceResidualAfterSq = 0.0L;
			long double interfaceResidualChangeSq = 0.0L;
			long double interfaceResidualBeforeMax = 0.0L;
			long double interfaceResidualAfterMax = 0.0L;
			long double interfaceRowScaleBeforeMax = 0.0L;
			long double interfaceRowScaleAfterMax = 0.0L;
			int worstInterfaceRow = -1;
			long double worstBeforeAbs = 0.0L, worstAfterAbs = 0.0L;
			long double worstScaleBefore = 0.0L, worstScaleAfter = 0.0L;
			long double worstRelativeBefore = 0.0L, worstRelativeAfter = 0.0L;
			for (int row = 0; row < qBefore.size(); ++row) {
				if (!changedNode[row] && !interfaceRow[row]) continue;
				const long double beforeAbs = std::abs(residualBefore(row));
				const long double afterAbs = std::abs(residualAfter(row));
				const long double relativeBefore = beforeAbs /
					std::max(rowScaleBefore(row), std::numeric_limits<long double>::min());
				const long double relativeAfter = afterAbs /
					std::max(rowScaleAfter(row), std::numeric_limits<long double>::min());
				if (changedNode[row]) {
					tailRelativeBefore = std::max(tailRelativeBefore, relativeBefore);
					tailRelativeAfter = std::max(tailRelativeAfter, relativeAfter);
					continue;
				}

				++interfaceRowCount;
				const long double changeAbs = std::abs(residualChange(row));
				interfaceResidualBeforeSq += residualBefore(row) * residualBefore(row);
				interfaceResidualAfterSq += afterAbs * afterAbs;
				interfaceResidualChangeSq += changeAbs * changeAbs;
				interfaceResidualBeforeMax = std::max(interfaceResidualBeforeMax, beforeAbs);
				interfaceResidualAfterMax = std::max(interfaceResidualAfterMax, afterAbs);
				interfaceRowScaleBeforeMax = std::max(interfaceRowScaleBeforeMax, relativeBefore);
				if (relativeAfter >= interfaceRowScaleAfterMax) {
					interfaceRowScaleAfterMax = relativeAfter;
					worstInterfaceRow = row;
					worstBeforeAbs = beforeAbs;
					worstAfterAbs = afterAbs;
					worstScaleBefore = rowScaleBefore(row);
					worstScaleAfter = rowScaleAfter(row);
					worstRelativeBefore = relativeBefore;
					worstRelativeAfter = relativeAfter;
				}
			}
			int worstFineZ = -1, worstFineA = -1;
			long double worstCoordZ = 0.0L, worstCoordA = 0.0L;
			if (worstInterfaceRow >= 0 && worstInterfaceRow < static_cast<int>(back.size())) {
				const int fineIndex = back[worstInterfaceRow];
				worstFineZ = fineIndex / static_cast<int>(NA);
				worstFineA = fineIndex % static_cast<int>(NA);
				worstCoordZ = X[worstFineZ];
				worstCoordA = Y[worstFineA];
			}

			const std::ios::fmtflags oldFlags = std::cout.flags();
			const std::streamsize oldPrecision = std::cout.precision();
			std::cout << std::scientific << std::setprecision(6)
				<< "\nFull eigenpair residual check for (Hsp-E)q; stitch "
				<< (stitchSucceeded ? "succeeded" : "skipped/failed") << ":\n"
				<< "  before: ||r||2 = " << residualBeforeNorm
				<< ", scaled = " << residualBeforeScaled << "\n"
				<< "  after:  ||r||2 = " << residualAfterNorm
				<< ", scaled = " << residualAfterScaled << "\n"
				<< "  ||r_after-r_before||2 = "
				<< residualChangeNorm << "\n"
				<< "  Rayleigh quotient before/after = " << rayleighBefore
				<< " / " << rayleighAfter << ", shifts from E = "
				<< (rayleighBefore - selectedEnergy) << " / "
				<< (rayleighAfter - selectedEnergy) << "\n"
				<< "  changed nodes = " << changedNodeCount
				<< ", adjacent retained rows = " << interfaceRowCount << "\n"
				<< "  Tail max row-scaled residual before/after: "
				<< tailRelativeBefore << " / " << tailRelativeAfter << "\n"
				<< "  interface ||r||2 before/after/change = "
				<< std::sqrt(interfaceResidualBeforeSq) << " / "
				<< std::sqrt(interfaceResidualAfterSq) << " / "
				<< std::sqrt(interfaceResidualChangeSq) << "\n"
				<< "  interface max |r_i| before/after = "
				<< interfaceResidualBeforeMax << " / " << interfaceResidualAfterMax << "\n"
				<< "  interface max row-scaled residual before/after = "
				<< interfaceRowScaleBeforeMax << " / " << interfaceRowScaleAfterMax << "\n"
				<< "  worst interface row (active,fineZ,fineA; coordZ,coordA) = ("
				<< worstInterfaceRow << "," << worstFineZ << "," << worstFineA << "; "
				<< worstCoordZ << "," << worstCoordA << ")\n"
				<< "  worst row |r| before/after = " << worstBeforeAbs << " / "
				<< worstAfterAbs << ", row scales = " << worstScaleBefore << " / "
				<< worstScaleAfter << ", row-scaled = " << worstRelativeBefore << " / "
				<< worstRelativeAfter << "\n";
			std::cout.flags(oldFlags);
			std::cout.precision(oldPrecision);

		}
	}

	Eigenvals.assign(evals.size(), 0);
	for (int i{}; i < evals.size(); i++) {
		Eigenvals[i] = evals(i);
	}




	
	LDVector NormVec(Ecount, 0.0L);
	for (int j = 0; j < Ecount; ++j) {
		for (int a = 0; a < Na; ++a) {
			const long double q = evecs(a, j);
			NormVec[j] += Bnode[back[a]] * q * q;
		}
	}
	auto density = [&](std::size_t k, int state) {
		const int row = id[k];
		if (row < 0) return 0.0L;
		const long double q = evecs(row, state);
		return (Bnode[k] * q * q / NormVec[state]) / (wx[k / NA] * wy[k % NA]);
	};
	const auto path = OutputDir("res/spectra");

	std::filesystem::create_directories(path);
	std::ofstream grid(path + "/grid" + OutputSuffix() + ".txt");
	grid << std::setprecision(std::numeric_limits<long double>::max_digits10);
	for (long double z : X) grid << z / deltaZ << ' ';
	grid << '\n';
	for (long double a : Y) grid << a / deltaA << ' ';
	grid << '\n';

	if (!valley.empty()) {
		std::cout << "Connected valley: " << back.size() << " active nodes\n";
		std::ofstream profile(path + "/valley.txt");
		profile << "Z Aopt Amin Amax VtableOpt psiSqOpt\n"
			<< std::setprecision(std::numeric_limits<long double>::max_digits10);
		auto nearest = [](const LDVector& axis, long double x) {
			auto it = std::lower_bound(axis.begin(), axis.end(), x);
			if (it != axis.begin() && (it == axis.end() || x - it[-1] <= *it - x)) --it;
			return static_cast<std::size_t>(it - axis.begin());
		};
		for (int i = 0; i < static_cast<int>(valley.size()); ++i) {
			const auto& row = valley[i];
			const int j = row.optimum;
			const std::size_t k = nearest(X, GridZ[i]) * NA + nearest(Y, GridA[j]);
			profile << i + 1 << ' ' << j + 1 << ' ' << row.first + 1 << ' ' << row.last + 1
				<< ' ' << V[i][j] << ' ' << density(k, id0) << '\n';
		}
	}

	std::ofstream enlist(std::filesystem::path(path) / ("E_LVLs" + OutputSuffix() + ".txt"));
	for (int i{}; i < evals.size(); i++) {
		if (density(0, i) > 0.01L) {
			enlist << std::setprecision(std::numeric_limits<long double>::max_digits10);
			enlist << evals(i) << "\n";
		}
		
	}
	enlist.close();

	std::cout << "\nVectors normalized\n";



	for (int j = 0; j < Ecount; j++) {
		if (j >= 3 && j != id0) continue;
		std::filesystem::path file_path =
			std::filesystem::path(path) /
			("psiSq" + std::to_string(j) + OutputSuffix() + ".txt");

		std::ofstream f(file_path);
		f << std::setprecision(std::numeric_limits<long double>::max_digits10);

		for (int i = 0; i < NZ; i++) {

			for (int k = 0; k < NA; k++) {

				f << density(i * NA + k, j) << ' ';
			}

			f << "\n";
		}

		f.close();

		std::cout << file_path.string() << " written\n";
	}
}

S2D::BarrierCut S2D::ExitNormal() const {
	const int nz = Ztot / 2;
	std::vector<int> opt(nz);
	int exitRow = -1;
	for (int i = 0; i < nz; ++i) {
		const auto& row = V[i];
		const auto best = std::min_element(row.begin(), row.end());
		opt[i] = static_cast<int>(best - row.begin()) + 1;
		if (i >= 10 && exitRow < 0 && *best < 0) exitRow = i;
	}
	if (exitRow < 0) throw std::runtime_error("No SF exit on the optimal path");

	// Five-point least-squares slope, transformed to asymmetry coordinates.
	const int c = std::clamp(exitRow, 2, nz - 3);
	long double slope = 0;
	for (int d = -2; d <= 2; ++d) slope += d * opt[c + d];
	const long double ratio = static_cast<long double>(Ztot) / Atot;
	return {exitRow + 0.5L, (opt[exitRow - 1] + opt[exitRow]) / 2.0L,
		slope / 10.0L * ratio * ratio};
}

long double S2D::CellProbability(const LDDVector& psiSq, int Z, int A, const BarrierCut* cut) const {
	// Every control volume belongs to a single coarse cell. For an SF
	// cut, integrate the fraction of that volume beyond the exit line.
	const auto iz0 = std::lower_bound(X.begin(), X.end(), (Z - 0.5L) * deltaZ) - X.begin();
	const auto iz1 = std::lower_bound(X.begin(), X.end(), (Z + 0.5L) * deltaZ) - X.begin();
	const auto ia0 = std::lower_bound(Y.begin(), Y.end(), (A - 0.5L) * deltaA) - Y.begin();
	const auto ia1 = std::lower_bound(Y.begin(), Y.end(), (A + 0.5L) * deltaA) - Y.begin();
	long double sum = 0.0L;
	for (auto iz = iz0; iz < iz1; ++iz) {
		for (auto ia = ia0; ia < ia1; ++ia) {
			long double fraction = 1.0L;
			if (cut) {
				const long double zl = zFaces[iz] / deltaZ, zr = zFaces[iz + 1] / deltaZ;
				const long double al = aFaces[ia] / deltaA, ar = aFaces[ia + 1] / deltaA;
				const long double z1 = zl - cut->side(zl, al);
				const long double z2 = zl - cut->side(zl, ar);
				const long double first = std::min(z1, z2), last = std::max(z1, z2);
				if (zr <= first) continue;
				if (zl < last) {
					const long double l = std::max(zl, first), r = std::min(zr, last);
					long double area = std::max(0.0L, zr - std::max(zl, last));
					if (r > l)
						area += (r - l) * ((l - first) + (r - first)) / (2 * (last - first));
					fraction = area / (zr - zl);
				}
			}
			sum += fraction * wx[iz] * wy[ia] * psiSq[iz][ia];
		}
	}
	return sum;
}

void S2D::CalculateWKB(long double halfLifeScale) {
	const auto cut = ExitNormal();
	std::vector<WKB2D::Node> grid(NZ * NA);
	for (int k : back) {
		const int i = k / NA, j = k % NA;
		const long double v = Potential(X[i], Y[j]);
		const bool exit = v <= 0 && cut.side(X[i] / deltaZ, Y[j] / deltaA) >= 0;
		grid[k] = {v, Bnode[k], AZScale * Bnode[k], true, exit};
	}
	wkb.reset();
	try {
		wkb = WKB2D::solve(grid, NZ, NA, 0, hx, hy, 0.0L, hbar, halfLifeScale, Hx, Hy);
		std::cout << "WKB action / hbar = " << wkb->action
			<< "\nP SF (2D WKB) = " << wkb->penetration
			<< "\nT1/2 SF (2D WKB): " << wkb->halfLife << " s\n";
	} catch (const std::exception& e) {
		std::cerr << "SF WKB unavailable: " << e.what() << '\n';
	}
}

void S2D::ReducedWF() {
	const auto cut = ExitNormal();

	std::ifstream f(OutputDir("res/spectra") + "/psiSq" + std::to_string(id0) + OutputSuffix() + ".txt");
	LDDVector psiSq(NZ, LDVector(NA));
	for (auto& row : psiSq)
		for (auto& value : row)
			if (!(f >> value)) throw std::runtime_error("Missing or incomplete SF wavefunction");

	const auto path = OutputDir("res/reduced");
	std::filesystem::create_directories(path);
	const std::string suffix = "_k" + std::to_string(kkk) + OutputSuffix() + ".txt";
	std::ofstream boundary(path + "/SF_boundary" + suffix);
	std::ofstream report(path + "/Ssf" + suffix);
	std::ofstream reduced(path + "/psiSq0" + OutputSuffix() + ".txt");
	if (!boundary || !report || !reduced) throw std::runtime_error("Cannot write SF output");

	const int nz = Ztot / 2, na = Atot / 2 + 20;
	LDDVector probability(nz, LDVector(na, 0.0L));
	boundary << "Z_mid A_mid slope\n" << std::setprecision(std::numeric_limits<long double>::max_digits10)
		<< cut.z << ' ' << cut.a << ' ' << cut.slope << '\n';
	S_sf = 0.0L;
	int cells = 0;
	for (int i = 0; i < nz; ++i) {
		for (int j = 0; j < na; ++j) {
			if (!(CoarsePotential(i, j) < Vmax - 1e-9L)) continue;
			if (cut.side(i + 1, j + 1) < -0.5L * (1 + std::abs(cut.slope))) continue;
			probability[i][j] = CellProbability(psiSq, i + 1, j + 1, &cut);
			S_sf += probability[i][j];
			++cells;
		}
	}
	if (!(S_sf > 0.0L)) throw std::runtime_error("Zero probability in the post-barrier region");
	const long double halfLifeScale = hBAR * pi * std::log(2.0L) / 1.5L;
	T_sf = halfLifeScale / S_sf;
	const auto precision = std::numeric_limits<long double>::max_digits10;
	report << std::setprecision(precision) << "region cells Ssf T_SF_s\n"
		<< "Ssf_normal " << cells << ' ' << S_sf << ' ' << T_sf << '\n';
	std::cout << "\nSF entry (Z,A) = (" << cut.z << ',' << cut.a << ")\n"
		<< "Ssf = " << S_sf << "\nT1/2 SF: " << T_sf << " s (integration)\n";
	//CalculateWKB(halfLifeScale);

	// Normalize the map over exactly the same cells as Ssf_normal.
	reduced << std::setprecision(precision);
	for (int i = 0; i < nz; ++i) {
		for (int j = 0; j < na; ++j)
			reduced << probability[i][j] / S_sf << ' ';
		reduced << '\n';
	}
}

long double S2D::SF_WF(int Z, int A, int id0) {
	std::ifstream f(OutputDir("res/spectra") + "/psiSq" + std::to_string(id0) + OutputSuffix() + ".txt");
	LDDVector psiSq(NZ, LDVector(NA, 0));
	for (int i = 0; i < NZ; i++) {
		for (int j{}; j < NA; j++) {
			f >> psiSq[i][j];
		}
	}
	f.close();
	const long double track_sum = CellProbability(psiSq, Z, A);

	S_a = track_sum;
	DFM pot(Z, A, Ztot - Z, Atot - A);
	long double Pl = pot.BarrierPenetration();
	std::cout << "Pl : " << Pl<<"\n";
	T_a = hBAR * pi * std::log(2.0L) / 1.5 / track_sum / Pl;
	std::cout << "\nSa = " << S_a <<"\nT 1 / 2 : " <<T_a<< "\n";

	return track_sum;

}

void S2D::Print_SF_MAP(){

	std::ifstream f(OutputDir("res/spectra") + "/psiSq" + std::to_string(id0) + OutputSuffix() + ".txt");
	LDDVector psiSq(NZ, LDVector(NA, 0));
	for (int i = 0; i < NZ; i++) {
		for (int j{}; j < NA; j++) {
			f >> psiSq[i][j];
		}
	}
	f.close();

	
	const auto path = OutputDir("res/reduced");

	std::filesystem::create_directories(path);
	std::filesystem::path file_path =
		std::filesystem::path(path) /
		("SF_MAP_0" + OutputSuffix() + ".txt");
	std::ofstream ff(file_path);
	ff << std::setprecision(std::numeric_limits<long double>::max_digits10);



	for (int zi = 2; zi <= Ztot / 2; ++zi) {
		for (int aj = 3; aj <= Atot / 2 + 20; ++aj)
			ff << CellProbability(psiSq, zi, aj) << " ";
		ff << "\n";
	}
	ff.close();
}

void S2D::Half_life_MAP() {
	const auto cut = ExitNormal();


	
	const auto path = OutputDir("res/reduced");
	std::filesystem::path file_path =
		std::filesystem::path(path) /
		("SF_MAP_0" + OutputSuffix() + ".txt");
	std::ifstream ff(file_path);
	if (!ff) { std::cerr << "no SF_MAP_0.txt\n"; return; }
	
	LDDVector SFMAP(Ztot / 2 - 1, LDVector(Atot / 2 + 20 - 2, 0.0));
	LDDVector THLMAP(Ztot / 2 - 1, LDVector(Atot / 2 + 20 - 2, 0.0));
	for (int i{}; i < SFMAP.size(); i++) {
		for (int j{}; j < SFMAP[0].size(); j++) {
			ff >> SFMAP[i][j];
		}
	}

	ff.close();


	std::vector<int> mass = {
	2, 4, 7, 10, 13, 14, 15, 22, 23, 23,
	23, 30, 31, 36, 41, 42, 45, 46, 47, 48,
	51, 54, 57, 68, 65, 66, 69, 67, 77, 80,
	81, 82, 83, 84, 95, 90, 91, 94, 103, 104,
	109, 106, 115, 116, 117, 118, 121, 124, 125, 128,
	130, 132, 135, 137, 139, 143, 145, 147, 150, 163,
	164, 165, 168, 170, 171, 173, 174, 175, 177
	};


	std::ofstream fout(std::filesystem::path(path) / ("THL_MAP_0" + OutputSuffix() + ".txt"));
	fout << std::setprecision(std::numeric_limits<long double>::max_digits10);
	
	#pragma omp parallel for schedule(static)
	for (int i = 2; i <=Ztot/2; i++) {

		int m;
		if (i < 4) {
			m = 1;
		}
		else if (i >= 4 && i < 20) {
			m = 5;
		}
		else {
			m = 7;
		}

		int lower_bound = std::max(3, mass[i - 1] - m);
		int upper_bound = std::min(Atot / 2 + 20, mass[i - 1] + m);



		for (int ia = lower_bound; ia <= upper_bound; ia++) {
			long double sf = SFMAP[i - 2][ia - 3];
			long double Thl = 0;
			long double Pl = 0;
			if (sf != 0 && ia > i) {
				Thl = hBAR * pi * std::log(2.0L) / sf;
				if (cut.side(i, ia) < 0) {
					DFM pot(i, ia, Ztot - i, Atot - ia);
					Pl = pot.BarrierPenetration();
					Thl = (Pl > 0) ? Thl / Pl : 0;
				}
			}
			THLMAP[i - 2][ia - 3] = Thl;
			//std::cout << "Thl: " << Thl << "\n";
			//std::cout << "SF: " << sf << "\n";
			//std::cout << "Pl: " << Pl << "\n";
		}
	}

	for (int i{}; i < THLMAP.size(); i++) {
		for (int j{}; j < THLMAP[0].size(); j++) {
			fout << THLMAP[i][j] << " ";
		}
		fout << "\n";
	}
	fout.close();
}


void S2D::logger() {
	const auto path = OutputDir("logs");

	std::filesystem::create_directories(path);
	std::filesystem::path file_path =
		std::filesystem::path(path) /
		("log_k"+std::to_string(kkk) + OutputSuffix() + ".txt");
	std::ofstream ff(file_path);
	ff << std::setprecision(std::numeric_limits<long double>::max_digits10);
	ff << "Vmin: " << Vmin << "\n";
	ff << "Vmax: " << Vmax << "\n";
	ff <<"NZ: " << NZ << "\nNa: " << NA << "\nN: " << N << "\nEcount : " << Ecount << "\n";
	ff << "id0: " << id0 << "\n";
	ff << "Elist:\n";
	for (int i{}; i < Eigenvals.size(); i++) {
		ff << Eigenvals[i] << "\n";
	}
	if (!valley.empty()) ff << "Valley_boundary: Neumann\n";
	ff << "S_SF_region: normal\n";
	ff << "T1/2_SF: " << T_sf << "\n";
	if (wkb) {
		ff << "WKB_action_over_hbar: " << wkb->action << "\n"
			<< "P_SF_WKB: " << wkb->penetration << "\n"
			<< "T1/2_SF_WKB: " << wkb->halfLife << "\n";
	}
	ff << "T1/2_a: " << T_a << "\n";
	ff << "S_SF: " << S_sf << "\n";
	ff << "S_a: " << S_a << "\n";

	
	ff.close();
}
