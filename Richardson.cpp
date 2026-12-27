#include "Richardson.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Real = long double;
using namespace std;

struct Run {
    int k;
    Real sa, ssf, ta, tsf;
};

Run readLog(const fs::path& dir, int k, const string& suffix) {
    auto path = dir / ("log_k" + to_string(k) + suffix + ".txt");
    ifstream in(path);
    if (!in) throw runtime_error("Cannot open " + path.string());
    map<string, Real> values;
    for (string line; getline(in, line); ) {
        istringstream row(line);
        string key;
        Real value;
        if (row >> key >> value) values[key] = value;
    }
    return {k, values["S_a:"], values["S_SF:"], values["T1/2_a:"], values["T1/2_SF:"]};
}

vector<Run> readRuns(const fs::path& source, const vector<int>& grids, const string& suffix) {
    vector<Run> runs;
    if (fs::is_directory(source)) {
        for (int k : grids) runs.push_back(readLog(source, k, suffix));
    } else {
        if (!grids.empty()) throw runtime_error("Missing log directory " + source.string());
        ifstream in(source);
        string line;
        if (!getline(in, line)) throw runtime_error("Cannot read " + source.string());
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const string header = "kkk,T_alpha_s,T_SF_s,Ssf,Sa";
        if (line != header && line.find(header + ",") != 0)
            throw runtime_error("Expected CSV starting with " + header);
        while (getline(in, line)) {
            if (line.find_first_not_of(" \t\r") == string::npos) continue;
            istringstream row(line);
            Run r{};
            char a,b,c,d;
            if (!(row >> r.k >> a >> r.ta >> b >> r.tsf >> c >> r.ssf >> d >> r.sa)
                || a != ',' || b != ',' || c != ',' || d != ','
                || (row >> ws && row.peek() != ',' && !row.eof()))
                throw runtime_error("Invalid CSV row " + line);
            runs.push_back(r);
        }
    }
    if (runs.size() < 2) throw runtime_error("Need at least two grids.");
    sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.k < b.k; });
    int previous = 0;
    for (auto r : runs) {
        if (r.k <= previous) throw runtime_error("Duplicate or invalid kkk " + to_string(r.k));
        previous = r.k;
        for (Real x : {r.sa, r.ssf, r.ta, r.tsf})
            if (!(x > 0 && isfinite(x))) throw runtime_error("Missing or invalid data at kkk " + to_string(r.k));
        // With the same penetration factor and constants, T * S is grid independent.
        for (Real ratio : {r.sa * r.ta / (runs.front().sa * runs.front().ta),
                           r.ssf * r.tsf / (runs.front().ssf * runs.front().tsf)})
            if (!isfinite(ratio) || abs(ratio - 1) > 1e-5L)
                throw runtime_error("Inconsistent T*S at kkk " + to_string(r.k) + ". Check model inputs.");
    }
    return runs;
}

struct Fit {
    Real p, limit, error;
};

// For a given order, regress ln(S/S_finest) against (k_min/k)^p.
// Centering and scaling avoid subtracting nearly equal large logarithms.
Fit regress(const vector<Run>& runs, int begin, int end, Real Run::*s, Real p) {
    Real x[7], y[7], mx = 0, my = 0;
    const int n = end - begin;
    const Real ref = runs[end-1].*s;
    for (int i = 0; i < n; ++i) {
        x[i] = pow(Real(runs[begin].k) / runs[begin+i].k, p);
        y[i] = log((runs[begin+i].*s) / ref);
        mx += x[i] / n;
        my += y[i] / n;
    }
    Real xx = 0, xy = 0;
    for (int i = 0; i < n; ++i) {
        xx += (x[i]-mx) * (x[i]-mx);
        xy += (x[i]-mx) * (y[i]-my);
    }
    const Real slope = xy / xx;
    const Real intercept = my - slope * mx;
    Real error = 0;
    for (int i = 0; i < n; ++i) {
        const Real residual = y[i] - intercept - slope * x[i];
        error += residual * residual;
    }
    return {p, ref * exp(intercept), error};
}

// Minimize the remaining one-dimensional least-squares objective.
Fit observed(const vector<Run>& runs, int begin, int end, Real Run::*s) {
    Real lo = 0.05L, hi = 8;
    for (int i = 0; i < 100; ++i) {
        Real a = lo + (hi-lo)/3, b = hi - (hi-lo)/3;
        if (regress(runs, begin, end, s, a).error < regress(runs, begin, end, s, b).error)
            hi = b;
        else lo = a;
    }
    return regress(runs, begin, end, s, (lo+hi)/2);
}

void report(ostream& out, const vector<Run>& runs, const string& channel, Real Run::*s, Real Run::*t) {
    out << channel << "\nk_first k_last n p S_inf T_inf_s\n";
    for (int n : {2,3,4,5,6,7}) {
        for (int end = n; end <= int(runs.size()); ++end) {
            int begin = end - n;
            const auto& last = runs[end-1];
            out << runs[begin].k << ' ' << last.k << ' ' << n << ' ';
            const bool increasing = last.*s > runs[begin].*s;
            bool monotone = true;
            for (int j = begin+1; j < end; ++j) {
                Real diff = runs[j].*s - runs[j-1].*s;
                if (increasing ? diff <= 0 : diff >= 0) monotone = false;
            }
            Fit f = n == 2 ? regress(runs, begin, end, s, 2) : observed(runs, begin, end, s);
            if (!monotone || f.p < 0.050001L || f.p > 7.999999L || !(f.limit > 0 && isfinite(f.limit))) {
                out << "NA NA NA\n";
                continue;
            }
            out << f.p << ' ' << f.limit << ' ' << (last.*t) * (last.*s / f.limit) << '\n';
        }
    }
}

} // namespace

std::string Richardson(const std::filesystem::path& source, const std::vector<int>& grids,
                       const std::string& suffix) {
    const auto runs = readRuns(source, grids, suffix);
    std::ostringstream out;
    out << std::scientific << std::setprecision(12);
    report(out, runs, "SF", &Run::ssf, &Run::tsf);
    out << '\n';
    report(out, runs, "alpha", &Run::sa, &Run::ta);
    return out.str();
}
