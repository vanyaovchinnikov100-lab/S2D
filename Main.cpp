#include <iostream>
#include <chrono>
#include "S2D.h"
#include "Richardson.h"

int main() try {
	Load_BE();
	Load_beta();
	using namespace std::chrono;
	time_point<steady_clock> start = steady_clock::now();
	const bool richardsonOnly = false;
	const bool narrowValley = 0; // false keeps the full (Z,A) domain
	S2D s(100, 250);
	if (narrowValley) s.UseConnectedValley();
	
	//s.Print_Potential();
	//s.Print_InvMassZ();
	//s.Print_InvMassA();
	
	if (!richardsonOnly) {
		s.Spectra_Eig();
		s.ReducedWF();
		s.SF_WF(2,4,s.id0);
		s.Print_SF_MAP();
		//s.Half_life_MAP();
		s.logger();
	}


	if (richardsonOnly) {
		const auto logs = s.OutputDir("logs");
		const auto report = Richardson(logs, { 11, 15, 21 }, s.OutputSuffix());
		std::cout << "\nRichardson extrapolation\n" << report;
		std::ofstream output(logs + "/Richardson" + s.OutputSuffix() + ".txt");
		output << report;
		output.close();
	}



	//int ztot = 98, atot = 252;
	//int z = 10, a = 24;
	//DFM pot(z, a, ztot - z, atot - a);
	//std::cout << pot.BarrierPenetration();

	time_point<steady_clock> end = steady_clock::now();
	auto elapsed = duration_cast<milliseconds>(end - start);
	std::cout << "\nElapsed Time: "<< elapsed.count() << " ms\n";
	return 0;
} catch (const std::exception& e) {
	std::cerr << "S2D: " << e.what() << "\n";
	return 1;
}
