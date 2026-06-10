#ifndef Laser_Atom_Constants_H_
#define Laser_Atom_Constants_H_
#include <cmath>
#include <complex>

using array = std::vector<double>;
using cmplx = std::complex<double>;
using cmplx_array = std::vector<std::complex<double>>;

namespace laserAtomConsts {
	constexpr double pi = 3.141592653589793238463;

	const double amt = 0.169 * sqrt(0.4);
	constexpr double omega = 0.05695;
	constexpr double c = 137.0;
	constexpr double ip = 0.9;

	const double up = pow(amt, 2) / 4 / pow(omega, 2);
	const double gamma = sqrt(ip / (2 * up));

	constexpr int n = 2;
	constexpr int ZZZ = 1;
	constexpr double T = 2 * pi / omega;
	constexpr double Tf = n * T / 2.0;
	constexpr double Tb = -Tf;

	constexpr cmplx jj(0.0, 1.0);


	array efield(const double t) {
		if (t < Tb) { return array{ 0.0, 0.0 }; }
		else if (t < Tf) {
			auto ex = amt * cos(omega * t) * pow(cos(omega * t / 2.0 / static_cast<double>(n)), 2)
				- amt * sin(omega * t) * sin(omega * t / static_cast<double>(n)) / 2.0 / static_cast<double>(n);
			return array{ ex, 0.0 };
		}
		else { return array{ 0.0, 0.0 }; }
	}

	array afield(const double t) {
		if (t < Tb) { return array{ 0.0, 0.0 }; }
		else if (t < Tf) {
			auto ax = -amt / omega * pow(cos(omega * t / 2.0 / static_cast<double>(n)), 2) * sin(omega * t);
			return array{ ax, 0.0 };
		}
		else { return array{ 0.0, 0.0 }; }

	}

	cmplx_array afield(const cmplx t) {
		if (t.real() < Tb) {
			return cmplx_array{ cmplx(0.0, 0.0), cmplx(0.0, 0.0) };
		}
		else if (t.real() < Tf) {
			auto ax = -amt / omega * pow(cos(omega * t / 2.0 / static_cast<double>(n)), 2) * sin(omega * t);
			return cmplx_array{ ax, cmplx(0.0, 0.0) };
		}
		else {
			return cmplx_array{ cmplx(0.0, 0.0), cmplx(0.0, 0.0) };
		}
	}


}


#endif