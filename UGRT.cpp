#define _CRT_SECURE_NO_WARNINGS
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <limits>
#include <thread>
#include <xtensor/xarray.hpp>
#include <xtensor/xview.hpp>
#include <xtensor/xnpy.hpp>
#include <xtensor/xcsv.hpp>
#include <xtensor/xio.hpp>
#include "Root.h"
#include "UGRT.h"

using array = std::vector<double>;
using arrays = std::vector<array>;
constexpr auto _nan = std::numeric_limits<double>::quiet_NaN();
void frwdProp(const std::string, const int);
void backPropagation(const xt::xarray<double>&, const xt::xarray<double>&, const std::string, array, const int = 0);
void online(const xt::xarray<double>&, const xt::xarray<double>&, const std::string, array);
void online2(const xt::xarray<double>&, const xt::xarray<double>&, const std::string, array);
//array efield(const double);
void trajectory(const array&, array&, const double);
array pdiff(const array&, const array&, const int = 0);

int main() {
	auto start = std::chrono::system_clock::now();
	time_t start_time = std::chrono::system_clock::to_time_t(start);
	std::cout << "started computation at " << ctime(&start_time);

	/*array p0{0.8, 0.5};
	SaddlePoints sdlp(p0);
	auto ts = sdlp();

	std::cout << ts[0] << ' ' << ts[1] << std::endl;

	auto pfC = asymp(timeEvolv(p0));
	std::cout << pfC[0] << ' ' << pfC[1] << std::endl;
	std::cout << jac(p0) << std::endl;*/

	constexpr int nth = 1024;
	constexpr int np = 256;
	constexpr int nleft = 1;
	constexpr double thmax = xt::numeric_constants<double>::PI;
	constexpr double thmin = 0.0;
	constexpr double pmax = 2.0;
	constexpr double pmin = 0.0;

	const xt::xarray<double> ppss = xt::linspace<double>(pmin, pmax, np);
	const xt::xarray<double> ths = xt::linspace<double>(thmin, thmax, nth);
	const xt::xarray<double> ps = xt::view(ppss, xt::range(nleft, xt::placeholders::_));

	array trial_Up0{ -0.151957,  0.212829 };
	array trial_Lp0{ -0.151957,  -0.212829 };
	array trial_Up1{ 0.118429,  0.349489 };
	array trial_Lp1{ 0.118429,  -0.349489 };
	array trial_Un1{ -0.0884121,  0.25994 };
	array trial_Ln1{ -0.0884121,  -0.25994 };

	/*const arrays trialsU = {{0.0592295, 0.265062},
					         { -0.127773, 0.240021 },
					         { 0.113743, 0.249145 } };
	const arrays trialsL = { { 0.0592295, -0.265062 },
					         { -0.127773, -0.240021 },
					         { 0.113743, -0.249145 } };*/  // 4 cycles
	const arrays trialsU = { { -0.0884121,  0.25994 },
							 { -0.151957,  0.212829 },
							 { 0.118429,  0.349489 } };
	const arrays trialsL = { { -0.0884121,  -0.25994 },
							 { -0.151957,  -0.212829 },
							 { 0.118429,  -0.349489 } };
	const std::vector<int> branches = { -1, 0, 1 };
	const std::vector<std::string> flgs = {"n1", "p0", "p1"};
	const std::vector<int> indices = { 0, 1, 2 };
	
	array trial{ -0.981041, 0.402688 };
	Root root(1e-15, 1e-10, 100 * (2 + 1)); // root(abserr, relerr, maxiter)
	std::string evalResult;
	auto pf = array{ -1.2, 0.0};
	auto toZero = [&pf](const array& p0) {return pdiff(p0, pf, 1); };
	auto result = root(toZero, trial, evalResult);
	std::cout << result[0] << '\n' << result[1] << std::endl;

	auto p0 = array{ -0.979435, 0.402743 };
	auto orbit = Orbit(trajectory, p0, 1);
	auto t = orbit.initialTime();
	std::cout << t[0] << '\n' << t[1] << std::endl;
	auto statef = orbit.asymp();
	std::cout << statef[0] << '\n' << statef[1] << std::endl;
	

	online(ths, ps, "./xxx", array{ 0.118429,  0.349489 });
	/*std::vector<std::thread> thrdsU;
	std::vector<std::thread> thrdsL;

	for (auto idx : indices) {
		thrdsU.push_back(std::thread(backPropagation, std::ref(ths), std::ref(ps), "./data_upper" + flgs[idx], trialsU[idx], branches[idx]));
		thrdsL.push_back(std::thread(backPropagation, std::ref(ths), std::ref(ps), "./data_lower" + flgs[idx], trialsL[idx], branches[idx]));
	}

	for (auto idx : indices) {
		thrdsU[idx].join();
		thrdsL[idx].join();
	}*/
	//std::thread thdUn1(backPropagation, std::ref(ths), std::ref(ps), "./data_upper", trial_Un1, -1);
	//std::thread thdLn1(backPropagation, std::ref(ths), std::ref(ps), "./data_lower", trial_Ln1, -1);

	//thdUn1.join();
	//thdLn1.join();
	//std::thread thrdn1(frwdProp, "./n1branch", -1);
	//std::thread thrd0(frwdProp, "./n0branch", 0);
	//std::thread thrdp1(frwdProp, "./p1branch", 1);

	//thrdn1.join();
	//thrd0.join();
	//thrdp1.join();

	auto end = std::chrono::system_clock::now();
	std::chrono::duration<double> elapsed_seconds = end - start;
	time_t end_time = std::chrono::system_clock::to_time_t(end);
	std::cout << "finished computation at " << ctime(&end_time)
		<< "elapsed time: " << elapsed_seconds.count() << "s"
		<< std::endl;
}


void backPropagation(const xt::xarray<double>& ths, const xt::xarray<double>& ps, const std::string filename, array trial, const int nbranch) {

	auto new_ths = (nbranch % 2 == 0 ? ths : xt::flip(ths, 0));
	auto np = ps.shape(0);
	auto nth = new_ths.shape(0);
	std::vector<decltype(nth)> shape = { np * nth, 16 };
	xt::xarray<double> data = xt::zeros<double>(shape);
	std::vector<array> trial_all;
	Root root(1e-15, 1e-10, 100 * (2 + 1)); // root(abserr, relerr, maxiter) 0.0, 1e-8
	std::string evalResult;

	for (auto p : ps) {
		try {
			auto pf = array{ p * cos(new_ths[0]), p * sin(new_ths[0]) };
			auto toZero = [&pf, &nbranch](const array& p0) {return pdiff(p0, pf, nbranch); };
			auto result = root(toZero, trial, evalResult);
			trial = result;
			trial_all.push_back(trial);
		}
		catch (...) {
			trial_all.push_back(trial);
		}
		
	}

	for (decltype(nth) i = 0; i != nth; ++i) {
		auto th = new_ths[i];
		for (decltype(np) j = 0; j != np; ++j) {
			auto nrow = j + i * np;
			auto p = ps(j);
			auto pf = array{ p * cos(th), p * sin(th) };
			//std::cout << nrow << std::endl;
			try {

				if (i >= nth - 1) throw "pi angle backscattering"; // program may stuck due to this reason.

				auto toZero = [&pf, &nbranch](const array& p0) {return pdiff(p0, pf, nbranch); };
				auto result = root(toZero, trial_all[j], evalResult);
				//auto flag = 1.0;
				if (evalResult != "success") throw "root finding not converged";
				//std::cout << evalResult << std::endl;
				trial_all[j] = result;
				auto orbit = Orbit(trajectory, result, nbranch);
				auto jacobian = orbit.jac();
				auto sdown = orbit.phaseUnderBarrier();
				auto statef = orbit.asymp();
				auto t = orbit.initialTime();
				auto r0 = orbit.initialPosition();
				auto v0 = orbit.initialVelocity();

				xt::row(data, nrow) = xt::xarray<double>({ result[0], result[1], pf[0], pf[1], r0[0], r0[1], v0[0], v0[1], t[0], t[1],
										sdown.real(), sdown.imag(), statef[2], statef[3], jacobian, 1.0 });// if flag < 0, then this row is corrupted
			}
			/*catch (...) {
				continue;
			}*/
			catch (...) {
				//trial_all[j] = array{ _nan, _nan };
				xt::row(data, nrow) = xt::xarray<double>({ _nan, _nan, pf[0], pf[1], _nan, _nan, _nan, _nan, _nan, _nan,
										_nan, _nan, _nan, _nan, _nan, -1.0 });
				//std::cerr << msg << std::endl;
				//std::cerr << "wow" << std::endl;
			}
		}
	}

	xt::dump_npy(filename + ".npy", data);

	//std::ofstream out(filename + ".txt");
	//out << std::setprecision(10);
	//xt::dump_csv(out, data);
	//out.close();
}

void trajectory(const array& y, array& yp, const double t) {
	auto a_2 = 1e-10;
	auto r = sqrt(pow(y[0], 2) + pow(y[1], 2));
	auto ef = laserAtomConsts::efield(t);

	yp[0] = y[2];
	yp[1] = y[3];
	yp[2] = -laserAtomConsts::ZZZ * y[0] / pow(r + a_2, 3) - ef[0];
	yp[3] = -laserAtomConsts::ZZZ * y[1] / pow(r + a_2, 3) - ef[1];
	yp[4] = -((pow(y[2], 2) + pow(y[3], 2)) / 2.0 - 2.0 * laserAtomConsts::ZZZ / (r + a_2));
}

array pdiff(const array& p0, const array& pf, const int nhc) {
	auto orbit = Orbit(trajectory, p0, nhc);
	auto pfC = orbit.asymp();
	return array{ pfC[0] - pf[0], pfC[1] - pf[1] };
}



void frwdProp(const std::string filename, const int flg) {
	const xt::xarray<double> px0s = xt::linspace<double>(-1.8, 1.8, 2000);
	const xt::xarray<double> py0s = xt::linspace<double>(-0.6, 0.6, 2000);
	auto npx0 = px0s.shape(0);
	auto npy0 = py0s.shape(0);
	std::vector<decltype(npx0)> shape = { npx0 * npy0, 16 };
	xt::xarray<double> data = xt::zeros<double>(shape);

	for (decltype(npx0) i = 0; i != npx0; ++i) {
		auto px0 = px0s(i);
		for (decltype(npy0) j = 0; j != npy0; ++j) {
			auto py0 = py0s(j);
			auto nrow = j + i * npy0;
			auto p0 = array{ px0, py0 };
			//std::cout << i << "  " << j << std::endl;
			auto orbit = Orbit(trajectory, p0, flg);
			//std::cout << px0 << "  " << py0 << std::endl;
			try {
				//std::cout << "wow3" << std::endl;
				auto jacobian = 0.0; //orbit.jac();
				//std::cout << "wow4" << std::endl;
				auto sdown = orbit.phaseUnderBarrier();

				auto t = orbit.initialTime();
				auto r0 = orbit.initialPosition();
				auto v0 = orbit.initialVelocity();
				//std::cout << "wow" << std::endl;
				auto statef = orbit.asymp();
				//std::cout << "wow2" << std::endl;
				xt::row(data, nrow) = xt::xarray<double>({ px0, py0, statef[0], statef[1], r0[0], r0[1], v0[0], v0[1], t[0], t[1],
										sdown.real(), sdown.imag(), statef[2], statef[3], jacobian, 1.0 });
			}
			catch (...) {
				xt::row(data, nrow) = xt::xarray<double>({ _nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan, _nan,
										_nan, _nan, _nan, _nan, _nan, -1.0 });
			}
		}
	}

	xt::dump_npy(filename + ".npy", data);

}

void online(const xt::xarray<double>& ths, const xt::xarray<double>& ps, const std::string filename, array trial) {
	auto np = ps.shape(0);
	auto nth = ths.shape(0);
	std::vector<array> trial_all;

	Root root(1e-15, 1e-10, 100 * (2 + 1)); // root(abserr, relerr, maxiter)
	std::string evalResult;

	auto theta = ths(nth - 1);

	std::cout << theta << std::endl;
	for (auto p : ps) {
		try {
			auto pf = array{ p * cos(theta), p * sin(theta) };
			auto toZero = [&pf](const array& p0) {return pdiff(p0, pf, 1); };
			auto result = root(toZero, trial, evalResult);
			trial = result;
			//std::cout << pf[0] << "  " << pf[1] << std::endl;
			std::cout << result[0] << "  " << result[1] << std::endl;
			trial_all.push_back(trial);
		}
		catch (...) {
			//std::cout << p << std::endl;
			trial_all.push_back(array{ _nan, _nan });
		}
	}


}

void online2(const xt::xarray<double>& ths, const xt::xarray<double>& ps, const std::string filename, array trial) {
	auto np = ps.shape(0);
	auto nth = ths.shape(0);
	std::vector<array> trial_all;

	Root root(1e-15, 1e-10, 100 * (2 + 1)); // root(abserr, relerr, maxiter)
	std::string evalResult;

	auto theta = ths(nth - 1);
	//auto theta = ths(0);

	std::cout << theta << std::endl;
	for (auto p : ps) {
		
			auto pf = array{ p * cos(theta), p * sin(theta) };
			std::cout << pf[0] << "  " << pf[1] << std::endl;
			auto toZero = [&pf](const array& p0) {return pdiff(p0, pf, 1); };
			auto result = root(toZero, trial, evalResult);
			trial = result;
			
			std::cout << result[0] << "  " << result[1] << std::endl;
			trial_all.push_back(trial);
	}
}