#ifndef UGRT_H_
#define UGRT_H_
#include <functional>
#include <vector>
#include <complex>
#include <cmath>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/numeric/odeint.hpp>
#include "Constants.h"
#include "Root.h"

using namespace boost::math::quadrature;
using namespace boost::numeric::odeint;
using array = std::vector<double>;
using cmplx = std::complex<double>;
using cmplx_array = std::vector<std::complex<double>>;

class SaddlePoints {
	friend class Orbit;
public:
	SaddlePoints() = default;
	SaddlePoints(const array& p0, const int nhc = 0) : ini_p(p0), n_half_cycle(nhc) {}

	array operator()() { return sdlPnts(); }

private:
	/*cmplx prfl(const array& t) {
		cmplx ts(t[0], t[1]);
		//return pow(cos(laserAtomConsts::omega * ts / 2.0 / static_cast<double>(laserAtomConsts::n)), 2);
		return laserAtomConsts::afield(ts)[0];
	}*/
	cmplx_array vecA(const array& t) {
		cmplx ts(t[0], t[1]);
		//cmplx ax{ -laserAtomConsts::amt / laserAtomConsts::omega * prfl(t) * sin(laserAtomConsts::omega * ts) };
		//cmplx az(0, 0);
		//return cmplx_array{ ax, az };
		return laserAtomConsts::afield(ts);
	}
	cmplx_array vlcty(const array& p0, const array& t) {
		//return vecA(t) + p0;
		return cmplx_array{ vecA(t)[0] + p0[0], vecA(t)[1] + p0[1] };
	}

	cmplx sdlEqs(const array& t) {
		auto v0 = vlcty(ini_p, t);
		//return (v0 * v0).sum() / 2.0 + ip;
		return (pow(v0[0], 2) + pow(v0[1], 2)) / 2.0 + laserAtomConsts::ip;
	}

	array fun(const array& t) {
		auto tmp = sdlEqs(t);
		return array{ tmp.real(), tmp.imag() };
	}

	array sdlPnts() {
		double ipeff = 1.0 / 2.0 * pow(ini_p[1], 2) + laserAtomConsts::ip;
		double keldysh = sqrt(ipeff / 2.0 / laserAtomConsts::up);
		double s = abs(ini_p[0]) / (laserAtomConsts::amt / laserAtomConsts::omega);
		double d = pow(1 + pow(keldysh, 2), 2) + pow(s, 4) + 2 * pow(s, 2) * (pow(keldysh, 2) - 1);
		double p = 1.0 / 2.0 * (1.0 + pow(keldysh, 2) + pow(s, 2) - sqrt(d));

		double t0 = 1.0 / laserAtomConsts::omega * asin(sqrt(p));
		if (ini_p[0] < 0.0) { t0 = -t0; }
		double ti = 1.0 / laserAtomConsts::omega * acosh(s / sqrt(p));
		auto tt0 = array{ (n_half_cycle) * laserAtomConsts::pi / laserAtomConsts::omega + pow(-1, n_half_cycle) * t0, ti };
		auto toBeZeroed = [this](const array& t) {
			//auto t_ = array(t[0], t[1]);
			//auto toZero = fun(t_);
			//return std::vector<double>{toZero[0], toZero[1]};
			return fun(t);
		};
		Root root;
		std::string evalResult;
		auto sdl = root(toBeZeroed, tt0, evalResult);
		return sdl;
	}

private:
	array ini_p;
	int n_half_cycle;
};

class Orbit {
public:
	typedef void function_type(const array&, array&, const double);
	// previous: epsabs = 1e-15, epsrel = 1e-8
	Orbit(const std::function<function_type>& func, const array& pp0 = array{ 0.0, 0.0 }, const int nhc = 0, const double epsabs = 1e-15,
		const double epsrel = 1e-10) : newtonEqs(func), p0(pp0), n_half_cycle(nhc), abserr(epsabs), relerr(epsrel),
		sdlp(SaddlePoints(pp0, nhc)), ts(sdlp()), controlled_stepper(make_controlled< runge_kutta_dopri5<array> >(epsabs, epsrel)) {};

	array asymp() {
		timeEvolv();

		double xf, yf, zf, pxf, pyf, pzf, phase;
		xf = state[0];
		yf = state[1];
		zf = 0.0;
		pxf = state[2];
		pyf = state[3];
		pzf = 0.0;
		phase = state[4];

		auto p = sqrt(pxf * pxf + pyf * pyf + pzf * pzf);
		auto r = sqrt(xf * xf + yf * yf + zf * zf);
		auto Ek = p * p / 2.0 - 1.0 / r;
		if (Ek < 0.0) throw "energy below zero";

		auto lx = yf * pzf - zf * pyf;
		auto ly = zf * pxf - xf * pzf;
		auto lz = xf * pyf - yf * pxf;
		auto ax = pyf * lz - pzf * ly - xf / r;
		auto ay = pzf * lx - pxf * lz - yf / r;
		auto az = pxf * ly - pyf * lx - zf / r;

		auto l = sqrt(lx * lx + ly * ly + lz * lz);

		auto b = 1.0 / 2.0 / Ek;
		auto g = sqrt(1.0 + 2.0 * Ek * l * l);
		auto tmp = (xf * pxf + yf * pyf + zf * pzf) / g / sqrt(b);
		auto sc = -sqrt(b) * (log(g) + log(tmp + sqrt(tmp * tmp + 1)));

		pxf = -(2 * Ek * (ay * lz - az * ly) + sqrt(2 * Ek) * ax) / (2 * Ek * l * l + 1);
		pyf = -(2 * Ek * (az * lx - ax * lz) + sqrt(2 * Ek) * ay) / (2 * Ek * l * l + 1);
		pzf = -(2 * Ek * (ax * ly - ay * lx) + sqrt(2 * Ek) * az) / (2 * Ek * l * l + 1);

		return array{ pxf, pyf, phase, sc };
	}

	double jac() {
		auto dp = 1e-10;

		auto p0forwd = array{ p0[0] + dp, p0[1] };
		auto orbit = Orbit(newtonEqs, p0forwd, n_half_cycle, abserr, relerr);
		auto pfforwd = orbit.asymp();

		auto p0bkwd = array{ p0[0] - dp, p0[1] };
		orbit = Orbit(newtonEqs, p0bkwd, n_half_cycle, abserr, relerr);
		auto pfbkwd = orbit.asymp();

		auto dpxfdpx0 = (pfforwd[0] - pfbkwd[0]) / 2.0 / dp;
		auto dpyfdpx0 = (pfforwd[1] - pfbkwd[1]) / 2.0 / dp;

		p0forwd = array{ p0[0], p0[1] + dp };
		orbit = Orbit(newtonEqs, p0forwd, n_half_cycle, abserr, relerr);
		pfforwd = orbit.asymp();

		p0bkwd = array{ p0[0], p0[1] - dp };
		orbit = Orbit(newtonEqs, p0bkwd, n_half_cycle, abserr, relerr);
		pfbkwd = orbit.asymp();

		auto dpxfdpy0 = (pfforwd[0] - pfbkwd[0]) / 2.0 / dp;
		auto dpyfdpy0 = (pfforwd[1] - pfbkwd[1]) / 2.0 / dp;

		return abs(dpxfdpx0 * dpyfdpy0 - dpxfdpy0 * dpyfdpx0);
	}

public:
	array initialTime() { return ts; }
	cmplx phaseUnderBarrier() {
		auto Ek0 = [&](const double x) {
			auto v0 = sdlp.vlcty(p0, array{ ts[0], x });
			return (pow(v0[0], 2) + pow(v0[1], 2)) / 2.0; };
		auto realPart = [&Ek0](const double x) {return Ek0(x).real(); };
		auto imagPart = [&Ek0](const double x) {return Ek0(x).imag(); };

		double error;
		auto re = gauss_kronrod<double, 15>::integrate(realPart, 0, ts[1], 5, 1e-10, &error);
		auto im = gauss_kronrod<double, 15>::integrate(imagPart, 0, ts[1], 5, 1e-10, &error);

		return laserAtomConsts::ip * cmplx(ts[0], ts[1]) + laserAtomConsts::jj * cmplx(re, im);
	}

	array initialVelocity() {
		auto velocity = [&](const double x) {return sdlp.vlcty(p0, array{ ts[0], x }); };
		auto v0 = velocity(0);
		return array{ v0[0].real(), v0[1].real() };
	}

	array initialPosition() {
		auto veca = [&](const double x) {return sdlp.vecA(array{ ts[0], x }); };

		auto realPartx = [&veca](const double x) {return (-laserAtomConsts::jj * veca(x)[0]).real(); };
		auto imagPartx = [&veca](const double x) {return (-laserAtomConsts::jj * veca(x)[0]).imag(); };
		double error;
		auto re = gauss_kronrod<double, 15>::integrate(realPartx, 0, ts[1], 5, 1e-10, &error);
		auto im = gauss_kronrod<double, 15>::integrate(imagPartx, 0, ts[1], 5, 1e-10, &error);
		auto alphax = cmplx(re, im);

		auto realParty = [&veca](const double x) {return (-laserAtomConsts::jj * veca(x)[1]).real(); };
		auto imagParty = [&veca](const double x) {return (-laserAtomConsts::jj * veca(x)[1]).imag(); };

		re = gauss_kronrod<double, 15>::integrate(realParty, 0, ts[1], 5, 1e-10, &error);
		im = gauss_kronrod<double, 15>::integrate(imagParty, 0, ts[1], 5, 1e-10, &error);
		auto alphay = cmplx(re, im);

		return array{ alphax.real(), alphay.real() };
	}

private:
	void timeEvolv() {
		auto r0 = initialPosition();
		auto v0 = initialVelocity();

		state[0] = r0[0];
		state[1] = r0[1];
		state[2] = v0[0];
		state[3] = v0[1];
		state[4] = 0.0;

		auto t = ts[0];
		auto tfinal = laserAtomConsts::Tf;
		auto dt = 0.01;

		auto write_state = [](const array& yy, double tt) {
			if (sqrt(pow(yy[0], 2) + pow(yy[1], 2)) < 0.05) throw "impossible";
		};
		//integrate_adaptive(controlled_stepper, newtonEqs, state, t, tfinal, dt, write_state);
		integrate_adaptive(controlled_stepper, newtonEqs, state, t, tfinal, dt);
	}

private:
	std::function<function_type> newtonEqs;
	array p0;
	int n_half_cycle;
	double abserr;
	double relerr;
	SaddlePoints sdlp;
	array ts;
	decltype(make_controlled< runge_kutta_dopri5<array> >(1e-15, 1e-8)) controlled_stepper;

private:
	array state = { 0.0, 0.0, 0.0, 0.0, 0.0 };
};

#endif

