#ifndef Root_H_
#define Root_H_ 
#include <functional>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_multiroots.h>
#include <vector>
#include <string>


class Root {
public:
    typedef std::vector<double> function_type(const std::vector<double>&);
    // Root(abserr, relerr, maxiter)
    Root(const double abserr = 1e-12, const double relerr = 1e-8, const size_t maxit = 1000) :epsabs(abserr), epsrel(relerr), maxiter(maxit) {};
    std::vector<double> operator()(const std::function<function_type>& fx, const std::vector<double>& x0, std::string& evalResult) {
        //if (std::isnan(x0[0]) || std::isnan(x0[1])) throw "invalid initial guess";
        fun = fx;

        auto ndims = x0.size();
        const gsl_multiroot_fsolver_type* T = gsl_multiroot_fsolver_hybrids;
        gsl_multiroot_fsolver* s = gsl_multiroot_fsolver_alloc(T, ndims);

        int status;
        size_t iter = 0;

        gsl_multiroot_function f = { &Root::toZero_f_wrapper, ndims, this };

        gsl_vector* x = gsl_vector_alloc(ndims);

        for (size_t i = 0; i != ndims; ++i) {
            gsl_vector_set(x, i, x0[i]);
        }

        gsl_multiroot_fsolver_set(s, &f, x);

        //print_state (iter, s);

        do {
            ++iter;
            status = gsl_multiroot_fsolver_iterate(s);

            //print_state (iter, s);

            if (status)   /* check if solver is stuck */
                break;

            //status =
            //  gsl_multiroot_test_residual (s->f, 1e-7);
            status = gsl_multiroot_test_delta(s->dx, s->x, epsabs, epsrel);
        } while (status == GSL_CONTINUE && iter < maxiter);

        //printf ("status = %s\n", gsl_strerror (status));
        std::vector<double> root(ndims);
        for (size_t i = 0; i != ndims; ++i) {
            root[i] = gsl_vector_get(s->x, i);
        }

        gsl_multiroot_fsolver_free(s);
        gsl_vector_free(x);

        evalResult = std::string(gsl_strerror(status));

        return root;
    }

private:
    static int toZero_f_wrapper(const gsl_vector* x, void* params, gsl_vector* f) {
        return static_cast<Root*>(params)->toZero_f(x, f);
    }

    int toZero_f(const gsl_vector* x, gsl_vector* f) {
        size_t ndims = x->size;
        std::vector<double> state(ndims);
        for (size_t i = 0; i != ndims; ++i) {
            state[i] = gsl_vector_get(x, i);
        }

        auto toZero = fun(state);
        for (size_t i = 0; i != ndims; ++i) {
            gsl_vector_set(f, i, toZero[i]);;
        }
        return GSL_SUCCESS;
    }

private:
    std::function<function_type> fun;
    double epsabs;
    double epsrel;
    size_t maxiter;
};

#endif

