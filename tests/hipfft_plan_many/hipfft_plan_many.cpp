// hipfftMakePlanMany with the layouts M-PSDNS uses (epfftw.F90), checked
// against a host DFT. Exit code 0 = pass; otherwise the failing check's code.
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>
#include "hip/hip_runtime.h"
#include "hipfft.h"

using cd = std::complex<double>;

static std::vector<cd> dft(const std::vector<cd> &x, int sign)
{
    std::size_t n = x.size();
    std::vector<cd> y(n);
    for (std::size_t k = 0; k < n; k++)
    {
        cd sum = 0.0;
        for (std::size_t j = 0; j < n; j++)
        {
            sum += x[j] * std::polar(1.0, sign * 2.0 * M_PI * double(j * k) / double(n));
        }
        y[k] = sum;
    }
    return y;
}

template <typename Real>
static double tolerance()
{
    return std::is_same<Real, float>::value ? 1e-4 : 1e-10;
}

template <typename Real>
static hipfftResult execComplex(hipfftHandle plan, std::complex<Real> *data, int direction)
{
    if constexpr (std::is_same<Real, float>::value)
    {
        return hipfftExecC2C(plan, (hipfftComplex *)data, (hipfftComplex *)data, direction);
    }
    else
    {
        return hipfftExecZ2Z(plan, (hipfftDoubleComplex *)data, (hipfftDoubleComplex *)data, direction);
    }
}

template <typename Real>
static hipfftResult execForwardReal(hipfftHandle plan, Real *in, std::complex<Real> *out)
{
    if constexpr (std::is_same<Real, float>::value)
    {
        return hipfftExecR2C(plan, in, (hipfftComplex *)out);
    }
    else
    {
        return hipfftExecD2Z(plan, in, (hipfftDoubleComplex *)out);
    }
}

template <typename Real>
static hipfftResult execBackwardReal(hipfftHandle plan, std::complex<Real> *in, Real *out)
{
    if constexpr (std::is_same<Real, float>::value)
    {
        return hipfftExecC2R(plan, (hipfftComplex *)in, out);
    }
    else
    {
        return hipfftExecZ2D(plan, (hipfftDoubleComplex *)in, out);
    }
}

template <typename T>
static T *toDevice(const std::vector<T> &host)
{
    T *dev = nullptr;
    hipMalloc(&dev, host.size() * sizeof(T));
    hipMemcpy(dev, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice);
    return dev;
}

template <typename T>
static std::vector<T> toHost(const T *dev, std::size_t count)
{
    std::vector<T> host(count);
    hipDeviceSynchronize();
    hipMemcpy(host.data(), dev, count * sizeof(T), hipMemcpyDeviceToHost);
    return host;
}

// M-PSDNS plan creation order: Create, SetAutoAllocation(0), MakePlanMany.
static hipfftResult makePlan(hipfftHandle *plan, int n, int inembed, int istride, int idist,
                             int onembed, int ostride, int odist, hipfftType type, int batch)
{
    hipfftResult result = hipfftCreate(plan);
    if (result != HIPFFT_SUCCESS) return result;
    result = hipfftSetAutoAllocation(*plan, 0);
    if (result != HIPFFT_SUCCESS) return result;
    size_t workSize = 1;
    result = hipfftMakePlanMany(*plan, 1, &n, &inembed, istride, idist,
                                &onembed, ostride, odist, type, batch, &workSize);
    if (result == HIPFFT_SUCCESS && workSize != 0) return HIPFFT_INTERNAL_ERROR;
    return result;
}

// z/y plans: element (b, j) at b + j*batch, in place, forward then backward.
template <typename Real>
static int testInterleavedComplex(hipfftType type, int code)
{
    using C = std::complex<Real>;
    const int n = 8;
    const int batch = 5;
    std::vector<C> input(n * batch);
    for (int i = 0; i < n * batch; i++)
    {
        input[i] = C(Real(std::sin(0.3 * i)), Real(std::cos(0.7 * i)));
    }

    hipfftHandle plan;
    if (makePlan(&plan, n, n, batch, 1, n, batch, 1, type, batch) != HIPFFT_SUCCESS) return code;

    C *dev = toDevice(input);
    if (execComplex<Real>(plan, dev, HIPFFT_FORWARD) != HIPFFT_SUCCESS) return code + 1;
    std::vector<C> forward = toHost(dev, input.size());
    if (execComplex<Real>(plan, dev, HIPFFT_BACKWARD) != HIPFFT_SUCCESS) return code + 1;
    std::vector<C> roundTrip = toHost(dev, input.size());
    hipFree(dev);
    hipfftDestroy(plan);

    double scale = std::sqrt(double(n));
    for (int b = 0; b < batch; b++)
    {
        std::vector<cd> x(n);
        for (int j = 0; j < n; j++)
        {
            x[j] = cd(input[b + j * batch]);
        }
        std::vector<cd> expected = dft(x, -1);
        for (int k = 0; k < n; k++)
        {
            if (std::abs(cd(forward[b + k * batch]) - expected[k]) > tolerance<Real>() * n * scale) return code + 2;
            if (std::abs(cd(roundTrip[b + k * batch]) - double(n) * x[k]) > tolerance<Real>() * n * scale) return code + 3;
        }
    }
    return 0;
}

// x plans: padded real rows (dist = pad) to complex rows (dist = half), and back
// from padded complex rows (dist = halfPad) to padded real rows.
template <typename Real>
static int testPaddedReal(hipfftType forwardType, hipfftType backwardType, int code)
{
    using C = std::complex<Real>;
    const int n = 8;
    const int pad = n + 2;
    const int half = n / 2 + 1;
    const int halfPad = half + 1;
    const int batch = 3;

    std::vector<Real> real(pad * batch, Real(0));
    std::vector<std::vector<cd>> expected(batch);
    for (int b = 0; b < batch; b++)
    {
        std::vector<cd> x(n);
        for (int j = 0; j < n; j++)
        {
            real[b * pad + j] = Real(std::sin(0.5 * j + b) + 0.25 * b);
            x[j] = cd(real[b * pad + j]);
        }
        expected[b] = dft(x, -1);
    }

    hipfftHandle forwardPlan;
    if (makePlan(&forwardPlan, n, pad, 1, pad, half, 1, half, forwardType, batch) != HIPFFT_SUCCESS) return code;
    Real *devReal = toDevice(real);
    C *devHalf = toDevice(std::vector<C>(half * batch));
    if (execForwardReal<Real>(forwardPlan, devReal, devHalf) != HIPFFT_SUCCESS) return code + 1;
    std::vector<C> spectrum = toHost(devHalf, half * batch);
    hipFree(devReal);
    hipFree(devHalf);
    hipfftDestroy(forwardPlan);

    double scale = std::sqrt(double(n));
    for (int b = 0; b < batch; b++)
    {
        for (int k = 0; k < half; k++)
        {
            if (std::abs(cd(spectrum[b * half + k]) - expected[b][k]) > tolerance<Real>() * n * scale) return code + 2;
        }
    }

    std::vector<C> paddedSpectrum(halfPad * batch, C(0));
    for (int b = 0; b < batch; b++)
    {
        for (int k = 0; k < half; k++)
        {
            paddedSpectrum[b * halfPad + k] = C(expected[b][k]);
        }
    }

    hipfftHandle backwardPlan;
    if (makePlan(&backwardPlan, n, halfPad, 1, halfPad, pad, 1, pad, backwardType, batch) != HIPFFT_SUCCESS) return code + 3;
    C *devSpectrum = toDevice(paddedSpectrum);
    Real *devOut = toDevice(std::vector<Real>(pad * batch, Real(0)));
    if (execBackwardReal<Real>(backwardPlan, devSpectrum, devOut) != HIPFFT_SUCCESS) return code + 4;
    std::vector<Real> out = toHost(devOut, pad * batch);
    hipFree(devSpectrum);
    hipFree(devOut);
    hipfftDestroy(backwardPlan);

    for (int b = 0; b < batch; b++)
    {
        for (int j = 0; j < n; j++)
        {
            if (std::abs(double(out[b * pad + j]) - double(n) * double(real[b * pad + j])) > tolerance<Real>() * n * scale) return code + 5;
        }
    }
    return 0;
}

static int workAreaCalls()
{
    hipfftHandle plan;
    if (hipfftCreate(&plan) != HIPFFT_SUCCESS) return 90;
    if (hipfftSetAutoAllocation(plan, 0) != HIPFFT_SUCCESS) return 91;
    void *buffer = nullptr;
    hipMalloc(&buffer, 64);
    if (hipfftSetWorkArea(plan, buffer) != HIPFFT_SUCCESS) return 92;
    hipfftDestroy(plan);
    hipFree(buffer);
    return 0;
}

int main()
{
    int failure = 0;
    if (failure == 0) failure = testInterleavedComplex<float>(HIPFFT_C2C, 10);
    if (failure == 0) failure = testInterleavedComplex<double>(HIPFFT_Z2Z, 20);
    if (failure == 0) failure = testPaddedReal<float>(HIPFFT_R2C, HIPFFT_C2R, 30);
    if (failure == 0) failure = testPaddedReal<double>(HIPFFT_D2Z, HIPFFT_Z2D, 40);
    if (failure == 0) failure = workAreaCalls();
    return failure;
}
