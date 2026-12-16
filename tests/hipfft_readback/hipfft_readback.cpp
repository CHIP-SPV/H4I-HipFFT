// Every exec function, result read on the host from hipHostMalloc memory right
// after hipDeviceSynchronize (no hipMemcpy, which orders the readback on the
// same queue and can hide a missing wait). Each case runs after an earlier FFT.
// Exit code 0 = pass; otherwise the number of the failing case.
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>
#include "hip/hip_runtime.h"
#include "hipfft.h"

using cd = std::complex<double>;

constexpr int n = 16;
constexpr int batch = 4;
constexpr int half = n / 2 + 1;

static std::vector<cd> dft(const std::vector<cd> &x, int sign)
{
    std::vector<cd> y(n);
    for (int k = 0; k < n; k++)
    {
        cd sum = 0.0;
        for (int j = 0; j < n; j++)
        {
            sum += x[j] * std::polar(1.0, sign * 2.0 * M_PI * double(j * k) / double(n));
        }
        y[k] = sum;
    }
    return y;
}

static double input(int b, int j)
{
    return std::sin(0.4 * j + b) + 0.1 * b;
}

static double inputImag(int b, int j)
{
    return std::cos(0.9 * j - b);
}

template <typename T>
static T *hostVisible(std::size_t count)
{
    T *p = nullptr;
    if (hipHostMalloc((void **)&p, count * sizeof(T), 0) != hipSuccess) return nullptr;
    std::memset((void *)p, 0, count * sizeof(T));
    return p;
}

// the earlier FFT: R2C on hipMalloc memory
static bool earlierFFT()
{
    float *in = nullptr;
    hipfftComplex *out = nullptr;
    hipMalloc((void **)&in, n * batch * sizeof(float));
    hipMalloc((void **)&out, half * batch * sizeof(hipfftComplex));
    hipMemset(in, 0, n * batch * sizeof(float));
    hipfftHandle plan;
    int nn = n;
    bool ok = hipfftPlanMany(&plan, 1, &nn, nullptr, 1, 0, nullptr, 1, 0, HIPFFT_R2C, batch) == HIPFFT_SUCCESS;
    ok = ok && hipfftExecR2C(plan, in, out) == HIPFFT_SUCCESS;
    hipDeviceSynchronize();
    hipfftDestroy(plan);
    hipFree(in);
    hipFree(out);
    return ok;
}

static bool makePlan(hipfftHandle *plan, hipfftType type)
{
    int nn = n;
    return hipfftPlanMany(plan, 1, &nn, nullptr, 1, 0, nullptr, 1, 0, type, batch) == HIPFFT_SUCCESS;
}

template <typename Real>
static double tolerance()
{
    return (std::is_same<Real, float>::value ? 1e-4 : 1e-10) * n * std::sqrt(double(n));
}

template <typename Real>
static hipfftResult execComplex(hipfftHandle plan, std::complex<Real> *in, std::complex<Real> *out, int direction)
{
    if constexpr (std::is_same<Real, float>::value)
    {
        return hipfftExecC2C(plan, (hipfftComplex *)in, (hipfftComplex *)out, direction);
    }
    else
    {
        return hipfftExecZ2Z(plan, (hipfftDoubleComplex *)in, (hipfftDoubleComplex *)out, direction);
    }
}

template <typename Real>
static bool complexCase(hipfftType type, int direction, bool inPlace)
{
    using C = std::complex<Real>;
    if (!earlierFFT()) return false;
    hipfftHandle plan;
    if (!makePlan(&plan, type)) return false;

    C *in = hostVisible<C>(n * batch);
    C *out = inPlace ? in : hostVisible<C>(n * batch);
    if (in == nullptr || out == nullptr) return false;
    for (int b = 0; b < batch; b++)
    {
        for (int j = 0; j < n; j++)
        {
            in[b * n + j] = C(Real(input(b, j)), Real(inputImag(b, j)));
        }
    }

    bool ok = execComplex<Real>(plan, in, out, direction) == HIPFFT_SUCCESS;
    hipDeviceSynchronize();
    for (int b = 0; ok && b < batch; b++)
    {
        std::vector<cd> x(n);
        for (int j = 0; j < n; j++)
        {
            x[j] = cd(input(b, j), inputImag(b, j));
        }
        std::vector<cd> expected = dft(x, direction == HIPFFT_FORWARD ? -1 : 1);
        for (int k = 0; k < n; k++)
        {
            ok = ok && std::abs(cd(out[b * n + k]) - expected[k]) < tolerance<Real>();
        }
    }

    hipfftDestroy(plan);
    if (!inPlace) hipHostFree(out);
    hipHostFree(in);
    return ok;
}

template <typename Real>
static bool forwardRealCase(hipfftType type)
{
    using C = std::complex<Real>;
    if (!earlierFFT()) return false;
    hipfftHandle plan;
    if (!makePlan(&plan, type)) return false;

    Real *in = hostVisible<Real>(n * batch);
    C *out = hostVisible<C>(half * batch);
    if (in == nullptr || out == nullptr) return false;
    for (int b = 0; b < batch; b++)
    {
        for (int j = 0; j < n; j++)
        {
            in[b * n + j] = Real(input(b, j));
        }
    }

    hipfftResult result;
    if constexpr (std::is_same<Real, float>::value)
    {
        result = hipfftExecR2C(plan, in, (hipfftComplex *)out);
    }
    else
    {
        result = hipfftExecD2Z(plan, in, (hipfftDoubleComplex *)out);
    }
    bool ok = result == HIPFFT_SUCCESS;
    hipDeviceSynchronize();
    for (int b = 0; ok && b < batch; b++)
    {
        std::vector<cd> x(n);
        for (int j = 0; j < n; j++)
        {
            x[j] = cd(input(b, j), 0.0);
        }
        std::vector<cd> expected = dft(x, -1);
        for (int k = 0; k < half; k++)
        {
            ok = ok && std::abs(cd(out[b * half + k]) - expected[k]) < tolerance<Real>();
        }
    }

    hipfftDestroy(plan);
    hipHostFree(out);
    hipHostFree(in);
    return ok;
}

template <typename Real>
static bool backwardRealCase(hipfftType type)
{
    using C = std::complex<Real>;
    if (!earlierFFT()) return false;
    hipfftHandle plan;
    if (!makePlan(&plan, type)) return false;

    C *in = hostVisible<C>(half * batch);
    Real *out = hostVisible<Real>(n * batch);
    if (in == nullptr || out == nullptr) return false;
    for (int b = 0; b < batch; b++)
    {
        std::vector<cd> x(n);
        for (int j = 0; j < n; j++)
        {
            x[j] = cd(input(b, j), 0.0);
        }
        std::vector<cd> spectrum = dft(x, -1);
        for (int k = 0; k < half; k++)
        {
            in[b * half + k] = C(spectrum[k]);
        }
    }

    hipfftResult result;
    if constexpr (std::is_same<Real, float>::value)
    {
        result = hipfftExecC2R(plan, (hipfftComplex *)in, out);
    }
    else
    {
        result = hipfftExecZ2D(plan, (hipfftDoubleComplex *)in, out);
    }
    bool ok = result == HIPFFT_SUCCESS;
    hipDeviceSynchronize();
    for (int b = 0; ok && b < batch; b++)
    {
        for (int j = 0; j < n; j++)
        {
            ok = ok && std::abs(double(out[b * n + j]) - n * input(b, j)) < tolerance<Real>();
        }
    }

    hipfftDestroy(plan);
    hipHostFree(out);
    hipHostFree(in);
    return ok;
}

int main()
{
    bool (*cases[])() = {
        [] { return complexCase<float>(HIPFFT_C2C, HIPFFT_FORWARD, true); },
        [] { return complexCase<float>(HIPFFT_C2C, HIPFFT_FORWARD, false); },
        [] { return complexCase<float>(HIPFFT_C2C, HIPFFT_BACKWARD, true); },
        [] { return complexCase<float>(HIPFFT_C2C, HIPFFT_BACKWARD, false); },
        [] { return complexCase<double>(HIPFFT_Z2Z, HIPFFT_FORWARD, true); },
        [] { return complexCase<double>(HIPFFT_Z2Z, HIPFFT_FORWARD, false); },
        [] { return complexCase<double>(HIPFFT_Z2Z, HIPFFT_BACKWARD, true); },
        [] { return complexCase<double>(HIPFFT_Z2Z, HIPFFT_BACKWARD, false); },
        [] { return forwardRealCase<float>(HIPFFT_R2C); },
        [] { return forwardRealCase<double>(HIPFFT_D2Z); },
        [] { return backwardRealCase<float>(HIPFFT_C2R); },
        [] { return backwardRealCase<double>(HIPFFT_Z2D); },
    };
    int count = sizeof(cases) / sizeof(cases[0]);
    for (int i = 0; i < count; i++)
    {
        if (!cases[i]()) return i + 1;
    }
    return 0;
}
