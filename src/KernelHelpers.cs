using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Ametrin.Numerics;

public static class KernelHelpers
{
    /// <remarks>Both refs must point to at least <paramref name="count"/> readable elements.</remarks>
    public static unsafe T DotUnsafe<T>(ref T leftRef, ref T rightRef, nuint count)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        // TODO: meassure on AVX-512 and adjust if necessary
        unsafe
        {
            nuint dataSize = (nuint)Vector<T>.Count;
            var sum0 = Vector<T>.Zero;
            var sum1 = Vector<T>.Zero;
            var sum2 = Vector<T>.Zero;
            var sum3 = Vector<T>.Zero;

            // With one accumulator each addition would have to wait for the previous. We can start adding earlier than that. 
            nuint index = 0;
            for (; index + 4 * dataSize <= count; index += 4 * dataSize)
            {
                // TODO: FMA could bring a small additional boost
                sum0 += SimdHelper.LoadUnsafe(ref leftRef, index) * SimdHelper.LoadUnsafe(ref rightRef, index);
                sum1 += SimdHelper.LoadUnsafe(ref leftRef, index + dataSize) * SimdHelper.LoadUnsafe(ref rightRef, index + dataSize);
                sum2 += SimdHelper.LoadUnsafe(ref leftRef, index + 2 * dataSize) * SimdHelper.LoadUnsafe(ref rightRef, index + 2 * dataSize);
                sum3 += SimdHelper.LoadUnsafe(ref leftRef, index + 3 * dataSize) * SimdHelper.LoadUnsafe(ref rightRef, index + 3 * dataSize);
            }

            for (; index + dataSize <= count; index += dataSize)
            {
                sum0 += SimdHelper.LoadUnsafe(ref leftRef, index) * SimdHelper.LoadUnsafe(ref rightRef, index);
            }

            var sum = SimdHelper.Sum(sum0 + sum1 + sum2 + sum3);
            for (; index < count; index++)
            {
                sum += Unsafe.Add(ref leftRef, index) * Unsafe.Add(ref rightRef, index);
            }

            return sum;
        }
    }

    /// <remarks>can hurt perf when not inlined correctly</remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining), Experimental("AN100")]
    public static Vector<T> MultiplyAddEstimate<T>(Vector<T> x, Vector<T> y, Vector<T> addend)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        if (typeof(T) == typeof(float))
        {
            return SimdHelper.MultiplyAddEstimate(x.As<T, float>(), y.As<T, float>(), addend.As<T, float>()).As<float, T>();
        }

        if (typeof(T) == typeof(double))
        {
            return SimdHelper.MultiplyAddEstimate(x.As<T, double>(), y.As<T, double>(), addend.As<T, double>()).As<double, T>();
        }

        return x * y + addend;
    }
}