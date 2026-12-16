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
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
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

    /// <summary>Adds 6 rows of left multiplied by a packed strip of right to a destination tile that is 6 rows high and 2 vectors wide.</summary>
    /// <remarks>The strip holds 2 vectors per inner index without gaps. The accumulators have to be separate locals to stay in registers.</remarks>
    internal static unsafe void MultiplyAddTile6Unsafe<T>(ref T leftRef, nuint leftRowStride, nuint leftInnerStride, ref T packedRightRef, nuint innerCount, ref T destinationRef, nuint destinationStride)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        unsafe
        {
            var dataSize = (nuint)Vector<T>.Count;

            var d00 = Vector<T>.Zero;
            var d01 = Vector<T>.Zero;
            var d10 = Vector<T>.Zero;
            var d11 = Vector<T>.Zero;
            var d20 = Vector<T>.Zero;
            var d21 = Vector<T>.Zero;
            var d30 = Vector<T>.Zero;
            var d31 = Vector<T>.Zero;
            var d40 = Vector<T>.Zero;
            var d41 = Vector<T>.Zero;
            var d50 = Vector<T>.Zero;
            var d51 = Vector<T>.Zero;

            ref var left1Ref = ref Unsafe.Add(ref leftRef, leftRowStride);
            ref var left2Ref = ref Unsafe.Add(ref left1Ref, leftRowStride);
            ref var left3Ref = ref Unsafe.Add(ref left2Ref, leftRowStride);
            ref var left4Ref = ref Unsafe.Add(ref left3Ref, leftRowStride);
            ref var left5Ref = ref Unsafe.Add(ref left4Ref, leftRowStride);

            nuint leftOffset = 0;
            for (nuint k = 0; k < innerCount; k++)
            {
                var r0 = SimdHelper.LoadUnsafe(ref packedRightRef);
                var r1 = SimdHelper.LoadUnsafe(ref packedRightRef, dataSize);

                var l = new Vector<T>(Unsafe.Add(ref leftRef, leftOffset));
                d00 = MultiplyAddEstimate(l, r0, d00);
                d01 = MultiplyAddEstimate(l, r1, d01);

                l = new Vector<T>(Unsafe.Add(ref left1Ref, leftOffset));
                d10 = MultiplyAddEstimate(l, r0, d10);
                d11 = MultiplyAddEstimate(l, r1, d11);

                l = new Vector<T>(Unsafe.Add(ref left2Ref, leftOffset));
                d20 = MultiplyAddEstimate(l, r0, d20);
                d21 = MultiplyAddEstimate(l, r1, d21);

                l = new Vector<T>(Unsafe.Add(ref left3Ref, leftOffset));
                d30 = MultiplyAddEstimate(l, r0, d30);
                d31 = MultiplyAddEstimate(l, r1, d31);

                l = new Vector<T>(Unsafe.Add(ref left4Ref, leftOffset));
                d40 = MultiplyAddEstimate(l, r0, d40);
                d41 = MultiplyAddEstimate(l, r1, d41);

                l = new Vector<T>(Unsafe.Add(ref left5Ref, leftOffset));
                d50 = MultiplyAddEstimate(l, r0, d50);
                d51 = MultiplyAddEstimate(l, r1, d51);

                leftOffset += leftInnerStride;
                packedRightRef = ref Unsafe.Add(ref packedRightRef, 2 * dataSize);
            }

            AddToUnsafe(d00, ref destinationRef, 0);
            AddToUnsafe(d01, ref destinationRef, dataSize);
            AddToUnsafe(d10, ref destinationRef, destinationStride);
            AddToUnsafe(d11, ref destinationRef, destinationStride + dataSize);
            AddToUnsafe(d20, ref destinationRef, 2 * destinationStride);
            AddToUnsafe(d21, ref destinationRef, 2 * destinationStride + dataSize);
            AddToUnsafe(d30, ref destinationRef, 3 * destinationStride);
            AddToUnsafe(d31, ref destinationRef, 3 * destinationStride + dataSize);
            AddToUnsafe(d40, ref destinationRef, 4 * destinationStride);
            AddToUnsafe(d41, ref destinationRef, 4 * destinationStride + dataSize);
            AddToUnsafe(d50, ref destinationRef, 5 * destinationStride);
            AddToUnsafe(d51, ref destinationRef, 5 * destinationStride + dataSize);
        }
    }

    /// <summary>Single row version of <see cref="MultiplyAddTile6Unsafe"/> for leftover rows.</summary>
    internal static unsafe void MultiplyAddTile1Unsafe<T>(ref T leftRef, nuint leftInnerStride, ref T packedRightRef, nuint innerCount, ref T destinationRef)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        unsafe
        {
            var dataSize = (nuint)Vector<T>.Count;

            var d00 = Vector<T>.Zero;
            var d01 = Vector<T>.Zero;

            nuint leftOffset = 0;
            for (nuint k = 0; k < innerCount; k++)
            {
                var r0 = SimdHelper.LoadUnsafe(ref packedRightRef);
                var r1 = SimdHelper.LoadUnsafe(ref packedRightRef, dataSize);

                var l = new Vector<T>(Unsafe.Add(ref leftRef, leftOffset));
                d00 = MultiplyAddEstimate(l, r0, d00);
                d01 = MultiplyAddEstimate(l, r1, d01);

                leftOffset += leftInnerStride;
                packedRightRef = ref Unsafe.Add(ref packedRightRef, 2 * dataSize);
            }

            AddToUnsafe(d00, ref destinationRef, 0);
            AddToUnsafe(d01, ref destinationRef, dataSize);
        }
    }

    /// <summary>Copies columns of a matrix into a strip that holds <paramref name="destinationStride"/> values per inner index.</summary>
    internal static unsafe void PackUnsafe<T>(ref T sourceRef, nuint sourceInnerStride, nuint sourceColumnStride, nuint innerCount, nuint columnCount, ref T destinationRef, nuint destinationStride)
        where T : unmanaged
    {
        unsafe
        {
            nuint column = 0;
            for (; column + 4 <= columnCount; column += 4)
            {
                ref var source0Ref = ref Unsafe.Add(ref sourceRef, column * sourceColumnStride);
                ref var source1Ref = ref Unsafe.Add(ref source0Ref, sourceColumnStride);
                ref var source2Ref = ref Unsafe.Add(ref source1Ref, sourceColumnStride);
                ref var source3Ref = ref Unsafe.Add(ref source2Ref, sourceColumnStride);
                ref var destinationRowRef = ref Unsafe.Add(ref destinationRef, column);

                nuint sourceOffset = 0;
                for (nuint k = 0; k < innerCount; k++)
                {
                    destinationRowRef = Unsafe.Add(ref source0Ref, sourceOffset);
                    Unsafe.Add(ref destinationRowRef, 1) = Unsafe.Add(ref source1Ref, sourceOffset);
                    Unsafe.Add(ref destinationRowRef, 2) = Unsafe.Add(ref source2Ref, sourceOffset);
                    Unsafe.Add(ref destinationRowRef, 3) = Unsafe.Add(ref source3Ref, sourceOffset);

                    sourceOffset += sourceInnerStride;
                    destinationRowRef = ref Unsafe.Add(ref destinationRowRef, destinationStride);
                }
            }

            for (; column < columnCount; column++)
            {
                ref var sourceColumnRef = ref Unsafe.Add(ref sourceRef, column * sourceColumnStride);
                ref var destinationColumnRef = ref Unsafe.Add(ref destinationRef, column);

                for (nuint k = 0; k < innerCount; k++)
                {
                    destinationColumnRef = sourceColumnRef;
                    sourceColumnRef = ref Unsafe.Add(ref sourceColumnRef, sourceInnerStride);
                    destinationColumnRef = ref Unsafe.Add(ref destinationColumnRef, destinationStride);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AddToUnsafe<T>(Vector<T> value, ref T destination, nuint offset)
        where T : unmanaged
    {
        unsafe
        {
            SimdHelper.StoreUnsafe(SimdHelper.LoadUnsafe(ref destination, offset) + value, ref destination, offset);
        }
    }
}