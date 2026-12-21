using System.Numerics;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public static class SpanOperations
{
    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, Span<T> destination)
        where T : unmanaged
        where TOperator : IUnaryOperator<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, destination);

        if (first.Length < Vector<T>.Count)
        {
            StorePartial(op.Invoke(LoadPadded(first)), destination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            // Instead of handling leftover elements separately, the last full vector covers them and may overlap the previous one.
            // It is computed before the loop, which might overwrite its inputs, and stored after it.
            var last = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                SimdHelper.StoreUnsafe(op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index)), ref destinationRef, index);
            }
            SimdHelper.StoreUnsafe(last, ref destinationRef, lastIndex);
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, Span<T> destination)
        where T : unmanaged
        where TOperator : IBinaryOperator<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, second, destination);

        if (first.Length < Vector<T>.Count)
        {
            StorePartial(op.Invoke(LoadPadded(first), LoadPadded(second)), destination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            var last = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex), SimdHelper.LoadUnsafe(ref secondRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                SimdHelper.StoreUnsafe(op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index), SimdHelper.LoadUnsafe(ref secondRef, index)), ref destinationRef, index);
            }
            SimdHelper.StoreUnsafe(last, ref destinationRef, lastIndex);
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, Span<T> destination)
        where T : unmanaged
        where TOperator : ITernaryOperator<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, second, third, destination);

        if (first.Length < Vector<T>.Count)
        {
            StorePartial(op.Invoke(LoadPadded(first), LoadPadded(second), LoadPadded(third)), destination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            var last = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex), SimdHelper.LoadUnsafe(ref secondRef, lastIndex), SimdHelper.LoadUnsafe(ref thirdRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                SimdHelper.StoreUnsafe(op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index), SimdHelper.LoadUnsafe(ref secondRef, index), SimdHelper.LoadUnsafe(ref thirdRef, index)), ref destinationRef, index);
            }
            SimdHelper.StoreUnsafe(last, ref destinationRef, lastIndex);
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, Span<T> firstDestination, Span<T> secondDestination)
        where T : unmanaged
        where TOperator : ITernaryOperator2<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, second, third);
        NumericsDebug.RequireSameDimensions(first, firstDestination, secondDestination);

        if (first.Length < Vector<T>.Count)
        {
            var (firstResult, secondResult) = op.Invoke(LoadPadded(first), LoadPadded(second), LoadPadded(third));
            StorePartial(firstResult, firstDestination);
            StorePartial(secondResult, secondDestination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var firstDestinationRef = ref MemoryMarshal.GetReference(firstDestination);
            ref var secondDestinationRef = ref MemoryMarshal.GetReference(secondDestination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            var (firstLast, secondLast) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex), SimdHelper.LoadUnsafe(ref secondRef, lastIndex), SimdHelper.LoadUnsafe(ref thirdRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                var (firstResult, secondResult) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index), SimdHelper.LoadUnsafe(ref secondRef, index), SimdHelper.LoadUnsafe(ref thirdRef, index));
                SimdHelper.StoreUnsafe(firstResult, ref firstDestinationRef, index);
                SimdHelper.StoreUnsafe(secondResult, ref secondDestinationRef, index);
            }
            SimdHelper.StoreUnsafe(firstLast, ref firstDestinationRef, lastIndex);
            SimdHelper.StoreUnsafe(secondLast, ref secondDestinationRef, lastIndex);
        }
    }
    
    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, ReadOnlySpan<T> fourth, Span<T> firstDestination, Span<T> secondDestination)
        where T : unmanaged
        where TOperator : IQuaternaryOperator2<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, second, third, fourth);
        NumericsDebug.RequireSameDimensions(first, firstDestination, secondDestination);

        if (first.Length < Vector<T>.Count)
        {
            var (firstResult, secondResult) = op.Invoke(LoadPadded(first), LoadPadded(second), LoadPadded(third), LoadPadded(fourth));
            StorePartial(firstResult, firstDestination);
            StorePartial(secondResult, secondDestination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var fourthRef = ref MemoryMarshal.GetReference(fourth);
            ref var firstDestinationRef = ref MemoryMarshal.GetReference(firstDestination);
            ref var secondDestinationRef = ref MemoryMarshal.GetReference(secondDestination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            var (firstLast, secondLast) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex), SimdHelper.LoadUnsafe(ref secondRef, lastIndex), SimdHelper.LoadUnsafe(ref thirdRef, lastIndex), SimdHelper.LoadUnsafe(ref fourthRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                var (firstResult, secondResult) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index), SimdHelper.LoadUnsafe(ref secondRef, index), SimdHelper.LoadUnsafe(ref thirdRef, index), SimdHelper.LoadUnsafe(ref fourthRef, index));
                SimdHelper.StoreUnsafe(firstResult, ref firstDestinationRef, index);
                SimdHelper.StoreUnsafe(secondResult, ref secondDestinationRef, index);
            }
            SimdHelper.StoreUnsafe(firstLast, ref firstDestinationRef, lastIndex);
            SimdHelper.StoreUnsafe(secondLast, ref secondDestinationRef, lastIndex);
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, ReadOnlySpan<T> fourth, Span<T> firstDestination, Span<T> secondDestination, Span<T> thirdDestination)
        where T : unmanaged
        where TOperator : IQuaternaryOperator3<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, second, third, fourth);
        NumericsDebug.RequireSameDimensions(first, firstDestination, secondDestination, thirdDestination);

        if (first.Length < Vector<T>.Count)
        {
            var (firstResult, secondResult, thirdResult) = op.Invoke(LoadPadded(first), LoadPadded(second), LoadPadded(third), LoadPadded(fourth));
            StorePartial(firstResult, firstDestination);
            StorePartial(secondResult, secondDestination);
            StorePartial(thirdResult, thirdDestination);
            return;
        }

        unsafe
        {
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var fourthRef = ref MemoryMarshal.GetReference(fourth);
            ref var firstDestinationRef = ref MemoryMarshal.GetReference(firstDestination);
            ref var secondDestinationRef = ref MemoryMarshal.GetReference(secondDestination);
            ref var thirdDestinationRef = ref MemoryMarshal.GetReference(thirdDestination);
            var dataSize = (nuint)Vector<T>.Count;
            var lastIndex = (nuint)first.Length - dataSize;

            var (firstLast, secondLast, thirdLast) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, lastIndex), SimdHelper.LoadUnsafe(ref secondRef, lastIndex), SimdHelper.LoadUnsafe(ref thirdRef, lastIndex), SimdHelper.LoadUnsafe(ref fourthRef, lastIndex));
            for (nuint index = 0; index < lastIndex; index += dataSize)
            {
                var (firstResult, secondResult, thirdResult) = op.Invoke(SimdHelper.LoadUnsafe(ref firstRef, index), SimdHelper.LoadUnsafe(ref secondRef, index), SimdHelper.LoadUnsafe(ref thirdRef, index), SimdHelper.LoadUnsafe(ref fourthRef, index));
                SimdHelper.StoreUnsafe(firstResult, ref firstDestinationRef, index);
                SimdHelper.StoreUnsafe(secondResult, ref secondDestinationRef, index);
                SimdHelper.StoreUnsafe(thirdResult, ref thirdDestinationRef, index);
            }
            SimdHelper.StoreUnsafe(firstLast, ref firstDestinationRef, lastIndex);
            SimdHelper.StoreUnsafe(secondLast, ref secondDestinationRef, lastIndex);
            SimdHelper.StoreUnsafe(thirdLast, ref thirdDestinationRef, lastIndex);
        }
    }

    private static Vector<T> LoadPadded<T>(ReadOnlySpan<T> values)
        where T : unmanaged
    {
        Span<T> buffer = stackalloc T[Vector<T>.Count];
        buffer.Clear();
        values.CopyTo(buffer);
        return new(buffer);
    }

    private static void StorePartial<T>(Vector<T> vector, Span<T> destination)
        where T : unmanaged
    {
        Span<T> buffer = stackalloc T[Vector<T>.Count];
        vector.CopyTo(buffer);
        buffer[..destination.Length].CopyTo(destination);
    }
}

public interface IUnaryOperator<T>
    where T : unmanaged
{
    Vector<T> Invoke(Vector<T> value);
}

public interface IBinaryOperator<T>
    where T : unmanaged
{
    Vector<T> Invoke(Vector<T> first, Vector<T> second);
}

public interface ITernaryOperator<T>
    where T : unmanaged
{
    Vector<T> Invoke(Vector<T> first, Vector<T> second, Vector<T> third);
}

public interface ITernaryOperator2<T>
    where T : unmanaged
{
    (Vector<T>, Vector<T>) Invoke(Vector<T> first, Vector<T> second, Vector<T> third);
}

public interface IQuaternaryOperator2<T>
    where T : unmanaged
{
    (Vector<T>, Vector<T>) Invoke(Vector<T> first, Vector<T> second, Vector<T> third, Vector<T> fourth);
}

public interface IQuaternaryOperator3<T>
    where T : unmanaged
{
    (Vector<T>, Vector<T>, Vector<T>) Invoke(Vector<T> first, Vector<T> second, Vector<T> third, Vector<T> fourth);
}

public readonly ref struct TanhOperator : IUnaryOperator<float>
{
    public Vector<float> Invoke(Vector<float> value)
    {
        var abs = SimdHelper.Abs(value);
        var z = SimdHelper.Exp(-2f * abs) - 1f; // may be numerically unstable, there is a internal ExpM1 operation in Numerics.Tensors but vectorized it just falls back to this
        var z2 = -z / (z + 2f);
        var sign = SimdHelper.As<float, uint>(value) & SimdHelper.Create(~(uint)int.MaxValue); // change uint to match the binary size of T
        return SimdHelper.As<uint, float>(sign ^ SimdHelper.As<float, uint>(z2));
    }
}

/// <summary>
/// Sigmoid Linear Unit, equivalent to Swish with β = 1
/// </summary>
public readonly ref struct SiLUOperator : IUnaryOperator<float>, IUnaryOperator<double>
{
    public static Vector<float> Invoke(Vector<float> value) => Invoke(value, InverseSigmoid(value));
    public static Vector<float> Invoke(Vector<float> value, Vector<float> inverseSigmoid) => value / inverseSigmoid;
    public static Vector<double> Invoke(Vector<double> value) => Invoke(value, InverseSigmoid(value));
    public static Vector<double> Invoke(Vector<double> value, Vector<double> inverseSigmoid) => value / inverseSigmoid;
    
    public static Vector<float> InverseSigmoid(Vector<float> value) => 1.0f + SimdHelper.Exp(-value);
    public static Vector<double> InverseSigmoid(Vector<double> value) => 1.0 + SimdHelper.Exp(-value);

    Vector<double> IUnaryOperator<double>.Invoke(Vector<double> value) => Invoke(value);
    Vector<float> IUnaryOperator<float>.Invoke(Vector<float> value) => Invoke(value);
}

public readonly ref struct SiLUDerivativeOperator : IUnaryOperator<float>, IUnaryOperator<double>
{
    public static Vector<float> Invoke(Vector<float> value)
    {
        var sigmoid = 1.0f / SiLUOperator.InverseSigmoid(value);
        return Invoke(value, sigmoid);
    }
    public static Vector<float> Invoke(Vector<float> value, Vector<float> sigmoid) => sigmoid * (1.0f + value * (1.0f - sigmoid));

    public static Vector<double> Invoke(Vector<double> value)
    {
        var sigmoid = 1.0 / SiLUOperator.InverseSigmoid(value);
        return Invoke(value, sigmoid);
    }
    public static Vector<double> Invoke(Vector<double> value, Vector<double> sigmoid) => sigmoid * (1.0 + value * (1.0 - sigmoid));

    Vector<double> IUnaryOperator<double>.Invoke(Vector<double> value) => Invoke(value);
    Vector<float> IUnaryOperator<float>.Invoke(Vector<float> value) => Invoke(value);
}

public readonly ref struct Empty;