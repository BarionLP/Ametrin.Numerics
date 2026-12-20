using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public static class SpanOperations
{
    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, Span<T> destination)
        where T : unmanaged
        where TOperator : IUnaryOperator<T>, allows ref struct
    {
        NumericsDebug.RequireSameDimensions(first, destination);
        unsafe
        {
            ref var valuesRef = ref MemoryMarshal.GetReference(first);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var totalSize = (nuint)first.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var firstVector = SimdHelper.LoadUnsafe(ref valuesRef, index);
                SimdHelper.StoreUnsafe(op.Invoke(firstVector), ref destinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = op.Invoke(Unsafe.Add(ref valuesRef, index));
            }
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, Span<T> destination)
        where T : unmanaged
        where TOperator : IBinaryOperator<T>, allows ref struct
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(first, second, destination);
            ref var leftRef = ref MemoryMarshal.GetReference(first);
            ref var rightRef = ref MemoryMarshal.GetReference(second);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var totalSize = (nuint)first.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var leftVector = SimdHelper.LoadUnsafe(ref leftRef, index);
                var rightVector = SimdHelper.LoadUnsafe(ref rightRef, index);
                SimdHelper.StoreUnsafe(op.Invoke(leftVector, rightVector), ref destinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = op.Invoke(Unsafe.Add(ref leftRef, index), Unsafe.Add(ref rightRef, index));
            }
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, Span<T> destination)
        where T : unmanaged
        where TOperator : ITernaryOperator<T>, allows ref struct
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(first, second, third, destination);
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<T>.Count;
            var totalSize = (nuint)first.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var firstVector = SimdHelper.LoadUnsafe(ref firstRef, index);
                var secondVector = SimdHelper.LoadUnsafe(ref secondRef, index);
                var thirdVector = SimdHelper.LoadUnsafe(ref thirdRef, index);
                SimdHelper.StoreUnsafe(op.Invoke(firstVector, secondVector, thirdVector), ref destinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = op.Invoke(Unsafe.Add(ref firstRef, index), Unsafe.Add(ref secondRef, index), Unsafe.Add(ref thirdRef, index));
            }
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, ReadOnlySpan<T> fourth, Span<T> firstDestination, Span<T> secondDestination)
        where T : unmanaged
        where TOperator : IQuaternaryOperator2<T>, allows ref struct
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(first, second, third, fourth);
            NumericsDebug.RequireSameDimensions(first, firstDestination, secondDestination);
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var fourthRef = ref MemoryMarshal.GetReference(fourth);
            ref var firstDestinationRef = ref MemoryMarshal.GetReference(firstDestination);
            ref var secondDestinationRef = ref MemoryMarshal.GetReference(secondDestination);
            var dataSize = (nuint)Vector<T>.Count;
            var totalSize = (nuint)first.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var firstVector = SimdHelper.LoadUnsafe(ref firstRef, index);
                var secondVector = SimdHelper.LoadUnsafe(ref secondRef, index);
                var thirdVector = SimdHelper.LoadUnsafe(ref thirdRef, index);
                var fourthVector = SimdHelper.LoadUnsafe(ref fourthRef, index);
                var (firstResult, secondResult) = op.Invoke(firstVector, secondVector, thirdVector, fourthVector);
                SimdHelper.StoreUnsafe(firstResult, ref firstDestinationRef, index);
                SimdHelper.StoreUnsafe(secondResult, ref secondDestinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                (Unsafe.Add(ref firstDestinationRef, index), Unsafe.Add(ref secondDestinationRef, index)) = op.Invoke(Unsafe.Add(ref firstRef, index), Unsafe.Add(ref secondRef, index), Unsafe.Add(ref thirdRef, index), Unsafe.Add(ref fourthRef, index));
            }
        }
    }

    public static void Map<T, TOperator>(in TOperator op, ReadOnlySpan<T> first, ReadOnlySpan<T> second, ReadOnlySpan<T> third, ReadOnlySpan<T> fourth, Span<T> firstDestination, Span<T> secondDestination, Span<T> thirdDestination)
        where T : unmanaged
        where TOperator : IQuaternaryOperator3<T>, allows ref struct
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(first, second, third, fourth);
            NumericsDebug.RequireSameDimensions(first, firstDestination, secondDestination, thirdDestination);
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var fourthRef = ref MemoryMarshal.GetReference(fourth);
            ref var firstDestinationRef = ref MemoryMarshal.GetReference(firstDestination);
            ref var secondDestinationRef = ref MemoryMarshal.GetReference(secondDestination);
            ref var thirdDestinationRef = ref MemoryMarshal.GetReference(thirdDestination);
            var dataSize = (nuint)Vector<T>.Count;
            var totalSize = (nuint)first.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var firstVector = SimdHelper.LoadUnsafe(ref firstRef, index);
                var secondVector = SimdHelper.LoadUnsafe(ref secondRef, index);
                var thirdVector = SimdHelper.LoadUnsafe(ref thirdRef, index);
                var fourthVector = SimdHelper.LoadUnsafe(ref fourthRef, index);
                var (firstResult, secondResult, thirdResult) = op.Invoke(firstVector, secondVector, thirdVector, fourthVector);
                SimdHelper.StoreUnsafe(firstResult, ref firstDestinationRef, index);
                SimdHelper.StoreUnsafe(secondResult, ref secondDestinationRef, index);
                SimdHelper.StoreUnsafe(thirdResult, ref thirdDestinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                (Unsafe.Add(ref firstDestinationRef, index), Unsafe.Add(ref secondDestinationRef, index), Unsafe.Add(ref thirdDestinationRef, index)) = op.Invoke(Unsafe.Add(ref firstRef, index), Unsafe.Add(ref secondRef, index), Unsafe.Add(ref thirdRef, index), Unsafe.Add(ref fourthRef, index));
            }
        }
    }
}

public interface IUnaryOperator<T>
    where T : unmanaged
{
    T Invoke(T value);
    Vector<T> Invoke(Vector<T> value);
}

public interface IBinaryOperator<T>
    where T : unmanaged
{
    T Invoke(T left, T right);
    Vector<T> Invoke(Vector<T> first, Vector<T> second);
}

public interface ITernaryOperator<T>
    where T : unmanaged
{
    T Invoke(T first, T second, T third);
    Vector<T> Invoke(Vector<T> first, Vector<T> second, Vector<T> third);
}

public interface IQuaternaryOperator2<T>
    where T : unmanaged
{
    (T, T) Invoke(T first, T second, T third, T fourth);
    (Vector<T>, Vector<T>) Invoke(Vector<T> first, Vector<T> second, Vector<T> third, Vector<T> fourth);
}

public interface IQuaternaryOperator3<T>
    where T : unmanaged
{
    (T, T, T) Invoke(T first, T second, T third, T fourth);
    (Vector<T>, Vector<T>, Vector<T>) Invoke(Vector<T> first, Vector<T> second, Vector<T> third, Vector<T> fourth);
}

public readonly ref struct TanhOperator : IUnaryOperator<float>
{
    public float Invoke(float value) => float.Tanh(value);

    public Vector<float> Invoke(Vector<float> value)
    {
        var abs = SimdHelper.Abs(value);
        var z = SimdHelper.Exp(-2f * abs) - Vector<float>.One; // may be numerically unstable, there is a internal ExpM1 operation in Numerics.Tensors but vectorized it just falls back to this
        var z2 = -z / (z + SimdHelper.Create(2f));
        var sign = SimdHelper.As<float, uint>(value) & SimdHelper.Create(~(uint)int.MaxValue); // change uint to match the binary size of T
        return SimdHelper.As<uint, float>(sign ^ SimdHelper.As<float, uint>(z2));
    }
}

public readonly ref struct SwishOperator : IUnaryOperator<float>
{
    public Vector<float> Invoke(Vector<float> value) => value / (Vector<float>.One + SimdHelper.Exp(-value));

    public float Invoke(float value) => value / (1f + float.Exp(-value));
}

public readonly ref struct Empty;