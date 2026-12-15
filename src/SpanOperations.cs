using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public static class SpanOperations
{
    public static void MapTo<TOperator>(ReadOnlySpan<Weight> values, Span<Weight> destination)
        where TOperator : IUnaryOperator<Empty>, allows ref struct
        => MapTo<TOperator, Empty>(default, values, destination);
    public static void MapTo<TOperator>(in TOperator state, ReadOnlySpan<Weight> values, Span<Weight> destination)
        where TOperator : IUnaryOperator<TOperator>, allows ref struct
        => MapTo<TOperator, TOperator>(state, values, destination);
    public static void MapTo<TOperator, TState>(in TState state, ReadOnlySpan<Weight> values, Span<Weight> destination)
        where TOperator : IUnaryOperator<TState>, allows ref struct
        where TState : allows ref struct
    {
        NumericsDebug.RequireSameDimensions(values, destination);
        unsafe
        {   
            ref var valuesRef = ref MemoryMarshal.GetReference(values);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<Weight>.Count;
            var totalSize = (nuint)values.Length;

            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var simdVector = SimdHelper.LoadUnsafe(ref valuesRef, index);
                SimdHelper.StoreUnsafe(TOperator.Invoke(in state, simdVector), ref destinationRef, index);
            }

            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = TOperator.Invoke(state, Unsafe.Add(ref valuesRef, index));
            }
        }
    }

    public static void MapTo<TOperator>(in TOperator state, ReadOnlySpan<Weight> left, ReadOnlySpan<Weight> right, Span<Weight> destination)
        where TOperator : IBinaryOperator<TOperator>, allows ref struct
        => MapTo<TOperator, TOperator>(state, left, right, destination);

    public static void MapTo<TOperator, TState>(in TState state, ReadOnlySpan<Weight> left, ReadOnlySpan<Weight> right, Span<Weight> destination)
        where TOperator : IBinaryOperator<TState>, allows ref struct
        where TState : allows ref struct
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(left, right, destination);
            ref var leftRef = ref MemoryMarshal.GetReference(left);
            ref var rightRef = ref MemoryMarshal.GetReference(right);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<Weight>.Count;
            var totalSize = (nuint)left.Length;
    
            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var leftVector = SimdHelper.LoadUnsafe(ref leftRef, index);
                var rightVector = SimdHelper.LoadUnsafe(ref rightRef, index);
                SimdHelper.StoreUnsafe(TOperator.Invoke(state, leftVector, rightVector), ref destinationRef, index);
            }
    
            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = TOperator.Invoke(state, Unsafe.Add(ref leftRef, index), Unsafe.Add(ref rightRef, index));
            }
        }
    }

    public static void MapTo<TOperator>(in TOperator state, ReadOnlySpan<Weight> first, ReadOnlySpan<Weight> second, ReadOnlySpan<Weight> third, Span<Weight> destination)
        where TOperator : ITernaryOperator<TOperator>
    {
        unsafe
        {
            NumericsDebug.RequireSameDimensions(first, second, third, destination);
            ref var firstRef = ref MemoryMarshal.GetReference(first);
            ref var secondRef = ref MemoryMarshal.GetReference(second);
            ref var thirdRef = ref MemoryMarshal.GetReference(third);
            ref var destinationRef = ref MemoryMarshal.GetReference(destination);
            var dataSize = (nuint)Vector<Weight>.Count;
            var totalSize = (nuint)first.Length;
    
            nuint index = 0;
            for (; index + dataSize <= totalSize; index += dataSize)
            {
                var firstVector = SimdHelper.LoadUnsafe(ref firstRef, index);
                var secondVector = SimdHelper.LoadUnsafe(ref secondRef, index);
                var thirdVector = SimdHelper.LoadUnsafe(ref thirdRef, index);
                SimdHelper.StoreUnsafe(TOperator.Invoke(state, firstVector, secondVector, thirdVector), ref destinationRef, index);
            }
    
            for (; index < totalSize; index++)
            {
                ref var d = ref Unsafe.Add(ref destinationRef, index);
                d = TOperator.Invoke(state, Unsafe.Add(ref firstRef, index), Unsafe.Add(ref secondRef, index), Unsafe.Add(ref thirdRef, index));
            }
        }
    }

}

public interface IUnaryOperator<TState>
    where TState : allows ref struct
{
    static abstract Weight Invoke(in TState state, Weight value);
    static abstract Vector<Weight> Invoke(in TState state, Vector<Weight> value);
}

public interface IBinaryOperator<TState>
    where TState : allows ref struct
{
    static abstract Weight Invoke(in TState state, Weight left, Weight right);
    static abstract Vector<Weight> Invoke(in TState state, Vector<Weight> left, Vector<Weight> right);
}

public interface ITernaryOperator<TState>
    where TState : allows ref struct
{
    static abstract Weight Invoke(in TState state, Weight first, Weight second, Weight third);
    static abstract Vector<Weight> Invoke(in TState state, Vector<Weight> first, Vector<Weight> second, Vector<Weight> third);
}

public readonly ref struct TanhOperator : IUnaryOperator<Empty>
{
    public static Weight Invoke(in Empty state, Weight value) => Weight.Tanh(value);

    public static Vector<Weight> Invoke(in Empty state, Vector<Weight> value)
    {
        var abs = SimdHelper.Abs(value);
        var z = SimdHelper.Exp(-2 * abs) - Vector<Weight>.One; // may be numerically unstable there is a internal ExpM1 operation in Numerics.Tensors but vectorized it just falls back to this
        var z2 = -z / (z + SimdHelper.Create((Weight)2));
        var sign = SimdHelper.As<Weight, uint>(value) & SimdHelper.Create(~(uint)int.MaxValue); // when changing Weight also change uint to match the binary size
        return SimdHelper.As<uint, Weight>(sign ^ SimdHelper.As<float, uint>(z2));
    }
}

public readonly ref struct SwishOperator : IUnaryOperator<Empty>
{
    public static Vector<Weight> Invoke(in Empty state, Vector<Weight> value) => value / (Vector<Weight>.One + SimdHelper.Exp(-value));

    public static float Invoke(in Empty state, float value) => value / ((Weight)1 + Weight.Exp(-value));
}

public readonly ref struct Empty;