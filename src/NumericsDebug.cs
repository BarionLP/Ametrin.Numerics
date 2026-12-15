using System.Numerics;

namespace Ametrin.Numerics;

public static class NumericsDebug
{
    const string SPAN_SIZE_MISMATCH = "Spans don't match in size";
    const string TENSOR_DIMENSION_MISMATCH = "Tensors don't match in size";

    [StackTraceHidden]
    public static void RequireSameDimensions<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        ThrowIf(a.Length != b.Length, SPAN_SIZE_MISMATCH);
    }

    [StackTraceHidden]
    public static void RequireSameDimensions<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, ReadOnlySpan<T> c)
    {
        ThrowIf(a.Length != b.Length || a.Length != c.Length, SPAN_SIZE_MISMATCH);
    }

    [StackTraceHidden]
    public static void RequireSameDimensions<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, ReadOnlySpan<T> c, ReadOnlySpan<T> d)
    {
        ThrowIf(a.Length != b.Length || a.Length != c.Length || a.Length != d.Length, SPAN_SIZE_MISMATCH);
    }


    [Conditional("DEBUG"), StackTraceHidden]
    public static void AssertValidNumbers<T, TShape>(Tensor<T, TShape> tensor) where TShape : struct, IShape<TShape>
        where T : unmanaged, IFloatingPointIeee754<T>
    {
        AssertValidNumbers(tensor.AsSpan(), "Tensor contains invalid numbers");
    }

    [Conditional("DEBUG"), StackTraceHidden]
    public static void AssertValidNumbers(ReadOnlySpan<Weight> span, string message = "Span contains invalid numbers")
    {
        Debug.Assert(!span.ContainsAny([Weight.NaN, Weight.NegativeInfinity, Weight.PositiveInfinity]), message);
    }


    [Conditional("DEBUG"), StackTraceHidden]
    public static void AssertValidNumbers<T>(ReadOnlySpan<T> span, string message = "Span contains invalid numbers")
        where T : IFloatingPointIeee754<T>
    {
        Debug.Assert(!span.ContainsAny([T.NaN, T.NegativeInfinity, T.PositiveInfinity]), message);
    }

    [StackTraceHidden]
    public static void RequireSameShape<TShape>(TShape a, TShape b) where TShape : struct, IShape<TShape>
    {
        ThrowIf(a != b, TENSOR_DIMENSION_MISMATCH);
    }

    [StackTraceHidden]
    public static void RequireSameShape<TShape>(TShape a, TShape b, TShape c) where TShape : struct, IShape<TShape>
    {
        ThrowIf(a != b || a != c, TENSOR_DIMENSION_MISMATCH);
    }

    [StackTraceHidden]
    public static void RequireSameShape<TShape>(TShape a, TShape b, TShape c, TShape d) where TShape : struct, IShape<TShape>
    {
        ThrowIf(a != b || a != c || a != d, TENSOR_DIMENSION_MISMATCH);
    }


    [StackTraceHidden]
    public static void RequireValidNumbers<TShape>(ReadOnlyTensor<Weight, TShape> tensor) where TShape : struct, IShape<TShape>
    {
        RequireValidNumbers(tensor.AsSpan(), "Tensor contains invalid numbers");
    }
    [StackTraceHidden]
    public static void RequireValidNumbers(ReadOnlySpan<Weight> span, string message = "Span contains invalid numbers")
    {
        ThrowIf(span.ContainsAny([Weight.NaN, Weight.NegativeInfinity, Weight.PositiveInfinity]), message);
    }

    [StackTraceHidden]
    private static void ThrowIf(bool condition, string message)
    {
        if (condition)
        {
            throw new ArgumentException(message);
        }
    }
}
