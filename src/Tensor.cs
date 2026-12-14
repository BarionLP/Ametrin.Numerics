using System.Numerics;

namespace Ametrin.Numerics;

public readonly struct Tensor<T, TShape> where T : unmanaged where TShape : struct, IShape<TShape>
{
    private readonly Arena arena;
    private readonly SpanHandle<T> handle;
    private readonly int offset;
    public readonly TShape Shape;
    public Span<T> AsSpan() => arena.Span(handle, offset, Shape.ElementCount);
}

public static class TensorExtensions
{
    extension<T>(Tensor<T, Dim> vector) where T : unmanaged
    {
        public ref T this[int index] => ref vector.AsSpan()[index];
    }

    extension<T>(Tensor<T, Dim<Dim>> matrix) where T : unmanaged
    {
        public ref T this[int row, int column]
        {
            get
            {
                var columns = matrix.Shape.Inner.Length;
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)column, (uint)columns, nameof(column));
                return ref matrix.AsSpan()[row * columns + column];
            }
        }
    }

    extension<T, TShape>(Tensor<T, TShape> tensor) where T : unmanaged where TShape : struct, IShape<TShape>
    {
        public ref T this[params ReadOnlySpan<int> indices]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfNotEqual(indices.Length, TShape.Rank, nameof(indices));
                return ref tensor.AsSpan()[tensor.Shape.FlatIndexUnchecked(indices)];
            }
        }
    }

    extension<T, TShape>(Tensor<T, TShape> tensor) where T : unmanaged, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T> where TShape : struct, IShape<TShape>
    {
        public T Sum() => TensorPrimitives.Sum(tensor.AsSpan());
    }

    extension<T, TShape>(Tensor<T, TShape> tensor) where T : unmanaged, INumber<T> where TShape : struct, IShape<TShape>
    {
        public T Min() => TensorPrimitives.Min(tensor.AsSpan());
        public T Max() => TensorPrimitives.Max(tensor.AsSpan());
    }
}