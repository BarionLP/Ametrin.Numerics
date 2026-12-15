using System.Numerics;

namespace Ametrin.Numerics;

public interface IShape<TSelf> : IEquatable<TSelf>, IEqualityOperators<TSelf, TSelf, bool> where TSelf : struct, IShape<TSelf>
{
    static abstract int Rank { get; }
    int ElementCount { get; }
    internal int GetLengthUnchecked(int axis);
    public int FlatIndex(ReadOnlySpan<int> indices);
    void CopyLengthsTo(Span<int> destination);
}

public static class Shape
{
    public static Shape1D Of(int d0) => new(d0);
    public static Shape<Shape1D> Of(int d0, int d1) => new(d0, Of(d1));
    public static Shape<Shape<Shape1D>> Of(int d0, int d1, int d2) => new(d0, Of(d1, d2));
    public static Shape<TShape> Prepend<TShape>(int length, TShape shape) where TShape : struct, IShape<TShape> => new(length, shape);

    extension<TShape>(TShape shape) where TShape : struct, IShape<TShape>
    {
        public int GetLength(int axis)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)axis, (uint)TShape.Rank, nameof(axis));
            return shape.GetLengthUnchecked(axis);
        }
    }

    extension(Shape<Shape1D> shape)
    {
        public int RowCount => shape.Length;
        public int ColumnCount => shape.Inner.Length;
    }

    extension(Shape<Shape<Shape1D>> shape)
    {
        public int RowCount => shape.Length;
        public int ColumnCount => shape.Inner.Length;
        public int LayerCount => shape.Inner.Inner.Length;
    }
}

// public readonly struct Scalar : IShape<Scalar>
// {
//     public static int Rank => 0;
//     public int ElementCount => 1;
//     int IShape<Scalar>.GetLengthUnchecked(int axis) => 1;
//     public void CopyLengthsTo(Span<int> destination) { }
// }

public readonly struct Shape1D : IShape<Shape1D>
{
    public readonly int Length;
    public static int Rank => 1;
    public int ElementCount => Length;

    public Shape1D(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        Length = length;
    }

    int IShape<Shape1D>.GetLengthUnchecked(int axis) => Length;
    public int FlatIndex(ReadOnlySpan<int> indices)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)indices[0], (uint)Length);
        return indices[0];
    }

    public void CopyLengthsTo(Span<int> destination)
    {
        destination[0] = Length;
    }

    public bool Equals(Shape1D other) => Length == other.Length;
    public override bool Equals(object? obj) => obj is Shape1D dim && Equals(dim);
    public override int GetHashCode() => Length.GetHashCode();
    public static bool operator ==(Shape1D left, Shape1D right) => left.Equals(right);
    public static bool operator !=(Shape1D left, Shape1D right) => !(left == right);
}

public readonly struct Shape<TInner> : IShape<Shape<TInner>> where TInner : struct, IShape<TInner>
{
    public readonly int Length;
    public readonly TInner Inner;
    public static int Rank => TInner.Rank + 1;
    public int ElementCount => Length * Inner.ElementCount;

    public Shape(int length, TInner inner)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        _ = checked(length * inner.ElementCount); // throws OverflowException for shapes with more than int.MaxValue elements
        Length = length;
        Inner = inner;
    }

    int IShape<Shape<TInner>>.GetLengthUnchecked(int axis) => axis == 0 ? Length : Inner.GetLengthUnchecked(axis - 1);

    public int FlatIndex(ReadOnlySpan<int> indices)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)indices[0], (uint)Length);
        return indices[0] * Inner.ElementCount + Inner.FlatIndex(indices[1..]);
    }

    public void CopyLengthsTo(Span<int> destination)
    {
        destination[0] = Length;
        Inner.CopyLengthsTo(destination[1..]);
    }

    public bool Equals(Shape<TInner> other) => Length == other.Length && Inner.Equals(other.Inner);

    public override bool Equals(object? obj) => obj is Shape<TInner> dim && Equals(dim);
    public override int GetHashCode() => HashCode.Combine(Length, Inner);
    public static bool operator ==(Shape<TInner> left, Shape<TInner> right) => left.Equals(right);
    public static bool operator !=(Shape<TInner> left, Shape<TInner> right) => !(left == right);
}