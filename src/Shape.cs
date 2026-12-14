namespace Ametrin.Numerics;

public interface IShape<TSelf> : IEquatable<TSelf> where TSelf : struct, IShape<TSelf>
{
    static abstract int Rank { get; }
    int ElementCount { get; }
    internal int GetLengthUnchecked(int axis);
    internal int FlatIndexUnchecked(ReadOnlySpan<int> indices);
    void CopyLengthsTo(Span<int> destination);
}

public static class Shape
{
    public static Dim Of(int d0) => new(d0);
    public static Dim<Dim> Of(int d0, int d1) => new(d0, Of(d1));
    public static Dim<Dim<Dim>> Of(int d0, int d1, int d2) => new(d0, Of(d1, d2));
    public static Dim<TShape> Prepend<TShape>(int length, TShape shape) where TShape : struct, IShape<TShape> => new(length, shape);

    extension<TShape>(TShape shape) where TShape : struct, IShape<TShape>
    {
        public int GetLength(int axis)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)axis, (uint)TShape.Rank, nameof(axis));
            return shape.GetLengthUnchecked(axis);
        }
    }
}

// public readonly struct Scalar : IShape<Scalar>
// {
//     public static int Rank => 0;
//     public int ElementCount => 1;
//     int IShape<Scalar>.GetLengthUnchecked(int axis) => 1;
//     public void CopyLengthsTo(Span<int> destination) { }
// }

public readonly struct Dim : IShape<Dim>
{
    public readonly int Length;
    public static int Rank => 1;
    public int ElementCount => Length;

    public Dim(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        Length = length;
    }

    int IShape<Dim>.GetLengthUnchecked(int axis) => Length;
    int IShape<Dim>.FlatIndexUnchecked(ReadOnlySpan<int> indices)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)indices[0], (uint)Length);
        return indices[0];
    }

    public void CopyLengthsTo(Span<int> destination)
    {
        destination[0] = Length;
    }

    public bool Equals(Dim other) => Length == other.Length;
    public override bool Equals(object? obj) => obj is Dim dim && Equals(dim);
    public override int GetHashCode() => Length.GetHashCode();
    public static bool operator ==(Dim left, Dim right) => left.Equals(right);
    public static bool operator !=(Dim left, Dim right) => !(left == right);
}

public readonly struct Dim<TInner> : IShape<Dim<TInner>> where TInner : struct, IShape<TInner>
{
    public readonly int Length;
    public readonly TInner Inner;
    public static int Rank => TInner.Rank + 1;
    public int ElementCount => Length * Inner.ElementCount;

    public Dim(int length, TInner inner)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        _ = checked(length * inner.ElementCount); // throws OverflowException for shapes with more than int.MaxValue elements
        Length = length;
        Inner = inner;
    }

    int IShape<Dim<TInner>>.GetLengthUnchecked(int axis) => axis == 0 ? Length : Inner.GetLengthUnchecked(axis - 1);

    int IShape<Dim<TInner>>.FlatIndexUnchecked(ReadOnlySpan<int> indices)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)indices[0], (uint)Length);
        return indices[0] * Inner.ElementCount + Inner.FlatIndexUnchecked(indices[1..]);
    }

    public void CopyLengthsTo(Span<int> destination)
    {
        destination[0] = Length;
        Inner.CopyLengthsTo(destination[1..]);
    }

    public bool Equals(Dim<TInner> other) => Length == other.Length && Inner.Equals(other.Inner);

    public override bool Equals(object? obj) => obj is Dim<TInner> dim && Equals(dim);
    public override int GetHashCode() => HashCode.Combine(Length, Inner);
    public static bool operator ==(Dim<TInner> left, Dim<TInner> right) => left.Equals(right);
    public static bool operator !=(Dim<TInner> left, Dim<TInner> right) => !(left == right);
}