namespace Ametrin.Numerics;

public readonly struct TensorOld(int rowCount, int columnCount, int layerCount, Vector storage) : ITensorLike<TensorOld>
{
    public ref Weight this[int row, int column, int layer] => ref Storage[GetFlatIndex(row, column, layer)];
    public ref Weight this[nuint flatIndex] => ref Storage[flatIndex];

    public int RowCount { get; } = rowCount;
    public int ColumnCount { get; } = columnCount;
    public int LayerCount { get; } = layerCount;

    public int FlatCount => Storage.Count;

    public Vector Storage { get; } = storage;

    public Span<Weight> AsSpan() => Storage.AsSpan();

    internal int GetFlatIndex(int row, int column, int layer)
    {
#if DEBUG
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, RowCount);
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(column, ColumnCount);
        ArgumentOutOfRangeException.ThrowIfNegative(column);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, LayerCount);
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
#endif

        return layer * RowCount * ColumnCount + row * ColumnCount + column;
    }

    public static TensorOld Empty { get; }
    public static TensorOld CreateCube(int size) => Create(size, size, size);
    public static TensorOld CubeOf(int size, ArrayHandle handle) => Of(size, size, size, handle);
    public static TensorOld Create(int rowCount, int columnCount, int layerCount) => new(rowCount, columnCount, layerCount, Vector.Create(rowCount * columnCount * layerCount));
    public static TensorOld Of(int rowCount, int columnCount, int layerCount, Weight[] storage) => Of(rowCount, columnCount, layerCount, Vector.Of(storage));
    public static TensorOld Of(int rowCount, int columnCount, int layerCount, ArrayHandle handle) => Of(rowCount, columnCount, layerCount, Vector.Of(rowCount * columnCount * layerCount, handle));
    public static TensorOld Of(int rowCount, int columnCount, int layerCount, Vector storage)
    {
        if (storage.Count != rowCount * columnCount * layerCount)
        {
            throw new ArgumentException("storage size does not match specified dimensions");
        }

        return new(rowCount, columnCount, layerCount, storage);
    }

    public static TensorOld OfSize(TensorOld template) => Create(template.RowCount, template.ColumnCount, template.LayerCount);
    public static TensorOld OfSize(TensorOld template, ArrayHandle handle) => Of(template.RowCount, template.ColumnCount, template.LayerCount, handle);

    public static bool HaveSameSize(TensorOld a, TensorOld b) => a.RowCount == b.RowCount && a.ColumnCount == b.ColumnCount && a.LayerCount == b.LayerCount;
}

[NumericsHelper<TensorOld>]
public static partial class OldTensorHelper
{
    public static Weight MaxMagnitude(this TensorOld vector) => TensorPrimitives.MaxMagnitude(vector.AsSpan());

    [GenerateVariants]
    public static void MapTo(this TensorOld tensor, Func<Weight, Weight> map, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(tensor, destination);
        SpanOperations.MapTo(tensor.AsSpan(), destination.AsSpan(), map);
    }
    public static TensorOld Map(this (TensorOld a, TensorOld b) tensors, Func<Weight, Weight, Weight> map)
    {
        var destination = TensorOld.OfSize(tensors.a);
        SpanOperations.MapTo(tensors.a.AsSpan(), tensors.b.AsSpan(), destination.AsSpan(), map);
        return destination;
    }
    public static void MapToFirst(this (TensorOld a, TensorOld b) tensors, Func<Weight, Weight, Weight> map)
        => SpanOperations.MapTo(tensors.a.AsSpan(), tensors.b.AsSpan(), tensors.a.AsSpan(), map);

    [GenerateVariants]
    public static void AddTo(this TensorOld left, TensorOld right, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(left, right, destination);
        TensorPrimitives.Add(left.AsSpan(), right.AsSpan(), destination.AsSpan());
    }

    [GenerateVariants]
    public static void PointwiseMultiplyTo(this TensorOld left, TensorOld right, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(left, right, destination);
        TensorPrimitives.Multiply(left.AsSpan(), right.AsSpan(), destination.AsSpan());
    }

    [GenerateVariants]
    public static void SubtractTo(this TensorOld left, TensorOld right, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(left, right, destination);
        TensorPrimitives.Subtract(left.AsSpan(), right.AsSpan(), destination.AsSpan());
    }


    [GenerateVariants]
    public static void MultiplyTo(this TensorOld vector, Weight factor, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(vector, destination);
        TensorPrimitives.Multiply(vector.AsSpan(), factor, destination.AsSpan());
    }

    [GenerateVariants]
    public static void DivideTo(this TensorOld vector, Weight divisor, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(vector, destination);
        TensorPrimitives.Divide(vector.AsSpan(), divisor, destination.AsSpan());
    }

    public static Matrix LayerRef(this TensorOld tensor, int layer) => Matrix.Of(tensor.RowCount, tensor.ColumnCount, tensor.Storage.Slice(layer * tensor.RowCount * tensor.ColumnCount, tensor.RowCount * tensor.ColumnCount));

    public static TensorOld CreateCopy(this TensorOld tensor)
    {
        var copy = TensorOld.Create(tensor.RowCount, tensor.ColumnCount, tensor.LayerCount);
        tensor.CopyTo(copy);
        return copy;
    }

    public static void CopyTo(this TensorOld tensor, TensorOld destination)
    {
        NumericsDebug.AssertSameDimensions(tensor, destination);
        tensor.AsSpan().CopyTo(destination.AsSpan());
    }

    public static void Fill(this TensorOld tensor, Weight value) => tensor.AsSpan().Fill(value);
    public static void ResetZero(this TensorOld tensor) => tensor.AsSpan().Clear();
}