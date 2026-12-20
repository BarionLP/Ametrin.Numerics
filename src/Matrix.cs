using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public static partial class MatrixExtensions
{
    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> matrix)
        where T : unmanaged
    {
        public ref readonly T this[int row, int column]
        {
            get
            {
                var columns = matrix.Shape.ColumnCount;
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)column, (uint)columns, nameof(column));
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)row, (uint)matrix.Shape.Length, nameof(row));
                return ref matrix.AsSpan()[row * columns + column];
            }
        }

        public ReadOnlyTensor<T, Shape1D> this[Index row] => matrix[row.GetOffset(matrix.Shape.RowCount)];
        public ReadOnlyTensor<T, Shape1D> this[int row]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)row, (uint)matrix.Shape.RowCount, nameof(row));
                return new ReadOnlyTensor<T, Shape1D>(matrix.arena, matrix.handle, matrix.offset + row * matrix.Shape.ColumnCount, matrix.Shape.Inner);
            }
        }

        public ReadOnlyTensor<T, Shape1D> Flatten() => new(matrix.arena, matrix.handle, matrix.offset, new Shape1D(matrix.Shape.ElementCount));
    }

    extension<T>(Tensor<T, Shape<Shape1D>> matrix)
        where T : unmanaged
    {
        public ref T this[int row, int column]
        {
            get
            {
                var columns = matrix.Shape.Inner.Length;
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)column, (uint)columns, nameof(column));
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)row, (uint)matrix.Shape.Length, nameof(row));
                return ref matrix.AsSpan()[row * columns + column];
            }
        }

        public Tensor<T, Shape1D> this[Index row] => matrix[row.GetOffset(matrix.Shape.RowCount)];
        public Tensor<T, Shape1D> this[int row]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)row, (uint)matrix.Shape.RowCount, nameof(row));
                return new Tensor<T, Shape1D>(matrix.arena, matrix.handle, matrix.offset + row * matrix.Shape.ColumnCount, matrix.Shape.Inner);
            }
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> matrix)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        public void VectorMultiply(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(vector.Shape.Length, matrix.Shape.ColumnCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(destination.Shape.Length, matrix.Shape.RowCount);

            unsafe
            {
                ref var matrixRef = ref MemoryMarshal.GetReference(matrix.AsSpan());
                ref var vectorRef = ref MemoryMarshal.GetReference(vector.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                var rowCount = (nuint)matrix.Shape.RowCount;
                var columnCount = (nuint)matrix.Shape.ColumnCount;

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var matrixRowRef = ref Unsafe.Add(ref matrixRef, row * columnCount);

                    Unsafe.Add(ref destinationRef, row) = KernelHelpers.DotUnsafe(ref matrixRowRef, ref vectorRef, columnCount);
                }
            }
        }

        public void VectorMultiplyAdd(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(vector.Shape.Length, matrix.Shape.ColumnCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(destination.Shape.Length, matrix.Shape.RowCount);

            unsafe
            {
                ref var matrixRef = ref MemoryMarshal.GetReference(matrix.AsSpan());
                ref var vectorRef = ref MemoryMarshal.GetReference(vector.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                var rowCount = (nuint)matrix.Shape.RowCount;
                var columnCount = (nuint)matrix.Shape.ColumnCount;

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var matrixRowRef = ref Unsafe.Add(ref matrixRef, row * columnCount);
                    Unsafe.Add(ref destinationRef, row) += KernelHelpers.DotUnsafe(ref matrixRowRef, ref vectorRef, columnCount);
                }
            }
        }

        public void VectorMultiplyTransposed(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            // M^T*v is numerically equivalent to v*M
            // M^T*v produces a column vector
            // v*M   produces a row vector
            vector.MatrixMultiply(matrix, destination);
        }

        public void VectorMultiplyTransposedAdd(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            vector.MatrixMultiplyAdd(matrix, destination);
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> left)
        where T : unmanaged, INumberBase<T>, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        public void TransposeLeftMatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            destination.AsSpan().Clear();
            left.TransposeLeftMatrixMultiplyAdd(right, destination);
        }

        public void TransposeLeftMatrixMultiplyAdd(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, right.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.ColumnCount, destination.Shape.ColumnCount);

            unsafe
            {
                left.MatrixMultiplyAddUnsafe(right, destination, innerCount: (nuint)left.Shape.RowCount, leftRowStride: 1, leftInnerStride: (nuint)left.Shape.ColumnCount, rightInnerStride: (nuint)right.Shape.ColumnCount, rightColumnStride: 1);
            }
        }

        public void TransposeRightMatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            destination.AsSpan().Clear();
            left.TransposeRightMatrixMultiplyAdd(right, destination);
        }
        
        public void TransposeRightMatrixMultiplyAdd(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, right.Shape.ColumnCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.RowCount, destination.Shape.ColumnCount);

            unsafe
            {
                var innerCount = (nuint)left.Shape.ColumnCount;
                left.MatrixMultiplyAddUnsafe(right, destination, innerCount, leftRowStride: innerCount, leftInnerStride: 1, rightInnerStride: 1, rightColumnStride: innerCount);
            }
        }

        public void MatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            destination.AsSpan().Clear();
            left.MatrixMultiplyAdd(right, destination);
        }

        public void MatrixMultiplyAdd(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, right.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.ColumnCount, destination.Shape.ColumnCount);

            unsafe
            {
                var innerCount = (nuint)left.Shape.ColumnCount;
                left.MatrixMultiplyAddUnsafe(right, destination, innerCount, leftRowStride: innerCount, leftInnerStride: 1, rightInnerStride: (nuint)right.Shape.ColumnCount, rightColumnStride: 1);
            }
        }

        /// <summary>The strides are the distances between two neighboring elements along a dimension, swapping the two strides of a matrix transposes it.</summary>
        /// <remarks>Does not check dimensions.</remarks>
        private unsafe void MatrixMultiplyAddUnsafe(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination, nuint innerCount, nuint leftRowStride, nuint leftInnerStride, nuint rightInnerStride, nuint rightColumnStride)
        {
            unsafe
            {
                if (Vector<T>.IsSupported)
                {
                    left.MatrixMultiplyAddFast(right, destination, innerCount, leftRowStride, leftInnerStride, rightInnerStride, rightColumnStride);
                    return;
                }

                var rowCount = (nuint)destination.Shape.RowCount;
                var columnCount = (nuint)destination.Shape.ColumnCount;

                ref var rightRef = ref MemoryMarshal.GetReference(right.AsSpan());
                ref var leftRef = ref MemoryMarshal.GetReference(left.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var destinationRowRef = ref Unsafe.Add(ref destinationRef, row * columnCount);
                    for (nuint k = 0; k < innerCount; k++)
                    {
                        var l = Unsafe.Add(ref leftRef, row * leftRowStride + k * leftInnerStride);
                        ref var rightRowRef = ref Unsafe.Add(ref rightRef, k * rightInnerStride);
                        for (nuint column = 0; column < columnCount; column++)
                        {
                            Unsafe.Add(ref destinationRowRef, column) += l * Unsafe.Add(ref rightRowRef, column * rightColumnStride);
                        }
                    }
                }
            }
        }

        /// <remarks>Does not check dimensions and requires <see cref="Vector{T}.IsSupported"/>.</remarks>
        [SkipLocalsInit]
        private unsafe void MatrixMultiplyAddFast(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination, nuint innerCount, nuint leftRowStride, nuint leftInnerStride, nuint rightInnerStride, nuint rightColumnStride)
        {
            unsafe
            {
                var dataSize = (nuint)Vector<T>.Count;
                var blockColumns = dataSize * 2;
                const nuint blockRows = 6;
                const nuint blockInner = 256; // keeps the packed strip within half of a 32 KB L1 cache
                var rowCount = (nuint)destination.Shape.RowCount;
                var columnCount = (nuint)destination.Shape.ColumnCount;

                ref var rightRef = ref MemoryMarshal.GetReference(right.AsSpan());
                ref var leftRef = ref MemoryMarshal.GetReference(left.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                // stackalloc only guarantees 16 byte alignment, vector loads crossing cache lines cost about 7 %
                const int alignment = 64;
                Span<byte> buffer = stackalloc byte[(int)((blockInner + blockRows) * blockColumns) * sizeof(T) + alignment];
                var misalignment = (int)((nuint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(buffer)) % alignment);
                ref var packedRightRef = ref Unsafe.As<byte, T>(ref buffer[alignment - misalignment]);

                // leftover columns are padded with zeros to a full tile, which is calculated here before its used columns are added to the destination
                ref var paddedTileRef = ref Unsafe.Add(ref packedRightRef, blockInner * blockColumns);
                var paddedTile = MemoryMarshal.CreateSpan(ref paddedTileRef, (int)(blockRows * blockColumns));

                // destination[i, j] += sum over k of left[i, k] * right[k, j]
                for (nuint blockStart = 0; blockStart < innerCount; blockStart += blockInner)
                {
                    var blockInnerCount = nuint.Min(blockInner, innerCount - blockStart);
                    ref var leftBlockRef = ref Unsafe.Add(ref leftRef, blockStart * leftInnerStride);

                    for (nuint column = 0; column < columnCount; column += blockColumns)
                    {
                        var tileColumns = nuint.Min(blockColumns, columnCount - column);
                        var isPadded = tileColumns < blockColumns;

                        ref var rightBlockRef = ref Unsafe.Add(ref rightRef, blockStart * rightInnerStride + column * rightColumnStride);

                        if (isPadded || rightColumnStride != 1)
                        {
                            if (isPadded)
                            {
                                MemoryMarshal.CreateSpan(ref packedRightRef, (int)(blockInnerCount * blockColumns)).Clear();
                            }
                            KernelHelpers.PackUnsafe(ref rightBlockRef, rightInnerStride, rightColumnStride, blockInnerCount, tileColumns, ref packedRightRef, blockColumns);
                        }
                        else
                        {
                            for (nuint k = 0; k < blockInnerCount; k++)
                            {
                                ref var rightRowRef = ref Unsafe.Add(ref rightBlockRef, k * rightInnerStride);
                                ref var packedRowRef = ref Unsafe.Add(ref packedRightRef, k * blockColumns);
                                SimdHelper.StoreUnsafe(SimdHelper.LoadUnsafe(ref rightRowRef), ref packedRowRef);
                                SimdHelper.StoreUnsafe(SimdHelper.LoadUnsafe(ref rightRowRef, dataSize), ref packedRowRef, dataSize);
                            }
                        }

                        nuint tileRows;
                        for (nuint row = 0; row < rowCount; row += tileRows)
                        {
                            tileRows = row + blockRows <= rowCount ? blockRows : 1;
                            ref var leftTileRef = ref Unsafe.Add(ref leftBlockRef, row * leftRowStride);
                            ref var destinationTileRef = ref Unsafe.Add(ref destinationRef, row * columnCount + column);
                            ref var tileRef = ref isPadded ? ref paddedTileRef : ref destinationTileRef;

                            if (isPadded)
                            {
                                paddedTile.Clear();
                            }

                            if (tileRows == blockRows)
                            {
                                KernelHelpers.MultiplyAddTile6Unsafe(ref leftTileRef, leftRowStride, leftInnerStride, ref packedRightRef, blockInnerCount, ref tileRef, isPadded ? blockColumns : columnCount);
                            }
                            else
                            {
                                KernelHelpers.MultiplyAddTile1Unsafe(ref leftTileRef, leftInnerStride, ref packedRightRef, blockInnerCount, ref tileRef);
                            }

                            if (isPadded)
                            {
                                for (nuint i = 0; i < tileRows; i++)
                                {
                                    for (nuint j = 0; j < tileColumns; j++)
                                    {
                                        Unsafe.Add(ref destinationTileRef, i * columnCount + j) += Unsafe.Add(ref paddedTileRef, i * blockColumns + j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // public static void MultiplyRowwiseTo(this Matrix left, Matrix right, Matrix destination)
    // {
    //     Debug.Assert(left.RowCount == destination.RowCount);

    //     for (int rowIndex = 0; rowIndex < left.RowCount; rowIndex++)
    //     {
    //         var row = left.RowRef(rowIndex);
    //         var destinationRow = destination.RowRef(rowIndex);
    //         right.MultiplyTo(row, destinationRow);
    //     }
    // }
}
