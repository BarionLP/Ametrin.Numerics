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
        public void TransposeLeftMatrixMultiplyAdd(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, right.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.ColumnCount, destination.Shape.ColumnCount);

            unsafe
            {
                var dataSize = (nuint)Vector<T>.Count;

                for (var innerIndex = 0; innerIndex < left.Shape.RowCount; innerIndex++)
                {
                    // iteration over columns which become rows through the transpose
                    var leftColumn = left[innerIndex].AsSpan();
                    var rightRow = right[innerIndex].AsSpan();
                    ref var leftColumnRef = ref MemoryMarshal.GetReference(leftColumn);
                    ref var rightRowRef = ref MemoryMarshal.GetReference(rightRow);
                    for (var leftRowIndex = 0; leftRowIndex < leftColumn.Length; leftRowIndex++)
                    {
                        var leftValueScalar = Unsafe.Add(ref leftColumnRef, leftRowIndex);
                        var leftValue = new Vector<T>(leftValueScalar);
                        ref var destinationRowRef = ref MemoryMarshal.GetReference(destination[leftRowIndex].AsSpan());

                        nuint rightColumnIndex = 0;

                        for (; rightColumnIndex + dataSize <= (nuint)rightRow.Length; rightColumnIndex += dataSize)
                        {
                            var rightVec = SimdHelper.LoadUnsafe(ref rightRowRef, rightColumnIndex);
                            var destinationVec = SimdHelper.LoadUnsafe(ref destinationRowRef, rightColumnIndex);
                            var result = (leftValue * rightVec) + destinationVec;

                            SimdHelper.StoreUnsafe(result, ref destinationRowRef, rightColumnIndex);
                        }

                        for (; rightColumnIndex < (nuint)rightRow.Length; rightColumnIndex++)
                        {
                            ref var d = ref Unsafe.Add(ref destinationRowRef, rightColumnIndex);
                            d += leftValueScalar * Unsafe.Add(ref rightRowRef, rightColumnIndex);
                        }
                    }
                }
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
                if (Vector<T>.IsSupported)
                {
                    left.MatrixMultiplyAddFast(right, destination);
                    return;
                }

                var rowCount = (nuint)destination.Shape.RowCount;
                var columnCount = (nuint)destination.Shape.ColumnCount;
                var innerCount = (nuint)left.Shape.ColumnCount;

                ref var rightRef = ref MemoryMarshal.GetReference(right.AsSpan());
                ref var leftRef = ref MemoryMarshal.GetReference(left.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var destinationRowRef = ref Unsafe.Add(ref destinationRef, row * columnCount);
                    for (nuint k = 0; k < innerCount; k++)
                    {
                        var l = Unsafe.Add(ref leftRef, row * innerCount + k);
                        ref var rightRowRef = ref Unsafe.Add(ref rightRef, k * columnCount);
                        for (nuint column = 0; column < columnCount; column++)
                        {
                            Unsafe.Add(ref destinationRowRef, column) += l * Unsafe.Add(ref rightRowRef, column);
                        }
                    }
                }
            }
        }

        /// <remarks>Does not check dimensions and requires <see cref="Vector{T}.IsSupported"/>.</remarks>
        [SkipLocalsInit]
        private unsafe void MatrixMultiplyAddFast(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            unsafe
            {
                var dataSize = (nuint)Vector<T>.Count;
                var blockColumns = dataSize * 2;
                const nuint blockRows = 6;
                const nuint blockInner = 256; // keeps the packed strip within half of a 32 KB L1 cache
                var rowCount = (nuint)destination.Shape.RowCount;
                var columnCount = (nuint)destination.Shape.ColumnCount;
                var innerCount = (nuint)left.Shape.ColumnCount;

                ref var rightRef = ref MemoryMarshal.GetReference(right.AsSpan());
                ref var leftRef = ref MemoryMarshal.GetReference(left.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

                // stackalloc only guarantees 16 byte alignment, vector loads crossing cache lines cost about 7 %
                const int alignment = 64;
                Span<byte> packedBytes = stackalloc byte[(int)(blockInner * blockColumns) * sizeof(T) + alignment];
                var misalignment = (int)((nuint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(packedBytes)) % alignment);
                ref var packedRightRef = ref Unsafe.As<byte, T>(ref packedBytes[alignment - misalignment]);

                // destination[i, j] += sum over k of left[i, k] * right[k, j]
                for (nuint blockStart = 0; blockStart < innerCount; blockStart += blockInner)
                {
                    var blockInnerCount = nuint.Min(blockInner, innerCount - blockStart);

                    nuint column = 0;
                    for (; column + blockColumns <= columnCount; column += blockColumns)
                    {
                        for (nuint k = 0; k < blockInnerCount; k++)
                        {
                            ref var rightRowRef = ref Unsafe.Add(ref rightRef, (blockStart + k) * columnCount + column);
                            ref var packedRowRef = ref Unsafe.Add(ref packedRightRef, k * blockColumns);
                            SimdHelper.StoreUnsafe(SimdHelper.LoadUnsafe(ref rightRowRef), ref packedRowRef);
                            SimdHelper.StoreUnsafe(SimdHelper.LoadUnsafe(ref rightRowRef, dataSize), ref packedRowRef, dataSize);
                        }

                        nuint row = 0;
                        for (; row + blockRows <= rowCount; row += blockRows)
                        {
                            KernelHelpers.MultiplyAddTile6Unsafe(ref Unsafe.Add(ref leftRef, row * innerCount + blockStart), innerCount, ref packedRightRef, blockInnerCount, ref Unsafe.Add(ref destinationRef, row * columnCount + column), columnCount);
                        }

                        for (; row < rowCount; row++)
                        {
                            KernelHelpers.MultiplyAddTile1Unsafe(ref Unsafe.Add(ref leftRef, row * innerCount + blockStart), ref packedRightRef, blockInnerCount, ref Unsafe.Add(ref destinationRef, row * columnCount + column));
                        }
                    }
                }

                for (var column = columnCount - columnCount % blockColumns; column < columnCount; column++)
                {
                    nuint row = 0;
                    for (; row < rowCount; row++)
                    {
                        var d = T.Zero;

                        for (nuint innerIndex = 0; innerIndex < innerCount; innerIndex++)
                        {
                            var l = Unsafe.Add(ref leftRef, row * innerCount + innerIndex);
                            var r = Unsafe.Add(ref rightRef, innerIndex * columnCount + column);

                            d += l * r;
                        }

                        Unsafe.Add(ref destinationRef, row * columnCount + column) += d;
                    }
                }
            }
        }
    }


    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> left)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IMultiplicativeIdentity<T, T>, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>
    {
        public void TransposeRightMatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, right.Shape.ColumnCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.RowCount, destination.Shape.ColumnCount);
            unsafe
            {
                var columnCount = (nuint)left.Shape.ColumnCount;

                for (var leftRowIndex = 0; leftRowIndex < left.Shape.RowCount; leftRowIndex++)
                {
                    ref var leftRow = ref MemoryMarshal.GetReference(left[leftRowIndex].AsSpan());
                    // iteration over rows which become columns through the transpose
                    for (var rightColumnIndex = 0; rightColumnIndex < right.Shape.RowCount; rightColumnIndex++)
                    {
                        ref var rightColumn = ref MemoryMarshal.GetReference(right[rightColumnIndex].AsSpan());
                        destination[leftRowIndex, rightColumnIndex] = KernelHelpers.DotUnsafe(ref leftRow, ref rightColumn, columnCount);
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
