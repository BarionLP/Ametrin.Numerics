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

                var dataSize = (nuint)Vector<T>.Count;
                var rowCount = (nuint)matrix.Shape.RowCount;
                var columnCount = (nuint)matrix.Shape.ColumnCount;

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var matrixRowRef = ref Unsafe.Add(ref matrixRef, row * columnCount);
                    nuint column = 0;
                    var aggregator = Vector<T>.Zero;
                    for (; column + dataSize <= columnCount; column += dataSize)
                    {
                        var matrixVec = SimdVectorHelper.LoadUnsafe(ref matrixRowRef, column);
                        var vectorVec = SimdVectorHelper.LoadUnsafe(ref vectorRef, column);
                        aggregator += matrixVec * vectorVec;
                    }

                    ref var sum = ref Unsafe.Add(ref destinationRef, row);
                    sum = SimdVectorHelper.Sum(aggregator);

                    for (; column < columnCount; column++)
                    {
                        sum += Unsafe.Add(ref matrixRowRef, column) * Unsafe.Add(ref vectorRef, column);
                    }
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

                var dataSize = (nuint)Vector<T>.Count;
                var rowCount = (nuint)matrix.Shape.RowCount;
                var columnCount = (nuint)matrix.Shape.ColumnCount;

                for (nuint row = 0; row < rowCount; row++)
                {
                    ref var matrixRowRef = ref Unsafe.Add(ref matrixRef, row * columnCount);
                    nuint column = 0;
                    var aggregator = Vector<T>.Zero;
                    for (; column + dataSize <= columnCount; column += dataSize)
                    {
                        var matrixVec = SimdVectorHelper.LoadUnsafe(ref matrixRowRef, column);
                        var vectorVec = SimdVectorHelper.LoadUnsafe(ref vectorRef, column);
                        aggregator += matrixVec * vectorVec;
                    }

                    ref var sum = ref Unsafe.Add(ref destinationRef, row);
                    sum += SimdVectorHelper.Sum(aggregator);

                    for (; column < columnCount; column++)
                    {
                        sum += Unsafe.Add(ref matrixRowRef, column) * Unsafe.Add(ref vectorRef, column);
                    }
                }
            }
        }

        public void VectorMultiplyTransposed(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            // M^T*v is numerically equivalent to v*M
            // M^T*v produces a column vector
            // v*M   produces a row vector
            vector.Multiply(matrix, destination);
        }

        public void VectorMultiplyTransposedAdd(ReadOnlyTensor<T, Shape1D> vector, Tensor<T, Shape1D> destination)
        {
            vector.MultiplyAdd(matrix, destination);
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> left)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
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
                            var rightVec = SimdVectorHelper.LoadUnsafe(ref rightRowRef, rightColumnIndex);
                            var destinationVec = SimdVectorHelper.LoadUnsafe(ref destinationRowRef, rightColumnIndex);
                            var result = (leftValue * rightVec) + destinationVec;

                            SimdVectorHelper.StoreUnsafe(result, ref destinationRowRef, rightColumnIndex);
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
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, right.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.ColumnCount, destination.Shape.ColumnCount);

            unsafe
            {
                destination.AsSpan().Clear();

                var dataSize = (nuint)Vector<T>.Count;

                for (var leftRowIndex = 0; leftRowIndex < left.Shape.RowCount; leftRowIndex++)
                {
                    var leftRow = left[leftRowIndex].AsSpan();
                    ref var leftRowRef = ref MemoryMarshal.GetReference(leftRow);
                    ref var destinationRowRef = ref MemoryMarshal.GetReference(destination[leftRowIndex].AsSpan());
                    for (var innerIndex = 0; innerIndex < leftRow.Length; innerIndex++)
                    {
                        var rightRow = right[innerIndex].AsSpan();
                        ref var rightRowRef = ref MemoryMarshal.GetReference(rightRow);
                        var leftValueScalar = Unsafe.Add(ref leftRowRef, innerIndex);
                        var leftValue = new Vector<T>(leftValueScalar);

                        nuint rightColumnIndex = 0;

                        for (; rightColumnIndex + dataSize <= (nuint)rightRow.Length; rightColumnIndex += dataSize)
                        {
                            var rightVec = SimdVectorHelper.LoadUnsafe(ref rightRowRef, rightColumnIndex);
                            var destinationVec = SimdVectorHelper.LoadUnsafe(ref destinationRowRef, rightColumnIndex);
                            var result = (leftValue * rightVec) + destinationVec;

                            SimdVectorHelper.StoreUnsafe(result, ref destinationRowRef, rightColumnIndex);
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
    }


    extension<T>(ReadOnlyTensor<T, Shape<Shape1D>> left)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IMultiplicativeIdentity<T, T>, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>
    {
        public void TransposeRightMatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.ColumnCount, right.Shape.ColumnCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(left.Shape.RowCount, destination.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(right.Shape.RowCount, destination.Shape.ColumnCount);

            for (var leftRowIndex = 0; leftRowIndex < left.Shape.RowCount; leftRowIndex++)
            {
                var leftRow = left[leftRowIndex].AsSpan();
                // iteration over rows which become columns through the transpose
                for (var rightColumnIndex = 0; rightColumnIndex < right.Shape.RowCount; rightColumnIndex++)
                {
                    var rightColumn = right[rightColumnIndex].AsSpan();
                    destination[leftRowIndex, rightColumnIndex] = TensorPrimitives.Dot(leftRow, rightColumn);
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
