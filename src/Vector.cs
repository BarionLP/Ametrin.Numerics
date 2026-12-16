using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public static partial class VectorExtensions
{
    extension<T>(Tensor<T, Shape1D> vector)
        where T : unmanaged
    {
        public ref T this[int index] => ref vector.AsSpan()[index];
        public Tensor<T, Shape1D> this[Range range]
        {
            get
            {
                var (offset, length) = range.GetOffsetAndLength(vector.Shape.Length);
                return new (vector.arena, vector.handle, offset, Shape.Of(length));
            }
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> vector)
        where T : unmanaged
    {
        public ref readonly T this[int index] => ref vector.AsSpan()[index];

        public ReadOnlyTensor<T, Shape<Shape1D>> ToMatrix(Shape<Shape1D> shape)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(shape.ElementCount, vector.Shape.Length);
            return new(vector.arena, vector.handle, vector.offset, shape);
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> vector)
        where T : unmanaged, INumber<T>
    {
        public int IndexOfMax() => TensorPrimitives.IndexOfMax(vector.AsSpan());
        public int IndexOfMin() => TensorPrimitives.IndexOfMin(vector.AsSpan());
        public int IndexOfMaxAbsolute() => TensorPrimitives.IndexOfMaxMagnitude(vector.AsSpan());
        public int IndexOfMinAbsolute() => TensorPrimitives.IndexOfMinMagnitude(vector.AsSpan());
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> left)
        where T : unmanaged, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>, IMultiplyOperators<T, T, T>, IMultiplicativeIdentity<T, T>
    {
        public T Dot(ReadOnlyTensor<T, Shape1D> right)
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape);

            unsafe
            {
                return KernelHelpers.DotUnsafe(ref MemoryMarshal.GetReference(left.AsSpan()), ref MemoryMarshal.GetReference(right.AsSpan()), (nuint)left.Shape.Length);
            }
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> vector)
        where T : unmanaged, IRootFunctions<T>
    {
        public T Magnitude() => T.Sqrt(TensorPrimitives.SumOfSquares(vector.AsSpan()));
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> vector)
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, IFloatingPointIeee754<T>
    {
        public void SoftMax(Tensor<T, Shape1D> destination)
        {
            NumericsDebug.RequireSameShape(vector.Shape, destination.Shape);

            var max = vector.Max();
            vector.Subtract(max, destination);
            destination.Exp(destination);
            var sum = destination.Sum();
            destination.Multiply(T.One / sum, destination);

            // still minimally slower because it actually divides instead of multiply by 1/sum (.NET 10)
            // TensorPrimitives.SoftMax(destination.AsSpan(), destination.AsSpan());
            NumericsDebug.AssertValidNumbers(destination.AsSpan());
        }
    }

    extension<T>(ReadOnlyTensor<T, Shape1D> vector)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        public void MatrixMultiply(ReadOnlyTensor<T, Shape<Shape1D>> matrix, Tensor<T, Shape1D> destination)
        {
            destination.AsSpan().Clear(); // Multiply needs to accumulate into destination
            vector.MatrixMultiplyAdd(matrix, destination);
        }

        public void MatrixMultiplyAdd(ReadOnlyTensor<T, Shape<Shape1D>> matrix, Tensor<T, Shape1D> destination)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(vector.Shape.Length, matrix.Shape.RowCount);
            ArgumentOutOfRangeException.ThrowIfNotEqual(destination.Shape.Length, matrix.Shape.ColumnCount);

            // Story time: swapping loops increased performance by 85 % because of increased cache hits (before simd impl)
            unsafe
            {
                ref var vectorRef = ref MemoryMarshal.GetReference(vector.AsSpan());
                ref var matrixRef = ref MemoryMarshal.GetReference(matrix.AsSpan());
                ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());
                var dataSize = (nuint)Vector<T>.Count;
                var rowCount = (nuint)matrix.Shape.RowCount;
                var columnCount = (nuint)matrix.Shape.ColumnCount;

                // computes d[column] += v[row] * M[row, column] for each cell 

                nuint row = 0;
                for (; row + 4 <= rowCount; row += 4)
                {
                    ref var row0Ref = ref Unsafe.Add(ref matrixRef, row * columnCount);
                    ref var row1Ref = ref Unsafe.Add(ref row0Ref, columnCount);
                    ref var row2Ref = ref Unsafe.Add(ref row1Ref, columnCount);
                    ref var row3Ref = ref Unsafe.Add(ref row2Ref, columnCount);

                    var scalar0 = Unsafe.Add(ref vectorRef, row);
                    var scalar1 = Unsafe.Add(ref vectorRef, row + 1);
                    var scalar2 = Unsafe.Add(ref vectorRef, row + 2);
                    var scalar3 = Unsafe.Add(ref vectorRef, row + 3);

                    var value0 = new Vector<T>(scalar0);
                    var value1 = new Vector<T>(scalar1);
                    var value2 = new Vector<T>(scalar2);
                    var value3 = new Vector<T>(scalar3);

                    nuint column = 0;
                    for (; column + dataSize <= columnCount; column += dataSize)
                    {
                        var result = SimdHelper.LoadUnsafe(ref destinationRef, column);
                        result += value0 * SimdHelper.LoadUnsafe(ref row0Ref, column);
                        result += value1 * SimdHelper.LoadUnsafe(ref row1Ref, column);
                        result += value2 * SimdHelper.LoadUnsafe(ref row2Ref, column);
                        result += value3 * SimdHelper.LoadUnsafe(ref row3Ref, column);
                        SimdHelper.StoreUnsafe(result, ref destinationRef, column);
                    }

                    for (; column < columnCount; column++)
                    {
                        ref var d = ref Unsafe.Add(ref destinationRef, column);
                        d += scalar0 * Unsafe.Add(ref row0Ref, column);
                        d += scalar1 * Unsafe.Add(ref row1Ref, column);
                        d += scalar2 * Unsafe.Add(ref row2Ref, column);
                        d += scalar3 * Unsafe.Add(ref row3Ref, column);
                    }
                }

                for (; row < rowCount; row++)
                {
                    var rowScalar = Unsafe.Add(ref vectorRef, row);
                    var rowValue = new Vector<T>(rowScalar);
                    ref var matrixRowRef = ref Unsafe.Add(ref matrixRef, row * columnCount);
                    nuint column = 0;
                    for (; column + dataSize <= columnCount; column += dataSize)
                    {
                        var resultValues = SimdHelper.LoadUnsafe(ref destinationRef, column);
                        var matrixValues = SimdHelper.LoadUnsafe(ref matrixRowRef, column);
                        resultValues += rowValue * matrixValues;

                        SimdHelper.StoreUnsafe(resultValues, ref destinationRef, column);
                    }

                    for (; column < columnCount; column++)
                    {
                        Unsafe.Add(ref destinationRef, column) += rowScalar * Unsafe.Add(ref matrixRowRef, column);
                    }
                }
            }
        }
    }

    public static void MultiplyToMatrix<T>(ReadOnlyTensor<T, Shape1D> rowVector, ReadOnlyTensor<T, Shape1D> columnVector, Tensor<T, Shape<Shape1D>> destination)
        where T : unmanaged, IMultiplyOperators<T, T, T>
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(rowVector.Shape.Length, destination.Shape.RowCount);
        ArgumentOutOfRangeException.ThrowIfNotEqual(columnVector.Shape.Length, destination.Shape.ColumnCount);

        unsafe
        {
            ref var rowRef = ref MemoryMarshal.GetReference(rowVector.AsSpan());
            ref var columnRef = ref MemoryMarshal.GetReference(columnVector.AsSpan());
            ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

            var rowCount = (nuint)rowVector.Shape.Length;
            var columnCount = (nuint)columnVector.Shape.Length;

            var dataSize = (nuint)Vector<T>.Count;

            for (nuint row = 0; row < rowCount; row++)
            {
                var rowScalar = Unsafe.Add(ref rowRef, row);
                var rowValue = new Vector<T>(rowScalar);
                ref var destinationRowRef = ref Unsafe.Add(ref destinationRef, row * columnCount);

                nuint column = 0;
                for (; column + dataSize <= columnCount; column += dataSize)
                {
                    var columnValues = SimdHelper.LoadUnsafe(ref columnRef, column);
                    SimdHelper.StoreUnsafe(rowValue * columnValues, ref destinationRowRef, column);
                }

                for (; column < columnCount; column++)
                {
                    Unsafe.Add(ref destinationRowRef, column) = rowScalar * Unsafe.Add(ref columnRef, column);
                }
            }
        }
    }

    public static void MultiplyToMatrixAdd<T>(ReadOnlyTensor<T, Shape1D> rowVector, ReadOnlyTensor<T, Shape1D> columnVector, Tensor<T, Shape<Shape1D>> destination)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IAdditionOperators<T, T, T>
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(rowVector.Shape.Length, destination.Shape.RowCount);
        ArgumentOutOfRangeException.ThrowIfNotEqual(columnVector.Shape.Length, destination.Shape.ColumnCount);

        unsafe
        {
            ref var rowRef = ref MemoryMarshal.GetReference(rowVector.AsSpan());
            ref var columnRef = ref MemoryMarshal.GetReference(columnVector.AsSpan());
            ref var destinationRef = ref MemoryMarshal.GetReference(destination.AsSpan());

            var rowCount = (nuint)rowVector.Shape.Length;
            var columnCount = (nuint)columnVector.Shape.Length;

            var dataSize = (nuint)Vector<T>.Count;

            for (nuint row = 0; row < rowCount; row++)
            {
                var rowScalar = Unsafe.Add(ref rowRef, row);
                var rowValue = new Vector<T>(rowScalar);
                ref var destinationRowRef = ref Unsafe.Add(ref destinationRef, row * columnCount);

                nuint column = 0;
                for (; column + dataSize <= columnCount; column += dataSize)
                {
                    var columnValues = SimdHelper.LoadUnsafe(ref columnRef, column);
                    var destinationValues = SimdHelper.LoadUnsafe(ref destinationRowRef, column);
                    destinationValues += rowValue * columnValues;

                    SimdHelper.StoreUnsafe(destinationValues, ref destinationRowRef, column);
                }

                for (; column < columnCount; column++)
                {
                    Unsafe.Add(ref destinationRowRef, column) += rowScalar * Unsafe.Add(ref columnRef, column);
                }
            }
        }
    }
}
