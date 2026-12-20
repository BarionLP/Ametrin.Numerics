using System.Buffers;
using System.Numerics;

namespace Ametrin.Numerics.Test;

public sealed class MatMulTests
{
    private const double TOLERANCE = 1e-5;

    [Test]
    [GenerateGenericTest(typeof(float))]
    [GenerateGenericTest(typeof(double))]
    public async Task Multiply<T>()
        where T : unmanaged, INumber<T>
    {
        // covers the 6 row tile, leftover rows, leftover columns and a second block of the inner dimension
        const int ROWS = 15;
        const int INNER = 300;
        const int COLUMNS = 37;

        using var arena = new Arena(1024 * 1024);
        var random = new Random(42);

        var left = arena.AllocateMatrix<T>(ROWS, INNER);
        var right = arena.AllocateMatrix<T>(INNER, COLUMNS);
        var actual = arena.AllocateMatrix<T>(ROWS, COLUMNS);
        var expected = arena.AllocateMatrix<T>(ROWS, COLUMNS);

        FillRandom(left, random);
        FillRandom(right, random);

        left.MatrixMultiply(right, actual);
        MatrixMultiplyNaive(left, right, expected);
        await Assert.That(MaxDifference(actual, expected)).IsNotNaN().And.IsLessThan(TOLERANCE);

        // adding the product again has to double the result
        left.MatrixMultiplyAdd(right, actual);
        foreach (ref var value in expected.AsSpan())
        {
            value += value;
        }
        await Assert.That(MaxDifference(actual, expected)).IsNotNaN().And.IsLessThan(TOLERANCE);
    }

    [Test]
    [GenerateGenericTest(typeof(float))]
    [GenerateGenericTest(typeof(double))]
    public async Task TransposeLeftMultiplyAdd<T>()
        where T : unmanaged, INumber<T>
    {
        // covers the 6 row tile, leftover rows, leftover columns and a second block of the inner dimension
        const int INNER = 300;
        const int ROWS = 15;
        const int COLUMNS = 37;

        using var arena = new Arena(1024 * 1024);
        var random = new Random(42);

        var left = arena.AllocateMatrix<T>(INNER, ROWS);
        var right = arena.AllocateMatrix<T>(INNER, COLUMNS);
        var actual = arena.AllocateMatrix<T>(ROWS, COLUMNS);
        var expected = arena.AllocateMatrix<T>(ROWS, COLUMNS);

        FillRandom(left, random);
        FillRandom(right, random);
        FillRandom(actual, random);
        actual.AsSpan().CopyTo(expected.AsSpan());

        left.TransposeLeftMatrixMultiplyAdd(right, actual);
        TransposeLeftMatrixMultiplyAddNaive(left, right, expected);
        await Assert.That(MaxDifference(actual, expected)).IsNotNaN().And.IsLessThan(TOLERANCE);
    }

    [Test]
    [GenerateGenericTest(typeof(float))]
    [GenerateGenericTest(typeof(double))]
    public async Task TransposeRightMultiply<T>()
        where T : unmanaged, INumber<T>
    {
        // covers the 6 row tile, leftover rows, leftover columns and a second block of the inner dimension
        const int ROWS = 15;
        const int INNER = 300;
        const int COLUMNS = 37;

        using var arena = new Arena(1024 * 1024);
        var random = new Random(42);

        var left = arena.AllocateMatrix<T>(ROWS, INNER);
        var right = arena.AllocateMatrix<T>(COLUMNS, INNER);
        var actual = arena.AllocateMatrix<T>(ROWS, COLUMNS);
        var expected = arena.AllocateMatrix<T>(ROWS, COLUMNS);

        FillRandom(left, random);
        FillRandom(right, random);
        FillRandom(actual, random); // has to be overwritten

        left.TransposeRightMatrixMultiply(right, actual);
        TransposeRightMatrixMultiplyNaive(left, right, expected);
        await Assert.That(MaxDifference(actual, expected)).IsNotNaN().And.IsLessThan(TOLERANCE);
    }

    private static void FillRandom<T>(Tensor<T, Shape<Shape1D>> matrix, Random random)
        where T : unmanaged, INumber<T>
    {
        foreach (ref var value in matrix.AsSpan())
        {
            value = T.CreateChecked((random.NextDouble() - 0.5) / 4);
        }
    }

    private static double MaxDifference<T>(Tensor<T, Shape<Shape1D>> actual, Tensor<T, Shape<Shape1D>> expected)
        where T : unmanaged, INumber<T>
    {
        var max = 0.0;
        for (var i = 0; i < expected.Shape.ElementCount; i++)
        {
            max = double.Max(max, double.CreateChecked(T.Abs(actual.AsSpan()[i] - expected.AsSpan()[i])));
        }
        return max;
    }

    private static void MatrixMultiplyNaive<T>(Tensor<T, Shape<Shape1D>> left, Tensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        where T : unmanaged, INumber<T>
    {
        for (var leftRowIndex = 0; leftRowIndex < left.Shape.RowCount; leftRowIndex++)
        {
            for (var rightColumnIndex = 0; rightColumnIndex < right.Shape.ColumnCount; rightColumnIndex++)
            {
                var sum = T.Zero;
                for (var innerIndex = 0; innerIndex < left.Shape.ColumnCount; innerIndex++)
                {
                    sum += left[leftRowIndex, innerIndex] * right[innerIndex, rightColumnIndex];
                }
                destination[leftRowIndex, rightColumnIndex] = sum;
            }
        }
    }

    private static void TransposeLeftMatrixMultiplyAddNaive<T>(Tensor<T, Shape<Shape1D>> left, Tensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        where T : unmanaged, INumber<T>
    {
        for (var innerIndex = 0; innerIndex < left.Shape.RowCount; innerIndex++)
        {
            // iteration over columns which become rows through the transpose
            for (var leftRowIndex = 0; leftRowIndex < left.Shape.ColumnCount; leftRowIndex++)
            {
                for (var rightColumnIndex = 0; rightColumnIndex < right.Shape.ColumnCount; rightColumnIndex++)
                {
                    destination[leftRowIndex, rightColumnIndex] += left[innerIndex, leftRowIndex] * right[innerIndex, rightColumnIndex];
                }
            }
        }
    }

    private static void TransposeRightMatrixMultiplyNaive<T>(Tensor<T, Shape<Shape1D>> left, Tensor<T, Shape<Shape1D>> right, Tensor<T, Shape<Shape1D>> destination)
        where T : unmanaged, INumber<T>
    {
        for (var leftRowIndex = 0; leftRowIndex < left.Shape.RowCount; leftRowIndex++)
        {
            // iteration over rows which become columns through the transpose
            for (var rightColumnIndex = 0; rightColumnIndex < right.Shape.RowCount; rightColumnIndex++)
            {
                var sum = T.Zero;
                for (var innerIndex = 0; innerIndex < left.Shape.ColumnCount; innerIndex++)
                {
                    sum += left[leftRowIndex, innerIndex] * right[rightColumnIndex, innerIndex];
                }
                destination[leftRowIndex, rightColumnIndex] = sum;
            }
        }
    }
}
