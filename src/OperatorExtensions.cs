namespace Ametrin.Numerics;

public static class OperatorExtensions
{
    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : IUnaryOperator<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> value, Tensor<T, TShape> destination)
            where TShape : struct, IShape<TShape>
        {
            // Shapes might have the same amount of elements with different dimensions so we can't rely on SpanOperations.Map to validate that
            NumericsDebug.RequireSameShape(value.Shape, destination.Shape);
            SpanOperations.Map(op, value.AsSpan(), destination.AsSpan());
        }
    }

    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : IBinaryOperator<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> left, ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
            where TShape : struct, IShape<TShape>
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape, destination.Shape);
            SpanOperations.Map(op, left.AsSpan(), right.AsSpan(), destination.AsSpan());
        }
    }

    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : ITernaryOperator<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> first, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, Tensor<T, TShape> destination)
            where TShape : struct, IShape<TShape>
        {
            NumericsDebug.RequireSameShape(first.Shape, second.Shape, third.Shape, destination.Shape);
            SpanOperations.Map(op, first.AsSpan(), second.AsSpan(), third.AsSpan(), destination.AsSpan());
        }
    }

    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : ITernaryOperator2<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> first, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, (Tensor<T, TShape> First, Tensor<T, TShape> Second) destinations)
            where TShape : struct, IShape<TShape>
        {
            NumericsDebug.RequireSameShape(first.Shape, second.Shape, third.Shape);
            NumericsDebug.RequireSameShape(first.Shape, destinations.First.Shape, destinations.Second.Shape);
            SpanOperations.Map(op, first.AsSpan(), second.AsSpan(), third.AsSpan(), destinations.First.AsSpan(), destinations.Second.AsSpan());
        }
    }

    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : IQuaternaryOperator2<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> first, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, ReadOnlyTensor<T, TShape> fourth, (Tensor<T, TShape> First, Tensor<T, TShape> Second) destinations)
            where TShape : struct, IShape<TShape>
        {
            NumericsDebug.RequireSameShape(first.Shape, second.Shape, third.Shape, fourth.Shape);
            NumericsDebug.RequireSameShape(first.Shape, destinations.First.Shape, destinations.Second.Shape);
            SpanOperations.Map(op, first.AsSpan(), second.AsSpan(), third.AsSpan(), fourth.AsSpan(), destinations.First.AsSpan(), destinations.Second.AsSpan());
        }
    }

    extension<T, TOperator>(TOperator op)
        where T : unmanaged
        where TOperator : IQuaternaryOperator3<T>, allows ref struct
    {
        public void Map<TShape>(ReadOnlyTensor<T, TShape> first, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, ReadOnlyTensor<T, TShape> fourth, (Tensor<T, TShape> First, Tensor<T, TShape> Second, Tensor<T, TShape> Third) destinations)
            where TShape : struct, IShape<TShape>
        {
            NumericsDebug.RequireSameShape(first.Shape, second.Shape, third.Shape, fourth.Shape);
            NumericsDebug.RequireSameShape(first.Shape, destinations.First.Shape, destinations.Second.Shape, destinations.Third.Shape);
            SpanOperations.Map(op, first.AsSpan(), second.AsSpan(), third.AsSpan(), fourth.AsSpan(), destinations.First.AsSpan(), destinations.Second.AsSpan(), destinations.Third.AsSpan());
        }
    }
}
