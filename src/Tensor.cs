using System.Numerics;

namespace Ametrin.Numerics;

public readonly struct Tensor<T, TShape> where T : unmanaged where TShape : struct, IShape<TShape>
{
    internal readonly Arena arena;
    internal readonly SpanHandle<T> handle;
    internal readonly int offset;
    public readonly TShape Shape;

    internal Tensor(Arena arena, SpanHandle<T> handle, int offset, TShape shape)
    {
        this.arena = arena;
        this.handle = handle;
        this.offset = offset;
        Shape = shape;
    }

    public Span<T> AsSpan() => arena.Span(handle, offset, Shape.ElementCount);

    public ReadOnlyTensor<T, TShape> AsReadOnly() => new(arena, handle, offset, Shape);

    public static implicit operator ReadOnlyTensor<T, TShape>(Tensor<T, TShape> tensor) => tensor.AsReadOnly();
}

public readonly struct ReadOnlyTensor<T, TShape>
    where T : unmanaged
    where TShape : struct, IShape<TShape>
{
    internal readonly Arena arena;
    internal readonly SpanHandle<T> handle;
    internal readonly int offset;
    public readonly TShape Shape;


    internal ReadOnlyTensor(Arena arena, SpanHandle<T> handle, int offset, TShape shape)
    {
        this.arena = arena;
        this.handle = handle;
        this.offset = offset;
        Shape = shape;
    }

    public ReadOnlySpan<T> AsSpan() => arena.Span(handle, offset, Shape.ElementCount);
}

public static partial class TensorExtensions
{

    extension<T, TShape>(Tensor<T, TShape> tensor)
        where T : unmanaged
        where TShape : struct, IShape<TShape>
    {
        public ref T this[params ReadOnlySpan<int> indices]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfNotEqual(indices.Length, TShape.Rank, nameof(indices));
                return ref tensor.AsSpan()[tensor.Shape.FlatIndex(indices)];
            }
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> tensor)
        where T : unmanaged
        where TShape : struct, IShape<TShape>
    {
        public ref readonly T this[params ReadOnlySpan<int> indices]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfNotEqual(indices.Length, TShape.Rank, nameof(indices));
                return ref tensor.AsSpan()[tensor.Shape.FlatIndex(indices)];
            }
        }

        public bool IsSameShapeAs(ReadOnlyTensor<T, TShape> other) => tensor.Shape == other.Shape;

        public void Map<TOperator>(in TOperator state, Tensor<T, TShape> destination)
            where TOperator : IUnaryOperator<T>, allows ref struct
        {
            // Shapes might have the same amount of elements with different dimensions so we can't rely on MapTo to validate that 
            NumericsDebug.RequireSameShape(tensor.Shape, destination.Shape);
            SpanOperations.Map(state, tensor.AsSpan(), destination.AsSpan());
        }
        
        public void Map<TOperator>(in TOperator state, ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
            where TOperator : IBinaryOperator<T>, allows ref struct
        {
            NumericsDebug.RequireSameShape(tensor.Shape, right.Shape, destination.Shape);
            SpanOperations.Map(state, tensor.AsSpan(), right.AsSpan(), destination.AsSpan());
        }
        
        public void Map<TOperator>(in TOperator state, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, Tensor<T, TShape> destination)
            where TOperator : ITernaryOperator<T>, allows ref struct
        {
            NumericsDebug.RequireSameShape(tensor.Shape, second.Shape, third.Shape, destination.Shape);
            SpanOperations.Map(state, tensor.AsSpan(), second.AsSpan(), third.AsSpan(), destination.AsSpan());
        }

        public void Map<TOperator>(in TOperator state, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, ReadOnlyTensor<T, TShape> fourth, Tensor<T, TShape> firstDestination, Tensor<T, TShape> secondDestination)
            where TOperator : IQuaternaryOperator2<T>, allows ref struct
        {
            NumericsDebug.RequireSameShape(tensor.Shape, second.Shape, third.Shape, fourth.Shape);
            NumericsDebug.RequireSameShape(tensor.Shape, firstDestination.Shape, secondDestination.Shape);
            SpanOperations.Map(state, tensor.AsSpan(), second.AsSpan(), third.AsSpan(), fourth.AsSpan(), firstDestination.AsSpan(), secondDestination.AsSpan());
        }

        public void Map<TOperator>(in TOperator state, ReadOnlyTensor<T, TShape> second, ReadOnlyTensor<T, TShape> third, ReadOnlyTensor<T, TShape> fourth, Tensor<T, TShape> firstDestination, Tensor<T, TShape> secondDestination, Tensor<T, TShape> thirdDestination)
            where TOperator : IQuaternaryOperator3<T>, allows ref struct
        {
            NumericsDebug.RequireSameShape(tensor.Shape, second.Shape, third.Shape, fourth.Shape);
            NumericsDebug.RequireSameShape(tensor.Shape, firstDestination.Shape, secondDestination.Shape, thirdDestination.Shape);
            SpanOperations.Map(state, tensor.AsSpan(), second.AsSpan(), third.AsSpan(), fourth.AsSpan(), firstDestination.AsSpan(), secondDestination.AsSpan(), thirdDestination.AsSpan());
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> tensor)
        where T : unmanaged, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>
        where TShape : struct, IShape<TShape>
    {
        public T Sum() => TensorPrimitives.Sum(tensor.AsSpan());
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> tensor)
        where T : unmanaged, INumber<T>
        where TShape : struct, IShape<TShape>
    {
        public T Min() => TensorPrimitives.Min(tensor.AsSpan());
        public T Max() => TensorPrimitives.Max(tensor.AsSpan());
        public T MaxAbsoule() => TensorPrimitives.MaxMagnitude(tensor.AsSpan());
        public T MinAbsoule() => TensorPrimitives.MinMagnitude(tensor.AsSpan());
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>
        where TShape : struct, IShape<TShape>
    {
        public void Add(ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape, destination.Shape);
            TensorPrimitives.Add(left.AsSpan(), right.AsSpan(), destination.AsSpan());
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, ISubtractionOperators<T, T, T>, IAdditiveIdentity<T, T>
        where TShape : struct, IShape<TShape>
    {
        public void Subtract(ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape, destination.Shape);
            TensorPrimitives.Subtract(left.AsSpan(), right.AsSpan(), destination.AsSpan());
        }

        public void Subtract(T right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Subtract(left.AsSpan(), right, destination.AsSpan());
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, IMultiplyOperators<T, T, T>, IMultiplicativeIdentity<T, T>
        where TShape : struct, IShape<TShape>
    {
        /// <inheritdoc cref="TensorPrimitives.Multiply(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float})"/>
        public void Multiply(ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape, destination.Shape);
            TensorPrimitives.Multiply(left.AsSpan(), right.AsSpan(), destination.AsSpan());
        }

        /// <inheritdoc cref="TensorPrimitives.Multiply(ReadOnlySpan{float}, float, Span{float})"/>
        public void Multiply(T right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Multiply(left.AsSpan(), right, destination.AsSpan());
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, IDivisionOperators<T, T, T>, IMultiplicativeIdentity<T, T>
        where TShape : struct, IShape<TShape>
    {
        /// <inheritdoc cref="TensorPrimitives.Divide(ReadOnlySpan{float}, ReadOnlySpan{float}, Span{float})"/>
        public void Divide(ReadOnlyTensor<T, TShape> right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, right.Shape, destination.Shape);
            TensorPrimitives.Divide(left.AsSpan(), right.AsSpan(), destination.AsSpan());
        }

        /// <inheritdoc cref="TensorPrimitives.Divide(ReadOnlySpan{float}, float, Span{float})"/>
        public void Divide(T right, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Divide(left.AsSpan(), right, destination.AsSpan());
        }
    }


    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, INumberBase<T>
        where TShape : struct, IShape<TShape>
    {
        public void MultiplyAdd(ReadOnlyTensor<T, TShape> right, ReadOnlyTensor<T, TShape> addend, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(right.Shape, left.Shape, addend.Shape, destination.Shape);
            TensorPrimitives.MultiplyAddEstimate(left.AsSpan(), right.AsSpan(), addend.AsSpan(), destination.AsSpan());
        }

        /// <inheritdoc cref="TensorPrimitives.MultiplyAddEstimate{T}(ReadOnlySpan{T}, T, ReadOnlySpan{T}, Span{T})"/>
        public void MultiplyAdd(T right, ReadOnlyTensor<T, TShape> addend, Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.MultiplyAddEstimate(left.AsSpan(), right, addend.AsSpan(), destination.AsSpan());
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, IExponentialFunctions<T>, IFloatingPointIeee754<T>
        where TShape : struct, IShape<TShape>
    {
        /// <inheritdoc cref="TensorPrimitives.Exp{T}(ReadOnlySpan{T}, Span{T})"/>
        public void Exp(Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Exp(left.AsSpan(), destination.AsSpan());
            NumericsDebug.AssertValidNumbers(destination);
        }

        /// <inheritdoc cref="TensorPrimitives.Sigmoid{T}(ReadOnlySpan{T}, Span{T})"/>
        public void Sigmoid(Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Sigmoid(left.AsSpan(), destination.AsSpan());
            NumericsDebug.AssertValidNumbers(destination);
        }
    }

    extension<T, TShape>(ReadOnlyTensor<T, TShape> left)
        where T : unmanaged, ILogarithmicFunctions<T>
        where TShape : struct, IShape<TShape>
    {
        /// <inheritdoc cref="TensorPrimitives.Log{T}(ReadOnlySpan{T}, Span{T})"/>
        public void Log(Tensor<T, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            TensorPrimitives.Log(left.AsSpan(), destination.AsSpan());
        }
    }

    extension<TShape>(ReadOnlyTensor<Weight, TShape> left)
        where TShape : struct, IShape<TShape>
    {
        /// <inheritdoc cref="TensorPrimitives.Log{T}(ReadOnlySpan{T}, Span{T})"/>
        public void Swish(Tensor<Weight, TShape> destination)
        {
            NumericsDebug.RequireSameShape(left.Shape, destination.Shape);
            SpanOperations.Map(new SwishOperator(), left.AsSpan(), destination.AsSpan());
        }
    }
}