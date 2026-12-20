using System.Runtime.CompilerServices;

namespace Ametrin.Numerics;

public enum FanMode { FanIn, FanOut, FanAvg }
public static class NumericsInitializer
{
    public static void Uniform(this Span<Weight> span, Weight low, Weight high, Random random)
    {
        foreach (ref var i in span)
        {
            i = low + (high - low) * random.NextBinaryFloat<Weight>();
        }
    }
    
    public static void Uniform<TShape>(this Tensor<Weight, TShape> tensor, Weight low, Weight high, Random random)
        where TShape: struct, IShape<TShape>
    {
        Uniform(tensor.AsSpan(), low, high, random);
    }

    public static void Normal(Span<Weight> span, Weight mean, Weight std, Random random)
    {
        foreach(ref var i in span)
        {
            i = mean + std * NextGaussian(random);
        }
    }
    public static void Normal<TShape>(this Tensor<Weight, TShape> v, Weight mean, Weight std, Random random)
        where TShape: struct, IShape<TShape>
    {
        Normal(v.AsSpan(), mean, std, random);
    }

    public static void XavierUniform(this Tensor<Weight, Shape<Shape1D>> w, Random random)
    {
        var (fanIn, fanOut) = Fans(w.Shape);
        var bound = Weight.Sqrt((Weight)6 / (Weight)(fanIn + fanOut));
        w.Uniform(-bound, bound, random);
    }
    public static void XavierNormal(this Tensor<Weight, Shape<Shape1D>> w, Random random)
    {
        var (fanIn, fanOut) = Fans(w.Shape);
        var std = Weight.Sqrt((Weight)2 / (Weight)(fanIn + fanOut));
        w.Normal((Weight)0, std, random);
    }

    public static void HeUniform(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Random random)
    {
        var (fanIn, _) = Fans(w.Shape, fanInAxis);
        var bound = Weight.Sqrt((Weight)6 / (Weight)fanIn);
        w.Uniform(-bound, bound, random);
    }
    public static void HeNormal(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Random random)
    {
        var (fanIn, _) = Fans(w.Shape, fanInAxis);
        var std = Weight.Sqrt((Weight)2 / (Weight)fanIn);
        w.Normal((Weight)0, std, random);
    }

    public static void KaimingUniform(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w.Shape, fanInAxis, mode);
        var bound = gain * Weight.Sqrt((Weight)3 / (Weight)fan);
        w.Uniform(-bound, bound, random);
    }
    public static void KaimingNormal(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w.Shape, fanInAxis, mode);
        var std = gain / Weight.Sqrt((Weight)fan);
        w.Normal((Weight)0, std, random);
    }

    public static void LeCunUniform(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w.Shape, fanInAxis, mode);
        var bound = Weight.Sqrt((Weight)3 / (Weight)fan);
        w.Uniform(-bound, bound, random);
    }
    public static void LeCunNormal(this Tensor<Weight, Shape<Shape1D>> w, int fanInAxis, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w.Shape, fanInAxis, mode);
        var std = Weight.Sqrt((Weight)1 / (Weight)fan);
        w.Normal((Weight)0, std, random);
    }

    public static void XavierUniform(this Tensor<Weight, Shape<Shape<Shape1D>>> t, int fanInAxis, int fanOutAxis, Random random)
    {
        var (fi, fo) = Fans(t.Shape, fanInAxis, fanOutAxis);
        var bound = Weight.Sqrt((Weight)6 / (Weight)(fi + fo));
        t.Uniform(-bound, bound, random);
    }
    public static void XavierNormal(this Tensor<Weight, Shape<Shape<Shape1D>>> t, int fanInAxis, int fanOutAxis, Random random)
    {
        var (fi, fo) = Fans(t.Shape, fanInAxis, fanOutAxis);
        var std = Weight.Sqrt((Weight)2 / (Weight)(fi + fo));
        t.Normal((Weight)0, std, random);
    }
    public static void KaimingUniform(this Tensor<Weight, Shape<Shape<Shape1D>>> t, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var (fi, fo) = Fans(t.Shape, fanInAxis, mode is FanMode.FanOut ? fanInAxis : fanInAxis);
        int fan = mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => throw new UnreachableException()
        };
        var bound = gain * Weight.Sqrt((Weight)3 / (Weight)fan);
        t.Uniform(-bound, bound, random);
    }
    public static void KaimingNormal(this Tensor<Weight, Shape<Shape<Shape1D>>> t, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var (fi, fo) = Fans(t.Shape, fanInAxis, mode is FanMode.FanOut ? fanInAxis : fanInAxis);
        int fan = mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => throw new UnreachableException()
        };
        var std = gain / Weight.Sqrt((Weight)fan);
        t.Normal((Weight)0, std, random);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static (int fanIn, int fanOut) Fans(Shape<Shape1D> shape) => (shape.ColumnCount, shape.RowCount); // only for symmetric uses

    static (int fanIn, int fanOut) Fans(Shape<Shape1D> shape, int fanInAxis) => fanInAxis switch
    {
        0 => (shape.RowCount, shape.ColumnCount),
        1 => (shape.ColumnCount, shape.RowCount),
        _ => throw new ArgumentOutOfRangeException(nameof(fanInAxis)),
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static (int fanIn, int fanOut) Fans(Shape<Shape<Shape1D>> shape, int fanInAxis, int fanOutAxis)
    {
        ReadOnlySpan<int> dims = [shape.RowCount, shape.ColumnCount, shape.LayerCount];
        return (dims[fanInAxis], dims[fanOutAxis]);
    }

    static int Fan(Shape<Shape1D> w, int fanInAxis, FanMode mode)
    {
        var (fi, fo) = Fans(w, fanInAxis);
        return mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => fi
        };
    }

    static Weight NextGaussian(Random random)
    {
        var u1 = (Weight)1 - random.NextBinaryFloat<Weight>();
        var u2 = (Weight)1 - random.NextBinaryFloat<Weight>();
        return Weight.Sqrt(-2 * Weight.Log(u1)) * Weight.Cos((Weight)2 * (Weight)MathF.PI * u2);
    }
}