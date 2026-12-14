using System.Runtime.CompilerServices;

namespace Ametrin.Numerics;

public enum FanMode { FanIn, FanOut, FanAvg }
public static class NumericsInitializer
{
    public static void Uniform(this Vector v, Weight low, Weight high, Random random)
    {
        v.Fill(() => low + (high - low) * random.NextBinaryFloat<Weight>());
    }
    public static void Uniform(this Matrix m, Weight low, Weight high, Random random)
    {
        m.Storage.Uniform(low, high, random);
    }
    public static void Uniform(this TensorOld t, Weight low, Weight high, Random random)
    {
        t.Storage.Uniform(low, high, random);
    }

    public static void Normal(this Vector v, Weight mean, Weight std, Random random)
    {
        v.Fill(() => mean + std * NextGaussian(random));
    }
    public static void Normal(this Matrix m, Weight mean, Weight std, Random random)
    {
        m.Storage.Normal(mean, std, random);
    }
    public static void Normal(this TensorOld t, Weight mean, Weight std, Random random)
    {
        t.Storage.Normal(mean, std, random);
    }

    public static void XavierUniform(this Matrix w, Random random)
    {
        var (fanIn, fanOut) = Fans(w);
        var bound = Weight.Sqrt((Weight)6 / (Weight)(fanIn + fanOut));
        w.Uniform(-bound, bound, random);
    }
    public static void XavierNormal(this Matrix w, Random random)
    {
        var (fanIn, fanOut) = Fans(w);
        var std = Weight.Sqrt((Weight)2 / (Weight)(fanIn + fanOut));
        w.Normal((Weight)0, std, random);
    }

    public static void HeUniform(this Matrix w, Random random)
    {
        var (fanIn, _) = Fans(w);
        var bound = Weight.Sqrt((Weight)6 / (Weight)fanIn);
        w.Uniform(-bound, bound, random);
    }
    public static void HeNormal(this Matrix w, Random random)
    {
        var (fanIn, _) = Fans(w);
        var std = Weight.Sqrt((Weight)2 / (Weight)fanIn);
        w.Normal((Weight)0, std, random);
    }

    public static void KaimingUniform(this Matrix w, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w, mode);
        var bound = gain * Weight.Sqrt((Weight)6 / (Weight)fan);
        w.Uniform(-bound, bound, random);
    }
    public static void KaimingNormal(this Matrix w, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w, mode);
        var std = gain * Weight.Sqrt((Weight)2 / (Weight)fan);
        w.Normal((Weight)0, std, random);
    }

    public static void LeCunUniform(this Matrix w, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w, mode);
        var bound = Weight.Sqrt((Weight)3 / (Weight)fan);
        w.Uniform(-bound, bound, random);
    }
    public static void LeCunNormal(this Matrix w, Random random, FanMode mode = FanMode.FanIn)
    {
        var fan = Fan(w, mode);
        var std = Weight.Sqrt((Weight)1 / (Weight)fan);
        w.Normal((Weight)0, std, random);
    }

    public static void XavierUniform(this TensorOld t, int fanInAxis, int fanOutAxis, Random random)
    {
        var (fi, fo) = Fans(t, fanInAxis, fanOutAxis);
        var bound = Weight.Sqrt((Weight)6 / (Weight)(fi + fo));
        t.Uniform(-bound, bound, random);
    }
    public static void XavierNormal(this TensorOld t, int fanInAxis, int fanOutAxis, Random random)
    {
        var (fi, fo) = Fans(t, fanInAxis, fanOutAxis);
        var std = Weight.Sqrt((Weight)2 / (Weight)(fi + fo));
        t.Normal((Weight)0, std, random);
    }
    public static void KaimingUniform(this TensorOld t, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var (fi, fo) = Fans(t, fanInAxis, mode is FanMode.FanOut ? fanInAxis : fanInAxis);
        int fan = mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => throw new UnreachableException()
        };
        var bound = gain * Weight.Sqrt((Weight)6 / (Weight)fan);
        t.Uniform(-bound, bound, random);
    }
    public static void KaimingNormal(this TensorOld t, int fanInAxis, Weight gain, Random random, FanMode mode = FanMode.FanIn)
    {
        var (fi, fo) = Fans(t, fanInAxis, mode is FanMode.FanOut ? fanInAxis : fanInAxis);
        int fan = mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => throw new UnreachableException()
        };
        var std = gain * Weight.Sqrt((Weight)2 / (Weight)fan);
        t.Normal((Weight)0, std, random);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static (int fanIn, int fanOut) Fans(Matrix m) => (m.ColumnCount, m.RowCount); // output x input → fan_in = inputs, fan_out = outputs

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static (int fanIn, int fanOut) Fans(TensorOld t, int fanInAxis, int fanOutAxis)
    {
        ReadOnlySpan<int> dims = [t.RowCount, t.ColumnCount, t.LayerCount];
        return (dims[fanInAxis], dims[fanOutAxis]);
    }

    static int Fan(Matrix w, FanMode mode)
    {
        var (fi, fo) = Fans(w);
        return mode switch
        {
            FanMode.FanIn => fi,
            FanMode.FanOut => fo,
            FanMode.FanAvg => (fi + fo) / 2,
            _ => fi
        };
    }

    static Weight NextGaussian(Random r)
    {
        var u1 = (Weight)1 - r.NextBinaryFloat<Weight>();
        var u2 = (Weight)1 - r.NextBinaryFloat<Weight>();
        return Weight.Sqrt(-2 * Weight.Log(u1)) * Weight.Cos((Weight)2 * (Weight)MathF.PI * u2);
    }
}