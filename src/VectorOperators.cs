using System.Numerics;

namespace Ametrin.Numerics;

public static class VectorOperators
{
    extension<T>(Vector<T>)
        where T : unmanaged
    {
        public static Vector<T> operator +(Vector<T> left, T right) => left + SimdHelper.Create(right);
        public static Vector<T> operator +(T left, Vector<T> right) => SimdHelper.Create(left) + right;
        public static Vector<T> operator -(Vector<T> left, T right) => left - SimdHelper.Create(right);
        public static Vector<T> operator -(T left, Vector<T> right) => SimdHelper.Create(left) - right;
        public static Vector<T> operator /(T left, Vector<T> right) => SimdHelper.Create(left) / right;
    }
}
