using System.Numerics;
using TUnit.Assertions.Enums;

namespace Ametrin.Numerics.Test;

public sealed class MapTests
{
    private const int SIZE = 37; // covers the SIMD and the scalar path

    [Test]
    public async Task QuaternaryWithTwoOutputs()
    {
        using var arena = new Arena();
        var (first, second, third, fourth) = (Create(arena, 1), Create(arena, 2), Create(arena, 3), Create(arena, 4));
        var destination = arena.AllocateVector<float>(SIZE);
        var expected = Enumerable.Range(0, SIZE).Select(i => new TwoOutputs().Invoke(first[i], second[i], third[i], fourth[i])).ToArray();

        first.AsReadOnly().Map(new TwoOutputs(), second, third, fourth, first, destination);

        await Assert.That(first.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item1), CollectionOrdering.Matching);
        await Assert.That(destination.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item2), CollectionOrdering.Matching);
    }

    [Test]
    public async Task QuaternaryWithThreeOutputs()
    {
        using var arena = new Arena();
        var (first, second, third, fourth) = (Create(arena, 1), Create(arena, 2), Create(arena, 3), Create(arena, 4));
        var expected = Enumerable.Range(0, SIZE).Select(i => new ThreeOutputs().Invoke(first[i], second[i], third[i], fourth[i])).ToArray();

        first.AsReadOnly().Map(new ThreeOutputs(), second, third, fourth, first, second, third);

        await Assert.That(first.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item1), CollectionOrdering.Matching);
        await Assert.That(second.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item2), CollectionOrdering.Matching);
        await Assert.That(third.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item3), CollectionOrdering.Matching);
    }

    // small integers keep the results exact, so the SIMD and the scalar path have to match
    private static Tensor<float, Shape1D> Create(Arena arena, int seed)
    {
        var random = new Random(seed);
        var vector = arena.AllocateVector<float>(SIZE);
        foreach (ref var value in vector.AsSpan())
        {
            value = random.Next(-100, 100);
        }
        return vector;
    }

    private readonly struct TwoOutputs : IQuaternaryOperator2<float>
    {
        public (float, float) Invoke(float first, float second, float third, float fourth) => (first - second, third * fourth);
        public (Vector<float>, Vector<float>) Invoke(Vector<float> first, Vector<float> second, Vector<float> third, Vector<float> fourth) => (first - second, third * fourth);
    }

    private readonly struct ThreeOutputs : IQuaternaryOperator3<float>
    {
        public (float, float, float) Invoke(float first, float second, float third, float fourth) => (first - second, third * fourth, first + fourth);
        public (Vector<float>, Vector<float>, Vector<float>) Invoke(Vector<float> first, Vector<float> second, Vector<float> third, Vector<float> fourth) => (first - second, third * fourth, first + fourth);
    }
}
