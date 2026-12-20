using System.Numerics;
using TUnit.Assertions.Enums;

namespace Ametrin.Numerics.Test;

public sealed class MapTests
{
    [Test]
    [Arguments(3)] // less than one vector
    [Arguments(32)]
    [Arguments(37)] // the last vector overlaps the previous one
    public async Task QuaternaryWithTwoOutputs(int size)
    {
        using var arena = new Arena();
        var (first, second, third, fourth) = (Create(arena, size, 1), Create(arena, size, 2), Create(arena, size, 3), Create(arena, size, 4));
        var destination = arena.AllocateVector<float>(size);
        var expected = Enumerable.Range(0, size).Select(i => (first[i] - second[i], third[i] * fourth[i])).ToArray();

        new TwoOutputs().Map(first, second, third, fourth, (first, destination));

        await Assert.That(first.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item1), CollectionOrdering.Matching);
        await Assert.That(destination.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item2), CollectionOrdering.Matching);
    }

    [Test]
    [Arguments(3)] // less than one vector
    [Arguments(32)]
    [Arguments(37)] // the last vector overlaps the previous one
    public async Task QuaternaryWithThreeOutputs(int size)
    {
        using var arena = new Arena();
        var (first, second, third, fourth) = (Create(arena, size, 1), Create(arena, size, 2), Create(arena, size, 3), Create(arena, size, 4));
        var expected = Enumerable.Range(0, size).Select(i => (first[i] - second[i], third[i] * fourth[i], first[i] + fourth[i])).ToArray();

        new ThreeOutputs().Map(first, second, third, fourth, (first, second, third));

        await Assert.That(first.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item1), CollectionOrdering.Matching);
        await Assert.That(second.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item2), CollectionOrdering.Matching);
        await Assert.That(third.AsSpan().ToArray()).IsEquivalentTo(expected.Select(e => e.Item3), CollectionOrdering.Matching);
    }

    // small integers keep the results exact
    private static Tensor<float, Shape1D> Create(Arena arena, int size, int seed)
    {
        var random = new Random(seed);
        var vector = arena.AllocateVector<float>(size);
        foreach (ref var value in vector.AsSpan())
        {
            value = random.Next(-100, 100);
        }
        return vector;
    }

    private readonly struct TwoOutputs : IQuaternaryOperator2<float>
    {
        public (Vector<float>, Vector<float>) Invoke(Vector<float> first, Vector<float> second, Vector<float> third, Vector<float> fourth) => (first - second, third * fourth);
    }

    private readonly struct ThreeOutputs : IQuaternaryOperator3<float>
    {
        public (Vector<float>, Vector<float>, Vector<float>) Invoke(Vector<float> first, Vector<float> second, Vector<float> third, Vector<float> fourth) => (first - second, third * fourth, first + fourth);
    }
}
