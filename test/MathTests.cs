namespace Ametrin.Numerics.Test;

public sealed class MathTests
{
    [Test]
    public async Task PointwiseMultiplyAdd()
    {
        const int SIZE = 15;
        
        using var arena = new Arena(SIZE * 4);

        var destination = arena.AllocateVector<float>(SIZE);
        destination.AsSpan().Fill(1);

        var values = arena.AllocateVector<float>(SIZE * 2);
        values.AsSpan().Fill(2);

        var left = values[..SIZE];
        var right = values[SIZE..];

        left.MultiplyAdd(right, destination, destination);
        await Assert.That(destination.Sum()).IsEqualTo(destination.Shape.Length * 5);
    }
}
