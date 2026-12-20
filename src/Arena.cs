using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ametrin.Numerics;

public sealed class Arena(nuint defaultChunkSize = 64 * 1024 * 1024) : IDisposable
{
    public const nuint ALIGNMENT = 64;

    public nuint Capacity { get; private set; }
    public nuint Used { get; private set; }
    public nuint PeakUsed { get; private set; }

    private readonly nuint defaultChunkSize = defaultChunkSize;
    private readonly List<Chunk> chunks = [];
    private readonly List<Slot> slots = [];
    private int currentChunk;
    private uint generation = 1;

    public SpanHandle<T> Allocate<T>(int length, bool clear = false) where T : unmanaged
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        ObjectDisposedException.ThrowIf(generation == 0, this);

        var size = (nuint)length * (nuint)sizeof(T);
        var pointer = Bump(size);
        if (clear) NativeMemory.Clear(pointer, size);
#if DEBUG
        // 0xFF bytes are NaN for float and double, so reads of uninitialized data stand out
        else NativeMemory.Fill(pointer, size, 0xFF);
#endif

        slots.Add(new Slot { Pointer = pointer, Length = length, ElementSize = sizeof(T) });
        return new(slots.Count - 1, generation);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> Span<T>(SpanHandle<T> handle) where T : unmanaged
    {
        if (handle.Generation != generation || (uint)handle.Index >= (uint)slots.Count) ThrowStale();
        ref readonly var slot = ref CollectionsMarshal.AsSpan(slots)[handle.Index];
        Debug.Assert(slot.ElementSize == sizeof(T));
        unsafe
        {
            return new Span<T>(slot.Pointer, slot.Length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> Span<T>(SpanHandle<T> handle, int start, int length) where T : unmanaged
    {
        if (handle.Generation != generation || (uint)handle.Index >= (uint)slots.Count) ThrowStale();
        ref readonly var slot = ref CollectionsMarshal.AsSpan(slots)[handle.Index];
        Debug.Assert(slot.ElementSize == sizeof(T));
        if ((ulong)(uint)start + (uint)length > (uint)slot.Length) ThrowOutOfRange();
        unsafe
        {
            return new Span<T>((T*)slot.Pointer + start, length);
        }
    }

    private byte* Bump(nuint size)
    {
        while (currentChunk < chunks.Count)
        {
            ref var chunk = ref CollectionsMarshal.AsSpan(chunks)[currentChunk];
            var offset = AlignUp(chunk.Used, ALIGNMENT);
            if (offset + size <= chunk.Capacity)
            {
                Used += offset + size - chunk.Used;
                chunk.Used = offset + size;
                PeakUsed = nuint.Max(PeakUsed, Used);
                return chunk.Pointer + offset;
            }
            currentChunk++;
        }

        AddChunk(nuint.Max(defaultChunkSize, AlignUp(size, ALIGNMENT)));
        return Bump(size); // the new chunk is at currentChunk and large enough
    }

    private void AddChunk(nuint capacity)
    {
        var pointer = (byte*)NativeMemory.AlignedAlloc(capacity, ALIGNMENT);
        GC.AddMemoryPressure((long)capacity);
        chunks.Add(new Chunk { Pointer = pointer, Capacity = capacity });
        Capacity += capacity;
    }

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(generation == 0, this);

        // If the last cycle needed more than one chunk, the chunks are replaced by a single one sized to the peak.
        if (chunks.Count > 1)
        {
            var peak = PeakUsed;
            FreeChunks();
            AddChunk(AlignUp(peak, defaultChunkSize));
        }

        foreach (ref var chunk in CollectionsMarshal.AsSpan(chunks))
        {
#if DEBUG
            // 0xFF bytes are NaN for float and double, so reads of stale or uninitialized data stand out
            NativeMemory.Fill(chunk.Pointer, chunk.Used, 0xFF);
#endif
            chunk.Used = 0;
        }

        currentChunk = 0;
        slots.Clear();
        Used = 0;
        generation = generation == uint.MaxValue ? 1 : generation + 1;
    }

    private struct Chunk
    {
        public byte* Pointer;
        public nuint Capacity;
        public nuint Used;
    }

    private struct Slot
    {
        public byte* Pointer;
        public int Length;
        public int ElementSize;
    }

    private static nuint AlignUp(nuint value, nuint alignment) => (value + alignment - 1) / alignment * alignment;

    [DoesNotReturn]
    private static void ThrowStale() => throw new InvalidOperationException("Handle is from before the last Reset or the arena is disposed.");

    [DoesNotReturn]
    private static void ThrowOutOfRange() => throw new ArgumentOutOfRangeException(null, "start and length must lie within the allocation");

    private void FreeChunks()
    {
        foreach (var chunk in chunks)
        {
            NativeMemory.AlignedFree(chunk.Pointer);
            GC.RemoveMemoryPressure((long)chunk.Capacity);
        }
        chunks.Clear();
        Capacity = 0;
    }

    public void Dispose()
    {
        if (generation == 0) return;
        FreeChunks();
        generation = 0;
        slots.Clear();
        GC.SuppressFinalize(this);
    }

    ~Arena() => FreeChunks();
}

public readonly record struct SpanHandle<T> where T : unmanaged
{
    internal readonly int Index;
    internal readonly uint Generation;

    internal SpanHandle(int index, uint generation)
    {
        Index = index;
        Generation = generation;
    }
}

public static class ArenaExtensions
{
    extension(Arena arena)
    {
        public Tensor<T, Shape1D> AllocateVector<T>(int size, bool clear = true)
            where T : unmanaged
            => new(arena, arena.Allocate<T>(size, clear), 0, new(size));

        public Tensor<T, Shape<Shape1D>> AllocateMatrix<T>(int rowCount, int columnCount, bool clear = true)
            where T : unmanaged
            => arena.AllocateTensor<T, Shape<Shape1D>>(Shape.Of(rowCount, columnCount), clear);

        public Tensor<T, TShape> AllocateTensor<T, TShape>(TShape shape, bool clear = true)
            where T : unmanaged
            where TShape : struct, IShape<TShape>
            => new(arena, arena.Allocate<T>(shape.ElementCount, clear), 0, shape);

        public Tensor<T, TShape> AllocateTensorLike<T, TShape>(ReadOnlyTensor<T, TShape> template, bool clear = true)
            where T : unmanaged
            where TShape : struct, IShape<TShape>
            => arena.AllocateTensor<T, TShape>(template.Shape, clear);
        
        public Tensor<T, TShape> AllocateTensorLike<T, TShape>(Tensor<T, TShape> template, bool clear = true)
            where T : unmanaged
            where TShape : struct, IShape<TShape>
            => arena.AllocateTensor<T, TShape>(template.Shape, clear);
    }
}