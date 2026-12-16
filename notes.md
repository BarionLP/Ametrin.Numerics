Starting point (benchmarks)

- Stay in C#, don't rewrite in Zig. Hand-written Vector<T> kernels matched hand-written Zig on x86 (AVX2) and ARM (NEON).
- What wins is kernel design, not the language: one pass over memory (fusion), 4 accumulators for reductions, FMA, and a vectorized exp.
- TensorPrimitives: good for simple element-wise operations. Its Dot is 1.5x slower. Chaining calls costs extra passes over memory. SoftMax doesn't subtract the max, so it returns NaN for large inputs.
- JIT pitfalls:
  - use MaxNative/MinNative instead of Max/Min (x64);
  - for indices, use int with (uint)i (fast on both x64 and ARM).

Memory: arena + handles

- Native memory in chunks (NativeMemory.AlignedAlloc, 64-byte aligned):
  - allocation only moves a pointer forward;
  - Reset() frees everything at once;
  - after a step that needed several chunks, they're merged into one chunk sized to the peak.
- Handles are {index, generation}. Generation starts at 1, so a default handle is invalid. After Reset(), old handles are detected as stale. Disposal is checked in Allocate and Reset.
- Arenas by lifetime:
  - parameters and their gradients: long-lived, one flat buffer;
  - activations and temporaries: one arena per step, reset after each step;
  - KV cache: preallocated.
- Offsets and lengths: offsets inside the arena are nuint; each tensor is at most int.MaxValue elements (one Span).
- Span(handle, start, length): one combined range check (ulong)(uint)start + (uint)length > (uint)slot.Length, and pointer arithmetic on T*, not byte*.
- Rule: take spans inside an operation, never keep them across a Reset().

Tensor

- Tensor<T, TShape> is a readonly struct, not a record struct. It holds the arena reference, handle, int offset and shape, 32 bytes in total.
- The tensor carries its arena. That makes mixing arenas trivial and makes handles from another arena impossible.
- Only the tape (autograd recording) is passed explicitly.
- Contiguous only. Views only slice along the outermost axis (Row, Slice), which is why an offset is enough and no strides are needed. Transposes and column slices go through an explicit copy.
- Still planned: ReadOnlyTensor with an implicit conversion from Tensor (inputs read-only, destinations mutable, like Span/ReadOnlySpan).

Shape: rank in the type, unlimited

- Nested generics: Dim (rank 1) ends the chain, and Dim<TInner> adds an outer axis. So Dim<Dim> is a matrix.
- Zero cost: the JIT compiles each rank separately, and ElementCount becomes straight imuls. There's no padding (Dim<Dim> is 8 bytes).
- Rank-changing operations are typed: Row on Tensor<T, Dim<TInner>> returns Tensor<T, TInner>. Matmul takes only Dim<Dim>. Element-wise operations are generic over TShape.
- IShape<TSelf>:
  - Rank (static abstract), ElementCount, CopyLengthsTo;
  - internal unchecked recursion (GetLengthUnchecked, FlatIndexUnchecked) implemented explicitly;
  - public entry points as generic extensions with a single range check.

  TSelf stays for the planned FromLengths and IEquatable<TSelf>, which also avoid boxing.
- Still to do:
  - checked(length * inner.ElementCount) in the constructor, against silent overflow;
  - a DynamicShape (inline, up to 8 axes) with TryAs<TShape>() as an escape hatch for ranks known only at runtime.

Indexing

- ref T indexers: [i] for vectors, [row, column] for matrices (check the column explicitly), and [params ReadOnlySpan<int>] for any rank.
- Order is row-major [row, column], the same order as Shape.Of(rows, columns). Parameters are named row/column, never x/y.
- Indexers are for occasional access. Loops use AsSpan().

Kernels

- SpanOperations with operator structs (IUnaryOperator and others) is the central place for the unsafe code. Measured, it costs nothing compared with hand-written loops, and fusion comes for free (for example SiluMulOp).
- GetReference/LoadUnsafe stay in the kernels. Safe alternatives cost 13–130% because the JIT can't remove the bounds checks.
- Every kernel validates lengths once, with real exceptions (not Debug.Assert). That's the safety boundary under updated-memory-safety-rules.
- Still to add:
  - reductions (4 accumulators);
  - map-and-reduce in one pass (softmax, RMSNorm);
  - a per-row variant (bias, RMSNorm weight);
  - matmul/matvec as separate kernels: a register-tiled matmul instead of the current i-k-j loops (15 GFLOP/s, about 12% of peak), FMA everywhere.

Generics

- T : unmanaged, later IFloatingPointIeee754<T>, instead of the Weight alias. TensorPrimitives is generic anyway.
- Kernels specific to one type (polynomial exp) use typeof(T) == typeof(float) branches, which the JIT removes.
- Quantized weights (q4/q8) become separate types with their own matvec, not Tensor<q4>.

Autograd

- Replace the node graph with a tape. Forward appends operations to a list, and backward walks it once in reverse, adding gradients into per-tensor buffers. That handles fan-out correctly (the old graph recomputed shared subgraphs and was exponential with diamond shapes).
- The tape is passed explicitly and brings the step arena, for example tape.MatVec(w, x).

Open items in the current code

- Tensor2.cs doesn't compile yet: no constructor (CS0649), and the switch from record struct is still pending.
- 108 CS9362 errors from updated-memory-safety-rules in the old kernels (Matrix.cs, SpanOperations.cs, Vector.cs).
- Remaining callers of the removed MapTo(Func<...>) overloads.
- Name collisions between Tensor<T, TShape>, the old rank-3 Tensor and System.Numerics.Tensors.Tensor.