//! The Vulkan Qwen4 QSA PARTS barrier-batching contract, pinned to the shader source.
const std = @import("std");
const shader = @import("qsa_shader");

const source = shader.source;

/// The PARTS variant's source: everything between its `#elif` and the next one.
fn partsSource() []const u8 {
    const begin = std.mem.indexOf(u8, source, "#elif defined(Q4_QSA_PARTS)").?;
    const end = std.mem.indexOfPos(u8, source, begin + 1, "#elif").?;
    return source[begin..end];
}

test "the embedded shader source is the PARTS kernel" {
    try std.testing.expect(source.len > 1000);
    try std.testing.expect(std.mem.indexOf(u8, source, "Q4_QSA_PARTS") != null);
    try std.testing.expect(std.mem.indexOf(u8, source, "#elif defined(Q4_QSA_PARTS)") != null);
    const parts = partsSource();
    try std.testing.expect(parts.len > 1000);
    try std.testing.expect(std.mem.indexOf(u8, parts, "void main()") != null);
}

test "qwen4 qsa PARTS batches four 8-key steps per barrier pass, not one" {
    const parts = partsSource();
    // The batched shared tree: four rows, one per step in the pass.
    try std.testing.expect(std.mem.indexOf(u8, parts, "shared float reduction[4][256]") != null);
    // The unbatched single-row form is gone.
    try std.testing.expect(std.mem.indexOf(u8, parts, "shared float reduction[256]") == null);
    // The pass walks four steps at a time and clamps the last batch to the steps left.
    try std.testing.expect(std.mem.indexOf(u8, parts, "for (uint step0 = 0u; step0 < nsteps; step0 += 4u)") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "const uint sbatch = min(4u, nsteps - step0)") != null);
}

/// A `const uint NAME = <value>u;` constant of the shader source.
fn constant(comptime name: []const u8) usize {
    const head = "const uint " ++ name ++ " = ";
    const at = (std.mem.indexOf(u8, source, head) orelse unreachable) + head.len;
    const stop = std.mem.indexOfPos(u8, source, at, "u;") orelse unreachable;
    return std.fmt.parseInt(usize, source[at..stop], 10) catch unreachable;
}

/// One workgroup's partition of row `end` (keys 0..end) as the PARTS kernel computes it.
const Part = struct {
    n: usize,
    lo: usize,
    hi: usize,

    fn of(end: usize, part: usize) Part {
        const ratio = constant("RATIO");
        const top = constant("TOP");
        const parts = constant("PARTS");
        const sparse = end / ratio > top;
        const n = if (sparse) top * ratio + end % ratio else end;
        return .{ .n = n, .lo = part * n / parts, .hi = (part + 1) * n / parts };
    }

    fn steps(x: Part) usize {
        return (x.hi - x.lo + 7) / 8;
    }

    fn batches(x: Part) usize {
        return (x.steps() + 3) / 4;
    }
};

/// The loop's barriers per batch: one after the write, one per strided tree level, one guard.
fn batchBarriers() usize {
    var levels: usize = 0;
    var d: usize = 16;
    while (d != 0) : (d >>= 1) levels += 1;
    return 1 + levels + 1;
}

test "qwen4 qsa PARTS pays 7 barriers per batch, whatever the batch's step count" {
    const parts = partsSource();
    // the loop body ends at the guard barrier that closes the batch
    const loop_begin = std.mem.indexOf(u8, parts, "for (uint step0").?;
    const guard = std.mem.indexOfPos(u8, parts, loop_begin, "m = next;").?;
    const loop_end = std.mem.indexOfPos(u8, parts, guard, "barrier();").? + "barrier();".len;
    const loop = parts[loop_begin..loop_end];
    try std.testing.expect(std.mem.indexOf(u8, loop, "reduction[s][t] = dot;\n        }\n        barrier();") != null);
    try std.testing.expect(std.mem.indexOf(u8, loop, "            barrier();\n        }") != null);
    try std.testing.expect(std.mem.endsWith(u8, loop, "        barrier();"));
    // The barriers sit outside the s < sbatch loops, so a clamped last batch still pays all of them.
    try std.testing.expectEqual(@as(usize, 7), batchBarriers());
}

test "qwen4 qsa PARTS partitions match the shader's sparse tail and integer lo/hi bounds" {
    const parts = partsSource();
    try std.testing.expect(std.mem.indexOf(u8, parts, "bool sparse = end / RATIO > TOP;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "uint n = sparse ? TOP * RATIO + end % RATIO : end;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "uint lo = part * n / PARTS;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "uint hi = (part + 1u) * n / PARTS;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "const uint nsteps = (hi - lo + 7u) / 8u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "uint j = lo + group + (step0 + s) * 8u;") != null);
    try std.testing.expectEqual(@as(usize, 4), constant("RATIO"));
    try std.testing.expectEqual(@as(usize, 512), constant("TOP"));
    try std.testing.expectEqual(@as(usize, 16), constant("PARTS"));
    // The review's boundary case: end 2055 keeps 2048 + 3 tail keys, and part 15 holds 129 of them.
    const last = Part.of(2055, 15);
    try std.testing.expectEqual(@as(usize, 2051), last.n);
    try std.testing.expectEqual(@as(usize, 1922), last.lo);
    try std.testing.expectEqual(@as(usize, 2051), last.hi);
    try std.testing.expectEqual(@as(usize, 17), last.steps());
    try std.testing.expectEqual(@as(usize, 5), last.batches());
    try std.testing.expectEqual(@as(usize, 35), last.batches() * batchBarriers());
    // its fifth batch is clamped to one step: min(4, nsteps - step0) = 1
    try std.testing.expectEqual(@as(usize, 1), @min(4, last.steps() - 16));
    // Aligned (end % RATIO == 0) sparse rows: 2048 keys, 128 a part, 16 steps in 4 batches, 28 barriers.
    for (0..constant("PARTS")) |part| {
        const aligned = Part.of(2052, part);
        try std.testing.expectEqual(@as(usize, 2048), aligned.n);
        try std.testing.expectEqual(@as(usize, 128), aligned.hi - aligned.lo);
        try std.testing.expectEqual(@as(usize, 28), aligned.batches() * batchBarriers());
    }
}

test "qwen4 qsa PARTS needs at most 35 barriers on any row, every tail residue and part" {
    const ratio = constant("RATIO");
    const top = constant("TOP");
    const parts = constant("PARTS");
    var most_keys: usize = 0;
    var most_barriers: usize = 0;
    var sparse_rows: usize = 0;
    var residues: [4]bool = @splat(false);
    // every dense row up to the threshold, then sparse rows past it with each tail residue several times
    var end: usize = 1;
    while (end <= (top + 1) * ratio + 4 * ratio) : (end += 1) {
        var next_lo: usize = 0;
        for (0..parts) |part| {
            const x = Part.of(end, part);
            // the parts tile 0..n exactly, with no gap or overlap
            try std.testing.expectEqual(next_lo, x.lo);
            next_lo = x.hi;
            most_keys = @max(most_keys, x.hi - x.lo);
            most_barriers = @max(most_barriers, x.batches() * batchBarriers());
        }
        const n = Part.of(end, 0).n;
        try std.testing.expectEqual(n, next_lo);
        try std.testing.expect(n <= top * ratio + ratio - 1);
        if (end / ratio > top) {
            sparse_rows += 1;
            residues[end % ratio] = true;
            try std.testing.expectEqual(top * ratio + end % ratio, n);
        }
    }
    try std.testing.expect(sparse_rows > 0);
    for (residues) |seen| try std.testing.expect(seen);
    // 2051 keys over 16 parts: 129 at most, so 17 steps, 5 batches and 35 barriers, not 4 and 28.
    try std.testing.expectEqual(@as(usize, 129), most_keys);
    try std.testing.expectEqual(@as(usize, 35), most_barriers);
}

test "qwen4 qsa PARTS keeps the per-step tree and the sequential softmax order" {
    const parts = partsSource();
    // Each step's dot lands in its own row: the tree pairs lanes within one step's row only.
    try std.testing.expect(std.mem.indexOf(u8, parts, "reduction[s][t] = dot;") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "for (uint s = 0u; s < sbatch; ++s) {\n                    precise float sum = reduction[s][t] + reduction[s][t + d];") != null);
    // The tree is the same strided 16..1 pairwise form the unbatched loop ran, under precise.
    try std.testing.expect(std.mem.indexOf(u8, parts, "for (uint d = 16u; d != 0u; d >>= 1u)") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "if (lane < d)") != null);
    // the softmax phase applies the batch's steps in order, as the unbatched loop did
    const phase_begin = std.mem.indexOf(u8, parts, "float score = reduction[s][group * 32u];").?;
    const phase = parts[phase_begin..];
    try std.testing.expect(std.mem.indexOf(u8, phase, "float next = max(m, score);") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase, "float old = exp(m - next);") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase, "float e = exp(score - next);") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase, "l = fma(l, old, e);") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase, "out_value[i] = fma(e, widen(values.v[p.at[2] + (key_index[s] * NK + kvh) * HD + lane * 8u + i]), out_value[i] * old);") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase, "m = next;") != null);
}

test "qwen4 qsa PARTS shared memory stays under the 16 KiB cliff" {
    const parts = partsSource();
    // reduction[4][256] = 4 KiB, maxima[8] + totals[8] = 64 B, tile[8][256] = 8 KiB.
    const reduction: usize = 4 * 256 * @sizeOf(f32);
    const maxima: usize = 8 * @sizeOf(f32);
    const totals: usize = 8 * @sizeOf(f32);
    const tile: usize = 8 * 256 * @sizeOf(f32);
    const total = reduction + maxima + totals + tile;
    try std.testing.expectEqual(@as(usize, 4096), reduction);
    try std.testing.expectEqual(@as(usize, 8192), tile);
    try std.testing.expect(total <= 16 * 1024);
    try std.testing.expect(std.mem.indexOf(u8, parts, "shared float maxima[8]") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "shared float totals[8]") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "shared float tile[8][256]") != null);
}

test "qwen4 qsa PARTS keeps each step's dot FMA chain and key index in registers" {
    const parts = partsSource();
    // The dot is the same 8-term fma chain over the row's 128-bit key slice, per step.
    try std.testing.expect(std.mem.indexOf(u8, parts, "for (uint i = 0u; i < 8u; ++i) dot = fma(q[i], widen(keys.v[p.at[1] + (key_index[s] * NK + kvh) * HD + lane * 8u + i]), dot);") != null);
    // key_index is a per-step register array, so the softmax phase reads the step's own key.
    try std.testing.expect(std.mem.indexOf(u8, parts, "uint key_index[4];") != null);
    try std.testing.expect(std.mem.indexOf(u8, parts, "key_index[s] = sparse ? selected.v[p.at[3] + r * IDS + j] : j;") != null);
}
