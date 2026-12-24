//! GLM-5.4's looped MLA kernel source on the host against the lane model: batch, chunk and planted controls.
const std = @import("std");
const glm = @import("glm_cuda");
const mla = glm.loop_mla;
const cases = @import("glm_loop_mla_cases.zig");
const t = std.testing;

extern fn tf_glm_loop_host_attend(control: c_int, q: [*]const f32, qr: [*]const f32, rows: *const anyopaque, keys: [*]const u32, nkeys: [*]const u32, full: [*]const u16, ring: [*]const u16, partial: [*]f32, n: c_uint, heads: c_uint, max_ctx: c_uint, ring_cap: c_uint, window: c_uint, topk: c_uint, scale: f32, dual: c_int) void;
extern fn tf_glm_loop_host_merge(partial: [*]const f32, out: [*]f32, n: c_uint, heads: c_uint, dual: c_int) void;
extern fn tf_glm_loop_host_ring_put(src: [*]const u16, rows: *const anyopaque, ring: [*]u16, n: c_uint, ring_cap: c_uint) void;
extern fn tf_glm_loop_host_exp(x: f32) f32;

/// The kernel source's launch (`control` 0 serves; 1 and 2 are its planted controls) into `out`.
fn source(gpa: std.mem.Allocator, in: mla.Inputs, s: mla.Shape, out: []f32, control: c_int) !void {
    const partial = try gpa.alloc(f32, s.partialFloats());
    defer gpa.free(partial);
    @memset(partial, std.math.nan(f32));
    tf_glm_loop_host_attend(control, in.q_lat.ptr, in.q_rope.ptr, in.rows.ptr, in.keys.ptr, in.nkeys.ptr, in.full.ptr, in.ring.ptr, partial.ptr, s.rows, s.heads, s.max_ctx, s.ring_cap, s.window, s.topk, s.scale, @intFromBool(s.dual));
    tf_glm_loop_host_merge(partial.ptr, out.ptr, s.rows, s.heads, @intFromBool(s.dual));
}

const Run = *const fn (std.mem.Allocator, mla.Inputs, mla.Shape, []f32) anyerror!void;

fn served(gpa: std.mem.Allocator, in: mla.Inputs, s: mla.Shape, out: []f32) anyerror!void {
    return source(gpa, in, s, out, 0);
}

fn modeled(gpa: std.mem.Allocator, in: mla.Inputs, s: mla.Shape, out: []f32) anyerror!void {
    return mla.attend(gpa, in, s, out, .none);
}

fn modeledBatchSpan(gpa: std.mem.Allocator, in: mla.Inputs, s: mla.Shape, out: []f32) anyerror!void {
    return mla.attend(gpa, in, s, out, .batch_span);
}

const scale: f32 = 1.0 / 16.0; // 1 / sqrt(qk_head_dim 256)

/// Six heads (a block's last warp idle) over two slots; rows from the first key to past the window and full picks.
fn batchCase(gpa: std.mem.Allocator, dual: bool) !cases.Case {
    const shape: mla.Shape = .{ .rows = 6, .heads = 6, .max_ctx = 2304, .ring_cap = 128 + 6, .window = 128, .topk = 2048, .dual = dual, .scale = scale };
    const rows = [_]mla.Row{ .{ .slot = 0, .pos = 0 }, .{ .slot = 1, .pos = 40 }, .{ .slot = 0, .pos = 300 }, .{ .slot = 1, .pos = 2200 }, .{ .slot = 0, .pos = 129 }, .{ .slot = 1, .pos = 1500 } };
    const want = [_]u32{ 1, 41, 129, 2048, 0, 777 };
    return cases.make(gpa, 0x6c6f6f70 + @as(u64, @intFromBool(dual)), shape, 2, &rows, &want);
}

fn whole(gpa: std.mem.Allocator, run: Run, c: *const cases.Case) ![]f32 {
    const out = try gpa.alloc(f32, c.shape.outFloats());
    try run(gpa, c.inputs(), c.shape, out);
    return out;
}

/// Every row launched alone, in turn, into one output.
fn rowByRow(gpa: std.mem.Allocator, run: Run, c: *const cases.Case) ![]f32 {
    const out = try gpa.alloc(f32, c.shape.outFloats());
    const per = @as(usize, c.shape.heads) * mla.lat;
    for (0..c.shape.rows) |r| {
        const in, const s = c.alone(@intCast(r));
        try run(gpa, in, s, out[r * per ..][0..per]);
    }
    return out;
}

test "GLM-5.4 CUDA loop MLA source: the kernels' bytes are the lane model's on cycle 0 and on a later pass" {
    for ([_]bool{ false, true }) |dual| {
        var c = try batchCase(t.allocator, dual);
        defer c.deinit();
        const got = try whole(t.allocator, served, &c);
        defer t.allocator.free(got);
        const want = try whole(t.allocator, modeled, &c);
        defer t.allocator.free(want);
        try t.expectEqualSlices(u8, cases.bytes(want), cases.bytes(got));
        // a row with no picks and no window is zero; every other row holds finite, bf16-exact latents
        const per = @as(usize, c.shape.heads) * mla.lat;
        for (got[4 * per ..][0..per]) |x| try t.expectEqual(@as(f32, if (dual) x else 0), x);
        for (got) |x| try t.expect(std.math.isFinite(x) and mla.bf(mla.toBf16(x)) == x);
    }
}

test "GLM-5.4 CUDA loop MLA source: a batch's rows equal each row launched alone (M=1), bit for bit" {
    for ([_]bool{ false, true }) |dual| {
        var c = try batchCase(t.allocator, dual);
        defer c.deinit();
        for ([_]Run{ served, modeled }) |run| {
            const batch = try whole(t.allocator, run, &c);
            defer t.allocator.free(batch);
            const alone = try rowByRow(t.allocator, run, &c);
            defer t.allocator.free(alone);
            try t.expectEqualSlices(u8, cases.bytes(alone), cases.bytes(batch));
        }
    }
}

/// A later pass's chunk: all rows stored then attended (prompt), or each row stored then attended (decode).
fn chunkOut(gpa: std.mem.Allocator, k: *cases.Chunk, ring_cap: u32, prompt: bool) ![]f32 {
    var c = &k.case;
    var s = c.shape;
    s.ring_cap = ring_cap;
    const ring = try gpa.dupe(u16, c.ring[0 .. @as(usize, ring_cap) * mla.width]);
    defer gpa.free(ring);
    const out = try gpa.alloc(f32, s.outFloats());
    errdefer gpa.free(out);
    var in = c.inputs();
    in.ring = ring;
    if (prompt) {
        tf_glm_loop_host_ring_put(k.new_rows.ptr, c.rows.ptr, ring.ptr, s.rows, ring_cap);
        try source(gpa, in, s, out, 0);
        return out;
    }
    const per = @as(usize, s.heads) * mla.lat;
    for (0..s.rows) |r| {
        tf_glm_loop_host_ring_put(k.new_rows[r * mla.width ..].ptr, c.rows[r..].ptr, ring.ptr, 1, ring_cap);
        var one, var one_s = c.alone(@intCast(r));
        one.ring = ring;
        one_s.ring_cap = ring_cap;
        try source(gpa, one, one_s, out[r * per ..][0..per], 0);
    }
    return out;
}

test "GLM-5.4 CUDA loop MLA source: a later pass's prompt chunk equals its rows decoded one by one" {
    const shape: mla.Shape = .{ .rows = 16, .heads = 4, .max_ctx = 1024, .ring_cap = 128 + 16, .window = 128, .topk = 512, .dual = true, .scale = scale };
    try shape.check();
    // from position 200 the window wraps the ring; from 20 it is still filling
    for ([_]u32{ 200, 20 }) |first| {
        var k = try cases.chunk(t.allocator, 0x7072 + first, shape, first, 100);
        defer k.deinit();
        const prompt = try chunkOut(t.allocator, &k, shape.ring_cap, true);
        defer t.allocator.free(prompt);
        const decode = try chunkOut(t.allocator, &k, shape.ring_cap, false);
        defer t.allocator.free(decode);
        try t.expectEqualSlices(u8, cases.bytes(decode), cases.bytes(prompt));
    }
}

test "GLM-5.4 CUDA loop MLA source: ring_put stores row r at its position modulo the ring, as the model does" {
    var k = try cases.chunk(t.allocator, 0x7075, .{ .rows = 16, .heads = 4, .max_ctx = 1024, .ring_cap = 144, .window = 128, .topk = 512, .dual = true, .scale = scale }, 300, 10);
    defer k.deinit();
    const got = try t.allocator.dupe(u16, k.case.ring);
    defer t.allocator.free(got);
    const want = try t.allocator.dupe(u16, k.case.ring);
    defer t.allocator.free(want);
    tf_glm_loop_host_ring_put(k.new_rows.ptr, k.case.rows.ptr, got.ptr, 16, 144);
    mla.ringPut(k.new_rows, k.case.rows, want, 144);
    try t.expectEqualSlices(u16, want, got);
    try t.expect(!std.mem.eql(u16, k.case.ring, got));
}

test "GLM-5.4 CUDA loop MLA source: a million merged columns of random splits are the model's, bit for bit" {
    // BF16 output hides most one-ulp FP32 slips (a reciprocal for a divide): the merge alone, over many columns
    const s: mla.Shape = .{ .rows = 8, .heads = 128, .max_ctx = 1, .ring_cap = 1, .window = 1, .topk = 1, .dual = true, .scale = 1 };
    const partial = try t.allocator.alloc(f32, s.partialFloats());
    defer t.allocator.free(partial);
    const got = try t.allocator.alloc(f32, s.outFloats());
    defer t.allocator.free(got);
    const want = try t.allocator.alloc(f32, s.outFloats());
    defer t.allocator.free(want);
    var prng = std.Random.DefaultPrng.init(0x6d65726765);
    const rand = prng.random();
    for (0..s.rows * s.heads * mla.splits) |i| {
        const sp = partial[i * mla.part ..][0..mla.part];
        const dead = rand.uintLessThan(u8, 8) == 0;
        sp[0] = if (dead) -std.math.inf(f32) else (rand.float(f32) - 0.5) * 60;
        sp[1] = if (dead) 0 else 1 + rand.float(f32) * 2047;
        for (sp[2..]) |*o| o.* = (rand.float(f32) - 0.5) * 2 * sp[1];
    }
    for ([_]bool{ true, false }) |dual| {
        var sd = s;
        sd.dual = dual;
        tf_glm_loop_host_merge(partial.ptr, got.ptr, s.rows, s.heads, @intFromBool(dual));
        for (0..s.rows) |r| for (0..s.heads) |h| {
            mla.mergeHead(partial, sd, @intCast(r), @intCast(h), want[(r * s.heads + h) * mla.lat ..][0..mla.lat]);
        };
        try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)));
    }
}

test "GLM-5.4 CUDA loop MLA source: tf_exp's bits are the model's exp over the whole float range" {
    var prng = std.Random.DefaultPrng.init(0x657870);
    const rng = prng.random();
    for (0..1 << 20) |_| {
        const x = (rng.float(f32) - 0.5) * 230;
        try t.expectEqual(@as(u32, @bitCast(mla.exp(x))), @as(u32, @bitCast(tf_glm_loop_host_exp(x))));
    }
    for ([_]f32{ 0, -0.0, 104, -104, 104.0001, -104.0001, std.math.inf(f32), -std.math.inf(f32), 0x1p-30, -0x1p-30 }) |x|
        try t.expectEqual(@as(u32, @bitCast(mla.exp(x))), @as(u32, @bitCast(tf_glm_loop_host_exp(x))));
}

test "GLM-5.4 CUDA loop MLA source: planted order, weight-rounding, batch-layout and routing faults are each caught" {
    var c = try batchCase(t.allocator, true);
    defer c.deinit();
    const serve = try whole(t.allocator, served, &c);
    defer t.allocator.free(serve);
    const out = try t.allocator.alloc(f32, c.shape.outFloats());
    defer t.allocator.free(out);
    const model = try t.allocator.alloc(f32, c.shape.outFloats());
    defer t.allocator.free(model);
    // each control kernel differs from the served bytes, and equals the model's fault of the same kind
    for ([_]struct { c_int, mla.Fault }{ .{ 1, .reversed_keys }, .{ 2, .p_bf16 } }) |ctl| {
        try source(t.allocator, c.inputs(), c.shape, out, ctl[0]);
        try t.expect(!std.mem.eql(u8, cases.bytes(serve), cases.bytes(out)));
        try mla.attend(t.allocator, c.inputs(), c.shape, model, ctl[1]);
        try t.expectEqualSlices(u8, cases.bytes(model), cases.bytes(out));
    }
    // splits cut from the batch's largest count, not the row's own: the batch no longer equals its rows alone
    const span_batch = try whole(t.allocator, modeledBatchSpan, &c);
    defer t.allocator.free(span_batch);
    const span_alone = try rowByRow(t.allocator, modeledBatchSpan, &c);
    defer t.allocator.free(span_alone);
    try t.expect(!std.mem.eql(u8, cases.bytes(span_alone), cases.bytes(span_batch)));
    // a later pass run as cycle 0 (its window dropped) differs on every row that has one
    var single = c.shape;
    single.dual = false;
    try source(t.allocator, c.inputs(), single, out, 0);
    try t.expect(!std.mem.eql(u8, cases.bytes(serve), cases.bytes(out)));
    // a later pass whose picks hold a key its first pass did not pick (a stale top-k bank) differs
    const keys = try t.allocator.dupe(u32, c.keys);
    defer t.allocator.free(keys);
    const at = 2 * c.shape.topk + 5;
    keys[at] = (keys[at] + 1) % (c.rows[2].pos + 1);
    var stale = c.inputs();
    stale.keys = keys;
    try source(t.allocator, stale, c.shape, out, 0);
    try t.expect(!std.mem.eql(u8, cases.bytes(serve), cases.bytes(out)));
}

test "GLM-5.4 CUDA loop MLA source: a ring with no room for the chunk breaks prompt-decode equality and is refused" {
    const shape: mla.Shape = .{ .rows = 16, .heads = 4, .max_ctx = 1024, .ring_cap = 128 + 16, .window = 128, .topk = 512, .dual = true, .scale = scale };
    var k = try cases.chunk(t.allocator, 0x6c6170, shape, 200, 100);
    defer k.deinit();
    const prompt = try chunkOut(t.allocator, &k, 128, true);
    defer t.allocator.free(prompt);
    const decode = try chunkOut(t.allocator, &k, 128, false);
    defer t.allocator.free(decode);
    try t.expect(!std.mem.eql(u8, cases.bytes(decode), cases.bytes(prompt)));
    var lapped = shape;
    lapped.ring_cap = 128;
    try t.expectError(error.RingLapsChunk, lapped.check());
}
