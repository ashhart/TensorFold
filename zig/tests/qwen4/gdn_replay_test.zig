//! Deferred DeltaNet verify and kept-row replay on the CPU: the split step's outputs, taps and kept states, bit-exact.
const std = @import("std");
const t = std.testing;

extern fn tf_q4_gdn_replay_split_cpu(in: [*]const [*]const u8, out: [*]u8, cso: [*]u8, so: [*]u8, args: *const anyopaque) void;
extern fn tf_q4_gdn_replay_defer_cpu(in: [*]const [*]const u8, out: [*]u8, cso: [*]u8, rec: [*]u8, args: *const anyopaque) void;
extern fn tf_q4_gdn_replay_rows_cpu(frames: [*]u8, rec: [*]const u8, args: *const anyopaque) void;
extern fn tf_q4_gdn_replay_layout(at: c_uint) usize;

/// gdn_fast.metal's Qwen4GdnFastArgs.
const FastArgs = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    is_sigmoid: u32,
    norm_round: u32,
    conv_round: u32,
    eps: f32,
    last_only: u32,
    state_stride: u64,
};
/// gdn_fast_replay.metal's Qwen4GdnReplayArgs (metal_gdn_replay.zig's Args).
const ReplayArgs = extern struct {
    src: u64,
    dst: u64,
    layer_off: [32]u32,
    layers: u32,
    rows: u32,
    nk: u32,
    nv: u32,
};

test "Qwen4 GDN deferred args: the kernels read both argument structs at the offsets Zig writes them, on every target" {
    const want = [_]usize{ @sizeOf(FastArgs), @offsetOf(FastArgs, "state_stride"), @sizeOf(ReplayArgs), @offsetOf(ReplayArgs, "dst"), @offsetOf(ReplayArgs, "layer_off"), @offsetOf(ReplayArgs, "nv") };
    for (want, 0..) |w, i| try t.expectEqual(w, tf_q4_gdn_replay_layout(@intCast(i)));
}

const nk = 2;
const nv = 4;
const dk = 128;
const dv = 128;
const channels = (2 * nk + nv) * dk;
const width = channels + nv * dv + 2 * nv;
const state_len = nv * dv * dk;
const state_bytes = state_len * 4;
const taps = 3 * channels;
const row_bytes = 16384;
const layer_bytes = 16 * row_bytes;
const max_rows = 16;

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// One layer's verify inputs: projections for `max_rows` rows, conv taps, state and weights.
const Layer = struct {
    p: [max_rows * width]u16,
    cs: [taps]u16,
    s: [state_len]f32 align(16),
    cw: [channels * 4]f32 align(16),
    alog: [nv]f32,
    dt: [nv]f32,

    fn make(l: *Layer, seed: u64) void {
        var random = std.Random.DefaultPrng.init(seed);
        const r = random.random();
        for (&l.p) |*v| v.* = bf16(r.float(f32) * 2 - 1);
        for (&l.cs) |*v| v.* = bf16(r.float(f32) * 2 - 1);
        for (&l.s) |*v| v.* = (r.float(f32) * 2 - 1) * 0.25;
        for (&l.cw) |*v| v.* = (r.float(f32) * 2 - 1) * 0.5;
        for (&l.alog, &l.dt) |*x, *y| {
            x.* = r.float(f32) - 0.5;
            y.* = r.float(f32) - 0.5;
        }
    }

    fn inputs(l: *const Layer) [6][*]const u8 {
        return .{ std.mem.sliceAsBytes(&l.p).ptr, std.mem.sliceAsBytes(&l.cs).ptr, std.mem.sliceAsBytes(&l.s).ptr, std.mem.sliceAsBytes(&l.cw).ptr, std.mem.asBytes(&l.alog), std.mem.asBytes(&l.dt) };
    }
};

/// What a verify leaves: pre-norm outputs, each row's conv taps and, for the split step, each row's state.
const Pass = struct {
    out: [max_rows * nv * dv]u16,
    cso: [max_rows * taps]u16,
    so: [max_rows * state_len]f32 align(16),

    fn fill(p: *Pass, byte: u8) void {
        @memset(std.mem.asBytes(p), byte);
    }
};

fn fastArgs(rows: usize, variant: [2]u32) FastArgs {
    return .{ .nk = nk, .nv = nv, .rows = @intCast(rows), .is_sigmoid = variant[0], .norm_round = 1, .conv_round = variant[1], .eps = 1e-6, .last_only = 0, .state_stride = 0 };
}

fn split(l: *const Layer, rows: usize, variant: [2]u32, pass: *Pass) void {
    const in = l.inputs();
    const args = fastArgs(rows, variant);
    tf_q4_gdn_replay_split_cpu(&in, std.mem.sliceAsBytes(&pass.out).ptr, std.mem.sliceAsBytes(&pass.cso).ptr, std.mem.sliceAsBytes(&pass.so).ptr, &args);
}

fn deferred(l: *const Layer, rows: usize, variant: [2]u32, pass: *Pass, rec: []u8) void {
    const in = l.inputs();
    const args = fastArgs(rows, variant);
    tf_q4_gdn_replay_defer_cpu(&in, std.mem.sliceAsBytes(&pass.out).ptr, std.mem.sliceAsBytes(&pass.cso).ptr, rec.ptr, &args);
}

const variants = [_][2]u32{ .{ 0, 0 }, .{ 1, 1 } };

test "Qwen4 GDN deferred verify: outputs and every row's conv taps are the split step's, and no state is stored" {
    const a = t.allocator;
    const l = try a.create(Layer);
    defer a.destroy(l);
    l.make(0x5e1);
    const want = try a.create(Pass);
    defer a.destroy(want);
    const got = try a.create(Pass);
    defer a.destroy(got);
    const rec = try a.alloc(u8, layer_bytes);
    defer a.free(rec);
    for (variants) |variant| for ([_]usize{ 1, 2, 3, 5, 16 }) |rows| {
        want.fill(0);
        got.fill(0);
        @memset(std.mem.sliceAsBytes(&got.so), 0xa5);
        split(l, rows, variant, want);
        deferred(l, rows, variant, got, rec);
        try t.expect(std.mem.indexOfNone(u16, want.out[0 .. rows * nv * dv], &.{0}) != null);
        try t.expectEqualSlices(u16, &want.out, &got.out);
        try t.expectEqualSlices(u16, &want.cso, &got.cso);
        for (std.mem.sliceAsBytes(&got.so)) |byte| try t.expectEqual(@as(u8, 0xa5), byte);
    };
}

/// Two layers' records and split-step states, as one verify of `rows` rows over a two-layer model leaves them.
const Model = struct {
    layers: [2]Layer,
    want: [2]Pass,
    rec: [2 * layer_bytes]u8,

    fn make(a: std.mem.Allocator, rows: usize, variant: [2]u32) !*Model {
        const m = try a.create(Model);
        const scratch = try a.create(Pass);
        defer a.destroy(scratch);
        for (&m.layers, &m.want, 0..) |*l, *w, i| {
            l.make(0x5e2 + i);
            w.fill(0);
            split(l, rows, variant, w);
            deferred(l, rows, variant, scratch, m.rec[i * layer_bytes ..][0..layer_bytes]);
        }
        return m;
    }
};

/// Frame bytes: two frames of two layers' states at uneven offsets inside each, the rest a sentinel.
const frame_bytes = 2 * state_bytes + 96;
const layer_off = [2]u32{ 32, 64 + state_bytes };
const src_frame = 16;
const dst_frame = 16 + frame_bytes;

fn frames(a: std.mem.Allocator, m: *const Model, src: u64) ![]align(16) u8 {
    const f = try a.alignedAlloc(u8, .@"16", 16 + 2 * frame_bytes + 16);
    @memset(f, 0x5a);
    for (&m.layers, layer_off) |*l, off| @memcpy(f[src + off ..][0..state_bytes], std.mem.sliceAsBytes(&l.s));
    return f;
}

fn replayArgs(src: u64, dst: u64, rows: usize) ReplayArgs {
    var out: ReplayArgs = .{ .src = src, .dst = dst, .layer_off = @splat(0), .layers = 2, .rows = @intCast(rows), .nk = nk, .nv = nv };
    out.layer_off[0] = layer_off[0];
    out.layer_off[1] = layer_off[1];
    return out;
}

/// Whether a replay left the split step's state after the last kept row in each layer, and every other byte as before.
fn kept(f: []const u8, before: []const u8, m: *const Model, dst: u64, rows: usize) bool {
    for (&m.want, layer_off) |*w, off| {
        const want = std.mem.sliceAsBytes(w.so[(rows - 1) * state_len ..][0..state_len]);
        if (!std.mem.eql(u8, want, f[dst + off ..][0..state_bytes])) return false;
    }
    for (f, before, 0..) |x, y, at| {
        const in_state = for (layer_off) |off| {
            if (at >= dst + off and at < dst + off + state_bytes) break true;
        } else false;
        if (!in_state and x != y) return false;
    }
    return true;
}

test "Qwen4 GDN deferred replay: k kept rows give the split step's state after row k-1 in every layer" {
    const a = t.allocator;
    for (variants) |variant| {
        const m = try Model.make(a, max_rows, variant);
        defer a.destroy(m);
        for (1..max_rows + 1) |rows| {
            for ([_]u64{ dst_frame, src_frame }) |dst| {
                const f = try frames(a, m, src_frame);
                defer a.free(f);
                const before = try a.dupe(u8, f);
                defer a.free(before);
                const args = replayArgs(src_frame, dst, rows);
                tf_q4_gdn_replay_rows_cpu(f.ptr, &m.rec, &args);
                try t.expect(kept(f, before, m, dst, rows));
            }
        }
    }
}

test "Qwen4 GDN deferred replay: a short verify's record replays its own rows" {
    const a = t.allocator;
    const m = try Model.make(a, 5, .{ 0, 1 });
    defer a.destroy(m);
    for (1..6) |rows| {
        const f = try frames(a, m, src_frame);
        defer a.free(f);
        const before = try a.dupe(u8, f);
        defer a.free(before);
        const args = replayArgs(src_frame, dst_frame, rows);
        tf_q4_gdn_replay_rows_cpu(f.ptr, &m.rec, &args);
        try t.expect(kept(f, before, m, dst_frame, rows));
    }
}

test "Qwen4 GDN deferred replay: a gate one ulp off, a skipped row or a rounded base is caught" {
    const a = t.allocator;
    const m = try Model.make(a, 4, .{ 0, 0 });
    defer a.destroy(m);
    const rec = try a.alloc(u8, m.rec.len);
    defer a.free(rec);
    const Fault = enum { none, beta_ulp, skip_row, bf16_base };
    for (std.enums.values(Fault)) |fault| {
        const f = try frames(a, m, src_frame);
        defer a.free(f);
        const before = try a.dupe(u8, f);
        defer a.free(before);
        @memcpy(rec, &m.rec);
        var args = replayArgs(src_frame, dst_frame, 4);
        switch (fault) {
            .beta_ulp => {
                const beta: *align(1) u32 = @ptrCast(&rec[2 * row_bytes + 12288 + 4 * 4 + 8]);
                beta.* +%= 1;
            },
            .skip_row => {
                @memcpy(rec[row_bytes..][0..row_bytes], rec[2 * row_bytes ..][0..row_bytes]);
                args.rows = 3;
            },
            .none => {},
            .bf16_base => {
                const s = std.mem.bytesAsSlice(u32, f[src_frame + layer_off[0] ..][0..state_bytes]);
                for (s) |*v| v.* &= 0xffff0000;
            },
        }
        if (fault == .bf16_base) @memcpy(before, f);
        tf_q4_gdn_replay_rows_cpu(f.ptr, rec.ptr, &args);
        try t.expectEqual(fault == .none, kept(f, before, m, dst_frame, 4));
    }
}
