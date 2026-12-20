//! Live Metal parity of the exact Q4_K kernels: each variant, row count and stride against the oracle at 0 ULP.
const std = @import("std");
const mtl = @import("metal");
const q4k = @import("q4k.zig");
const qk = @import("q4k_kernels.zig");
const fixture = @import("q4k_fixture.zig");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const forward = @import("forward.zig");
const Ref = @import("store.zig").Ref;
const slotAs = @import("q4k_weights.zig").slotAs;

pub const Mismatch = struct { k: u32, n: u32, rows: u32, row: u32, col: u32, want: u16, got: u16 };

pub const Report = struct {
    cases: u32 = 0,
    outputs: u64 = 0,
    mismatches: u64 = 0,
    /// Writes outside `y`'s rows and columns; the stride padding must keep its sentinel.
    strays: u64 = 0,
    first: ?Mismatch = null,
};

const kernel_shapes = [_][2]u32{ .{ 256, 1 }, .{ 256, 37 }, .{ 768, 5 }, .{ 2048, 260 }, .{ 6656, 33 } };
const row_counts = [_]u32{ 1, 2, 3, 4, 5, 7, 8, 9, 13, 32 };
const max_rows = 32;
const sentinel: u16 = 0x7FBF;

/// Associates a live parity weight buffer with the kernels that own its packed interpretation.
pub fn weight(k: *const qk.Kernels, buffer: mtl.Buffer) Ref {
    return .{ .buf = buffer, .q4k = k };
}

/// Runs every shape and row count on `queue`, one command buffer each, counting outputs unlike the oracle's.
pub fn run(a: std.mem.Allocator, dev: mtl.Device, queue: mtl.Queue, k: *const qk.Kernels) !Report {
    var rep: Report = .{};
    var prng = std.Random.DefaultPrng.init(0x6c1a_4e);
    const opts = mtl.ResourceOptions.shared;
    for (kernel_shapes) |sh| {
        const K = sh[0];
        const N = sh[1];
        const xs = K + 32;
        const ys = N + 3;
        const w_len: usize = @intCast(N * q4k.rowBytes(K));
        const wb = try dev.buffer(w_len, opts);
        defer wb.deinit();
        const xb = try dev.buffer(max_rows * xs * 2, opts);
        defer xb.deinit();
        const yb = try dev.buffer(max_rows * ys * 2, opts);
        defer yb.deinit();
        const w = wb.contents()[0..w_len];
        const x = xb.slice(u16, max_rows * xs);
        fixture.fillBlocks(prng.random(), w);
        fixture.fillActs(prng.random(), x);
        const want = try a.alloc(u16, max_rows * ys);
        defer a.free(want);
        for (row_counts) |rows| {
            const args: q4k.Args = .{ .K = K, .N = N, .rows = rows, .x_stride = xs, .y_stride = ys };
            const y = yb.slice(u16, max_rows * ys);
            @memset(y, sentinel);
            @memset(want, sentinel);
            try q4k.project(w, x[0 .. (rows - 1) * xs + K], want[0 .. (rows - 1) * ys + N], args);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            k.project(e, .{ .buf = xb }, weight(k, wb), .{ .buf = yb }, args);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.MuseGlimmerGpuFailed;
            rep.cases += 1;
            for (0..max_rows * ys) |i| {
                const r: u32 = @intCast(i / ys);
                const col: u32 = @intCast(i % ys);
                if (r >= rows or col >= N) {
                    rep.strays += @intFromBool(y[i] != sentinel);
                    continue;
                }
                rep.outputs += 1;
                if (y[i] == want[i]) continue;
                rep.mismatches += 1;
                if (rep.first == null) rep.first = .{ .k = K, .n = N, .rows = rows, .row = r, .col = col, .want = want[i], .got = y[i] };
            }
        }
    }
    return rep;
}

pub const Verify = struct { logits: u32 = 0, nonfinite: u32 = 0, mismatches: u32 = 0 };

fn tiny() config.Config {
    var c = config.Config{ .layers = 2, .hidden = 256, .intermediate = 512, .n_heads = 4, .n_kv = 2, .head_dim = 128, .vocab = 64, .max_pos = 32, .sliding_window = 3, .full_count = 1, .sliding_count = 1 };
    c.is_full[1] = true;
    c.rope_theta[0] = 500000.0;
    return c;
}

/// A two-layer Q4_K model: five tokens decoded one at a time, then verified as one five-row pass.
pub fn decodeVerify(a: std.mem.Allocator, dev: mtl.Device, queue: mtl.Queue, base: *const kernels.Kernels, k: *const qk.Kernels) !Verify {
    const c = tiny();
    const H = c.hidden;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const dense = try dev.buffer((2 * c.vocab * H + (4 * c.layers + 1) * H) * 2, opts);
    defer dense.deinit();
    var prng = std.Random.DefaultPrng.init(0x9e7);
    const d = dense.slice(u16, 2 * c.vocab * H + (4 * c.layers + 1) * H);
    for (d[0 .. 2 * c.vocab * H]) |*v| v.* = q4k.f32ToBf16((prng.random().float(f32) - 0.5) * 0.16);
    for (d[2 * c.vocab * H ..]) |*v| v.* = q4k.f32ToBf16(0.9 + 0.2 * prng.random().float(f32));
    const Q = c.qDim();
    const KV = c.kvDim();
    const I = c.intermediate;
    const shapes = [8][2]usize{ .{ Q, H }, .{ KV, H }, .{ KV, H }, .{ Q, H }, .{ H, Q }, .{ I, H }, .{ I, H }, .{ H, I } };
    var per_layer: usize = 0;
    for (shapes) |nk| per_layer += nk[0] * @as(usize, @intCast(q4k.rowBytes(nk[1])));
    const quant = try dev.buffer(c.layers * per_layer, opts);
    defer quant.deinit();
    fixture.fillBlocksExp(prng.random(), quant.contents()[0 .. c.layers * per_layer], 1, 2);
    const layers = try a.alloc(weights.Layer, c.layers);
    var model: weights.Model = .{ .a = a, .c = c, .embed = .{ .buf = dense }, .lm_head = slotAs(@FieldType(weights.Model, "lm_head"), .{ .buf = dense, .off = c.vocab * H * 2 }), .final_norm = .{ .buf = dense, .off = 2 * c.vocab * H * 2 }, .layers = layers };
    defer model.deinit();
    var qoff: usize = 0;
    var noff: usize = (2 * c.vocab * H + H) * 2;
    for (layers) |*lay| {
        var r: [8]Ref = undefined;
        for (&r, shapes) |*ref, nk| {
            ref.* = .{ .buf = quant, .off = qoff, .q4k = k };
            qoff += nk[0] * @as(usize, @intCast(q4k.rowBytes(nk[1])));
        }
        var n: [4]Ref = undefined;
        for (&n) |*ref| {
            ref.* = .{ .buf = dense, .off = noff };
            noff += H * 2;
        }
        const P = @FieldType(weights.Layer, "q_proj");
        lay.* = .{ .input_norm = n[0], .post_attn_norm = n[1], .pre_ffn_norm = n[2], .post_ffn_norm = n[3], .q_proj = slotAs(P, r[0]), .k_proj = slotAs(P, r[1]), .v_proj = slotAs(P, r[2]), .gate_proj = slotAs(P, r[3]), .o_proj = slotAs(P, r[4]), .mlp_gate = slotAs(P, r[5]), .mlp_up = slotAs(P, r[6]), .mlp_down = slotAs(P, r[7]) };
    }
    std.debug.assert(c.layers * per_layer == qoff);
    var st = try State.init(a, dev, c, .{ .slots = 1, .max_ctx = 16, .ring_size = 8 });
    defer st.deinit();
    var sc = try Scratch.init(dev, &c, 16);
    defer sc.deinit();
    const toks = [_]u32{ 3, 17, 42, 7, 55 };
    var single: [toks.len * 64]f32 = undefined;
    st.reset(0);
    for (toks, 0..) |tok, pos| {
        try sc.load(&st, &.{.{ .slot = 0, .rows = 1 }}, &.{tok});
        try encode(queue, &model, base, &st, &sc, 1);
        @memcpy(single[pos * 64 ..][0..64], sc.logits.slice(f32, 64));
        st.advance(0, 1);
    }
    st.reset(0);
    try sc.load(&st, &.{.{ .slot = 0, .rows = toks.len }}, &toks);
    try encode(queue, &model, base, &st, &sc, toks.len);
    var rep: Verify = .{};
    for (single, sc.logits.slice(f32, toks.len * 64)) |one, many| {
        rep.logits += 1;
        rep.nonfinite += @intFromBool(!std.math.isFinite(one));
        rep.mismatches += @intFromBool(@as(u32, @bitCast(one)) != @as(u32, @bitCast(many)));
    }
    return rep;
}

fn encode(q: mtl.Queue, model: *const weights.Model, base: *const kernels.Kernels, st: *State, sc: *Scratch, rows: u32) !void {
    const cb = q.commandBuffer();
    const e = cb.compute(.serial);
    forward.encode(model, base, st, sc, e, .{ .logits_rows = rows });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MuseGlimmerGpuFailed;
}
