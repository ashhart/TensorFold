//! The host serial reference of the loop: its folding against looped_fold.zig, its gate rows, and its control flow.
const std = @import("std");
const cuda = @import("cuda");
const ref = cuda.kernels.loop_ref;
const serial = @import("looped_serial.zig");
const fold = @import("looped_fold.zig");
const looped = @import("looped_config.zig");
const dims_of = @import("looped_adapter.zig");
const schedule = @import("looped_schedule.zig");
const t = std.testing;

const adapter: looped.Adapter = .{ .core_start = 24, .core_end = 40, .mixer_rank = 8, .entry_rank = 8, .lora_rank = 4, .lora_alpha = 8, .coda_lora_rank = 4, .coda_lora_layers = 12, .t_max = 4 };
const small: dims_of.Dims = .{ .hidden = 64, .intermediate = 96, .q_out = 128, .kv_out = 16, .attn_in = 48, .lin_in = 48, .qkv_out = 80, .gate_out = 8, .pass_rows = 7 };

/// Every tensor from a seeded generator keyed by its name: the same name and shape give the same numbers.
const Synth = struct {
    pub fn get(_: Synth, gpa: std.mem.Allocator, name: []const u8, shape: []const usize) ![]f32 {
        var count: usize = 1;
        for (shape) |d| count *= d;
        var prng = std.Random.DefaultPrng.init(std.hash.Wyhash.hash(7, name));
        const out = try gpa.alloc(f32, count);
        for (out) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.6;
        return out;
    }
};

fn raw(name: []const u8, shape: []const usize) ![]f32 {
    return (Synth{}).get(t.allocator, name, shape);
}

fn bf(x: f32) f32 {
    return @bitCast(@as(u32, serial.bitsOf(x)) << 16);
}

test "looped serial: BF16 rounds to nearest even and keeps NaN" {
    try t.expectEqual(@as(u16, 0x3f80), serial.bitsOf(1.0));
    try t.expectEqual(@as(u16, 0x3f80), serial.bitsOf(@bitCast(@as(u32, 0x3f808000))));
    try t.expectEqual(@as(u16, 0x3f82), serial.bitsOf(@bitCast(@as(u32, 0x3f818000))));
    try t.expectEqual(@as(u16, 0x3f81), serial.bitsOf(@bitCast(@as(u32, 0x3f808001))));
    try t.expect(std.math.isNan(@as(f32, @bitCast(@as(u32, serial.bitsOf(std.math.nan(f32))) << 16))));
}

test "looped serial: a loop count outside 2 to the adapter's most is refused" {
    try t.expectError(error.BadLoopCount, serial.load(t.allocator, adapter, small, 1, Synth{}));
    try t.expectError(error.BadLoopCount, serial.load(t.allocator, adapter, small, 5, Synth{}));
}

test "looped serial: gate rows are (pass - 1, T - 1 - pass), summed base then pass then rem" {
    for ([_]usize{ 2, 3, 4 }) |passes| {
        var w = try serial.load(t.allocator, adapter, small, passes, Synth{});
        defer w.deinit();
        const h = small.hidden;
        const base = try raw("core_steps.5.mixer.gamma", &.{h});
        defer t.allocator.free(base);
        const pt = try raw("core_steps.5.mixer.gamma_pass", &.{ 7, h });
        defer t.allocator.free(pt);
        const rt = try raw("core_steps.5.mixer.gamma_rem", &.{ 7, h });
        defer t.allocator.free(rt);
        for (1..passes) |p| {
            for (0..h) |i| {
                const want = base[i] + pt[(p - 1) * h + i] + rt[(passes - 1 - p) * h + i];
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(w.core[5].g[p - 1][i])));
            }
        }
    }
}

test "looped serial: the independent folding equals looped_fold.zig bit for bit" {
    const passes = 3;
    var w = try serial.load(t.allocator, adapter, small, passes, Synth{});
    defer w.deinit();
    const h = small.hidden;
    // the entry's gates
    const names = [_][]const u8{ "g_state_base", "g_state_pass", "g_state_rem", "g_mix_base", "g_mix_pass", "g_mix_rem" };
    var tabs: [6][]f32 = undefined;
    for (names, 0..) |nm, i| {
        var buf: [64]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "workspace_entry.{s}", .{nm});
        tabs[i] = try raw(full, if (i % 3 == 0) &.{h} else &.{ 7, h });
    }
    defer for (tabs) |x| t.allocator.free(x);
    for (1..passes) |p| {
        var gs: [64]f32 = undefined;
        var gm: [64]f32 = undefined;
        fold.entryGates(.{ tabs[0], tabs[1], tabs[2] }, .{ tabs[3], tabs[4], tabs[5] }, .{ .pass = p - 1, .rem = passes - 1 - p }, &gs, &gm);
        try t.expectEqualSlices(f32, &gs, w.gs[p - 1]);
        try t.expectEqualSlices(f32, &gm, w.gm[p - 1]);
    }
    // a core layer's LoRA (layer 3 of the core is full attention: q_proj), every pass; and a coda layer's
    const stem = "core_steps.3.layer.self_attn.q_proj";
    const la = try raw(stem ++ ".lora_a", &.{ 4, small.hidden });
    defer t.allocator.free(la);
    const lb = try raw(stem ++ ".lora_b", &.{ small.q_out, 4 });
    defer t.allocator.free(lb);
    const pd = try raw(stem ++ ".pass_delta", &.{ 7, 4 });
    defer t.allocator.free(pd);
    const rd = try raw(stem ++ ".rem_delta", &.{ 7, 4 });
    defer t.allocator.free(rd);
    var a_t: [64 * 4]u16 = undefined;
    fold.loraA(la, 4, small.hidden, &a_t);
    for (a_t, w.core[3].lora_a[0]) |want, got| try t.expectEqual(@as(u32, want) << 16, @as(u32, @bitCast(got)));
    for (1..passes) |p| {
        var gates: [4]f32 = undefined;
        fold.loraGates(pd, rd, .{ .pass = p - 1, .rem = passes - 1 - p }, &gates);
        const b_t = try t.allocator.alloc(u16, 4 * small.q_out);
        defer t.allocator.free(b_t);
        fold.loraB(lb, &gates, adapter.loraScale(), small.q_out, b_t);
        for (b_t, w.core[3].lora_b[p - 1][0]) |want, got| try t.expectEqual(@as(u32, want) << 16, @as(u32, @bitCast(got)));
    }
    const cstem = "coda.3.self_attn.q_proj"; // layer 43: full attention
    const ca = try raw(cstem ++ ".lora_a", &.{ 4, small.hidden });
    defer t.allocator.free(ca);
    const cb = try raw(cstem ++ ".lora_b", &.{ small.q_out, 4 });
    defer t.allocator.free(cb);
    var ca_t: [64 * 4]u16 = undefined;
    fold.loraA(ca, 4, small.hidden, &ca_t);
    for (ca_t, w.coda_a[3][0]) |want, got| try t.expectEqual(@as(u32, want) << 16, @as(u32, @bitCast(got)));
    const ones = [_]f32{ 1, 1, 1, 1 };
    const cb_t = try t.allocator.alloc(u16, 4 * small.q_out);
    defer t.allocator.free(cb_t);
    fold.loraB(cb, &ones, adapter.loraScale(), small.q_out, cb_t);
    for (cb_t, w.coda_b[3][0]) |want, got| try t.expectEqual(@as(u32, want) << 16, @as(u32, @bitCast(got)));
}

const rows = 2;
const n = small.hidden;

/// Width of a layer's first projection: the linear mixer's qkv, or full attention's q.
fn projOut(layer: usize) usize {
    return if (layer % 4 != 3) small.qkv_out else small.q_out;
}

/// The fake layer both sides run: a projection of the stream, and a residual of the stream and that projection.
fn fakeProj(s: []const f32, out: []f32) void {
    for (out, 0..) |*o, j| o.* = bf(s[j % n] * 0.25 - s[(j * 7) % n] * 0.0625);
}
fn fakeResidual(layer: usize, s: []const f32, proj: []const f32, r: []f32) void {
    for (r, 0..) |*o, j| o.* = bf(0.125 * s[j] + 0.5 * proj[j % proj.len] + 0.001 * @as(f32, @floatFromInt(layer)));
}

const Lora = struct { a_t: []const f32, b_t: []const f32, rank: usize };

fn loraAt(w: *const serial.Weights, passes: usize, layer: usize, pass: usize) ?Lora {
    if (layer >= adapter.core_start and layer < adapter.core_end and pass > 0) {
        const c = &w.core[layer - adapter.core_start];
        return .{ .a_t = c.lora_a[0], .b_t = c.lora_b[pass - 1][0], .rank = adapter.lora_rank };
    }
    if (layer >= adapter.core_end and layer < adapter.core_end + adapter.coda_lora_layers and passes > 1)
        return .{ .a_t = w.coda_a[layer - adapter.core_end][0], .b_t = w.coda_b[layer - adapter.core_end][0], .rank = adapter.coda_lora_rank };
    return null;
}

/// The loop written straight: layers 0-23, the core `passes` times (anchor, last output, entry, mixers), the coda.
fn straight(w: *const serial.Weights, passes: usize, start: [rows * n]u16) [rows * n]u16 {
    var out: [rows * n]u16 = undefined;
    for (0..rows) |ri| {
        var s: [n]f32 = undefined;
        for (&s, start[ri * n ..][0..n]) |*v, b| v.* = @bitCast(@as(u32, b) << 16);
        var anchor: [n]f32 = undefined;
        var prev: [n]f32 = undefined;
        var u: [8]f32 = undefined;
        var o: [n]f32 = undefined;
        var proj: [small.q_out]f32 = undefined;
        var r: [n]f32 = undefined;
        var tt: [4]f32 = undefined;
        var run: std.ArrayList(struct { layer: usize, pass: usize, ci: ?usize }) = .empty;
        defer run.deinit(t.allocator);
        for (0..24) |l| run.append(t.allocator, .{ .layer = l, .pass = 0, .ci = null }) catch unreachable;
        for (0..passes) |p| for (0..16) |c| run.append(t.allocator, .{ .layer = 24 + c, .pass = p, .ci = c }) catch unreachable;
        for (40..64) |l| run.append(t.allocator, .{ .layer = l, .pass = 0, .ci = null }) catch unreachable;
        for (run.items) |st| {
            if (st.ci) |ci| {
                if (st.pass == 0 and ci == 0) anchor = s;
                if (st.pass > 0) {
                    if (ci == 0) {
                        ref.down(&prev, w.norm_s, &anchor, w.norm_a, w.entry_a, 8, serial.eps, &u);
                        ref.entry(&anchor, &prev, w.norm_s, &u, w.entry_b, w.gs[st.pass - 1], w.gm[st.pass - 1], serial.eps, serial.match_eps, &o);
                        for (&s, o) |*v, x| v.* = bf(x);
                    }
                    const c = &w.core[ci];
                    ref.down(&prev, c.norm, null, c.norm, c.mix_a, 8, serial.eps, &u);
                    o = s;
                    ref.mix(&o, &u, c.mix_b, c.g[st.pass - 1], c.dk[st.pass - 1]);
                    s = o;
                }
            }
            const width = projOut(st.layer);
            fakeProj(&s, proj[0..width]);
            if (loraAt(w, passes, st.layer, st.pass)) |l| {
                ref.loraDown(&s, l.a_t, l.rank, tt[0..l.rank]);
                ref.loraUp(proj[0..width], 0, width, tt[0..l.rank], l.b_t);
            }
            fakeResidual(st.layer, &s, proj[0..width], &r);
            for (&s, r) |*v, x| v.* = bf(v.* + x);
            if (st.ci == 15) prev = s;
        }
        for (out[ri * n ..][0..n], s) |*b, v| b.* = serial.bitsOf(v);
    }
    return out;
}

/// The same loop through `Serial`'s hooks over the engine's schedule, the residual left pending as the engine does.
fn hooked(w_in: *serial.Serial, passes: usize, start: [rows * n]u16) ![rows * n]u16 {
    var lin: [64]bool = undefined;
    for (&lin, 0..) |*l, i| l.* = i % 4 != 3;
    const plan = try schedule.build(adapter, &lin, passes);
    var h = start;
    var r: [rows * n]u16 = @splat(0);
    var pending = false;
    for (plan.slice()) |st| {
        pending = try w_in.before(st, pending, rows, &h, &r);
        if (pending) {
            for (&h, r) |*hv, rv| hv.* = serial.bitsOf(@as(f32, @bitCast(@as(u32, hv.*) << 16)) + @as(f32, @bitCast(@as(u32, rv) << 16)));
            pending = false;
        }
        for (0..rows) |ri| {
            var s: [n]f32 = undefined;
            for (&s, h[ri * n ..][0..n]) |*v, b| v.* = @bitCast(@as(u32, b) << 16);
            const width = projOut(st.exec.layer);
            var proj: [small.q_out]f32 = undefined;
            fakeProj(&s, proj[0..width]);
            var projb: [small.q_out]u16 = undefined;
            for (projb[0..width], proj[0..width]) |*b, v| b.* = serial.bitsOf(v);
            try w_in.add(st, .first, n, width, 1, h[ri * n ..][0..n], projb[0..width]);
            for (proj[0..width], projb[0..width]) |*v, b| v.* = @bitCast(@as(u32, b) << 16);
            var rr: [n]f32 = undefined;
            fakeResidual(st.exec.layer, &s, proj[0..width], &rr);
            for (r[ri * n ..][0..n], rr) |*b, v| b.* = serial.bitsOf(v);
        }
        pending = true;
        pending = try w_in.after(st, pending, rows, &h, &r);
    }
    for (&h, r) |*hv, rv| hv.* = serial.bitsOf(@as(f32, @bitCast(@as(u32, hv.*) << 16)) + @as(f32, @bitCast(@as(u32, rv) << 16)));
    return h;
}

test "looped serial: the hooks over the engine's schedule equal the loop written straight, T = 2, 3 and 4" {
    var start: [rows * n]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(11);
    for (&start) |*b| b.* = serial.bitsOf((prng.random().float(f32) - 0.5) * 4);
    for ([_]usize{ 2, 3, 4 }) |passes| {
        var s = try serial.Serial.init(t.allocator, adapter, small, passes, Synth{});
        defer s.deinit();
        const want = straight(&s.w, passes, start);
        const got = try hooked(&s, passes, start);
        try t.expectEqualSlices(u16, &want, &got);
        // and the adapter does something: the result is not the plain stack's
        var moved = false;
        for (want, 0..) |b, i| {
            if (i >= rows * n) break;
            moved = moved or b != start[i];
        }
        try t.expect(moved);
    }
}
