//! Host serial reference of Looped Qwen3.8's adapter arithmetic, at the engine's rounding points.
const std = @import("std");
const cuda = @import("cuda");
const ref = cuda.kernels.loop_ref;
const dims_of = @import("looped_adapter.zig");
const looped = @import("looped_config.zig");
const schedule = @import("looped_schedule.zig");

/// RMS-norm epsilon of the adapter's norms, and of the workspace entry's RMS match.
pub const eps: f32 = 1e-5;
pub const match_eps: f32 = 1e-6;
/// LoRA targets of a layer: its mixer's four projections, then the MLP's up and down.
pub const targets = 6;
const core_layers = looped.core_end - looped.core_start;
const max_extra = looped.max_passes - 1;
const coda_layers = 12;

/// A product or sum of host sizes, refused rather than wrapped.
fn prod(a: usize, b: usize) error{LoopedSizeOverflow}!usize {
    return std.math.mul(usize, a, b) catch error.LoopedSizeOverflow;
}

fn sum(a: usize, b: usize) error{LoopedSizeOverflow}!usize {
    return std.math.add(usize, a, b) catch error.LoopedSizeOverflow;
}

fn bits(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (b & 0x7f800000 == 0x7f800000 and b & 0x007fffff != 0) return @intCast((b >> 16) | 0x0040);
    return @intCast((b +% (0x7fff + ((b >> 16) & 1))) >> 16);
}

pub const bitsOf = bits;

fn val(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// One core layer's tensors: its mixer and its LoRAs (`lora_b` per extra pass).
const Core = struct {
    mix_a: []f32,
    mix_b: []f32,
    norm: []f32,
    g: [max_extra][]f32,
    dk: [max_extra][]f32,
    lora_a: [targets][]f32,
    lora_b: [max_extra][targets][]f32,
};

pub const Weights = struct {
    arena: std.heap.ArenaAllocator,
    entry_a: []f32,
    entry_b: []f32,
    norm_s: []f32,
    norm_a: []f32,
    gs: [max_extra][]f32,
    gm: [max_extra][]f32,
    core: [core_layers]Core,
    coda_a: [coda_layers][targets][]f32,
    coda_b: [coda_layers][targets][]f32,

    pub fn deinit(w: *Weights) void {
        w.arena.deinit();
    }
};

/// A tensor source: `get(gpa, name, shape)` returns the named FP32 tensor, owned by the caller.
fn fetchTensor(src: anytype, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype, shape: []const usize) ![]f32 {
    var buf: [160]u8 = undefined;
    return src.get(gpa, try std.fmt.bufPrint(&buf, fmt, args), shape);
}

/// `base + pass_row + rem_row`, in that order, FP32.
fn gated(a: std.mem.Allocator, src: anytype, prefix: []const u8, names: [3][]const u8, h: usize, pass_rows: usize, pass: usize, rem: usize, tanh: bool) ![]f32 {
    const base = try fetchTensor(src, a, "{s}{s}", .{ prefix, names[0] }, &.{h});
    defer a.free(base);
    const pt = try fetchTensor(src, a, "{s}{s}", .{ prefix, names[1] }, &.{ pass_rows, h });
    defer a.free(pt);
    const rt = try fetchTensor(src, a, "{s}{s}", .{ prefix, names[2] }, &.{ pass_rows, h });
    defer a.free(rt);
    const out = try a.alloc(f32, h);
    for (out, 0..) |*o, i| {
        @setFloatMode(.strict);
        const g = base[i] + pt[pass * h + i] + rt[rem * h + i];
        o.* = if (tanh) std.math.tanh(g) else g;
    }
    return out;
}

/// One LoRA pair: `a_t` `[in][rank]`; per gate row `b_t` `[rank][out]` = BF16 of `b * ((1 + pass + rem) * scale)`.
fn lora(a: std.mem.Allocator, src: anytype, stem: []const u8, p: dims_of.Proj, rank: usize, scale: f32, pass_rows: ?usize, rows: []const schedule.Rows, a_out: *[]f32, b_out: [][]f32) !void {
    const la = try fetchTensor(src, a, "{s}.lora_a", .{stem}, &.{ rank, p.in });
    defer a.free(la);
    a_out.* = try a.alloc(f32, try prod(p.in, rank));
    for (0..p.in) |i| for (0..rank) |k| {
        a_out.*[i * rank + k] = val(bits(la[k * p.in + i]));
    };
    const lb = try fetchTensor(src, a, "{s}.lora_b", .{stem}, &.{ p.out, rank });
    defer a.free(lb);
    var pd: []f32 = &.{};
    var rd: []f32 = &.{};
    if (pass_rows) |n| {
        pd = try fetchTensor(src, a, "{s}.pass_delta", .{stem}, &.{ n, rank });
        rd = try fetchTensor(src, a, "{s}.rem_delta", .{stem}, &.{ n, rank });
    }
    defer if (pass_rows != null) {
        a.free(pd);
        a.free(rd);
    };
    for (rows, b_out) |r, *slot| {
        slot.* = try a.alloc(f32, try prod(rank, p.out));
        for (0..rank) |k| {
            @setFloatMode(.strict);
            var gate: f32 = 1.0;
            if (pass_rows != null) gate = gate + pd[r.pass * rank + k] + rd[r.rem * rank + k];
            const g = gate * scale;
            for (0..p.out) |j| slot.*[k * p.out + j] = val(bits(lb[j * rank + k] * g));
        }
    }
}

/// Read and fold the adapter for `passes` loops. `src.get(gpa, name, shape)` supplies each tensor.
pub fn load(gpa: std.mem.Allocator, a: looped.Adapter, d: dims_of.Dims, passes: usize, src: anytype) !Weights {
    if (passes < 2 or passes > looped.max_passes) return error.BadLoopCount;
    var w: Weights = undefined;
    w.arena = std.heap.ArenaAllocator.init(gpa);
    errdefer w.arena.deinit();
    const ar = w.arena.allocator();
    const h = d.hidden;
    w.entry_a = try fetchTensor(src, ar, "workspace_entry.entry_a", .{}, &.{ a.entry_rank, 2 * h });
    w.entry_b = try fetchTensor(src, ar, "workspace_entry.entry_b", .{}, &.{ h, a.entry_rank });
    w.norm_s = try fetchTensor(src, ar, "workspace_entry.norm_s.weight", .{}, &.{h});
    w.norm_a = try fetchTensor(src, ar, "workspace_entry.norm_a.weight", .{}, &.{h});
    var rows: [max_extra]schedule.Rows = undefined;
    for (1..passes) |p| rows[p - 1] = .{ .pass = p - 1, .rem = passes - 1 - p };
    for (0..passes - 1) |k| {
        const r = rows[k];
        w.gs[k] = try gated(ar, src, "workspace_entry.", .{ "g_state_base", "g_state_pass", "g_state_rem" }, h, d.pass_rows, r.pass, r.rem, true);
        w.gm[k] = try gated(ar, src, "workspace_entry.", .{ "g_mix_base", "g_mix_pass", "g_mix_rem" }, h, d.pass_rows, r.pass, r.rem, false);
    }
    var pbuf: [6]dims_of.Proj = undefined;
    var stem: [160]u8 = undefined;
    for (0..core_layers) |i| {
        const c = &w.core[i];
        c.mix_a = try fetchTensor(src, ar, "core_steps.{d}.mixer.mix_a", .{i}, &.{ a.mixer_rank, h });
        c.mix_b = try fetchTensor(src, ar, "core_steps.{d}.mixer.mix_b", .{i}, &.{ h, a.mixer_rank });
        c.norm = try fetchTensor(src, ar, "core_steps.{d}.mixer.norm.weight", .{i}, &.{h});
        var prefix: [96]u8 = undefined;
        const pre = try std.fmt.bufPrint(&prefix, "core_steps.{d}.mixer.", .{i});
        for (0..passes - 1) |k| {
            c.g[k] = try gated(ar, src, pre, .{ "gamma", "gamma_pass", "gamma_rem" }, h, d.pass_rows, rows[k].pass, rows[k].rem, false);
            c.dk[k] = try gated(ar, src, pre, .{ "delta_kappa", "dkappa_pass", "dkappa_rem" }, h, d.pass_rows, rows[k].pass, rows[k].rem, false);
        }
        const projs = dims_of.projections(d, (a.core_start + i) % 4 != 3, &pbuf);
        for (projs, 0..) |p, t| {
            var b_ptrs: [max_extra][]f32 = undefined;
            const s = try std.fmt.bufPrint(&stem, "core_steps.{d}.layer.{s}", .{ i, p.name });
            try lora(ar, src, s, p, a.lora_rank, a.loraScale(), d.pass_rows, rows[0 .. passes - 1], &c.lora_a[t], b_ptrs[0 .. passes - 1]);
            for (0..passes - 1) |k| c.lora_b[k][t] = b_ptrs[k];
        }
    }
    for (0..a.coda_lora_layers) |j| {
        const projs = dims_of.projections(d, (a.core_end + j) % 4 != 3, &pbuf);
        for (projs, 0..) |p, t| {
            const s = try std.fmt.bufPrint(&stem, "coda.{d}.{s}", .{ j, p.name });
            var b_one: [1][]f32 = undefined;
            try lora(ar, src, s, p, a.coda_lora_rank, a.loraScale(), null, &.{.{ .pass = 0, .rem = 0 }}, &w.coda_a[j][t], &b_one);
            w.coda_b[j][t] = b_one[0];
        }
    }
    return w;
}

pub const Target = enum(u8) { first, second, third, fourth, up, down };

/// A fault planted on purpose, so a check that must catch it can be shown to (negative controls).
pub const Fault = enum { none, skip_entry, skip_mixer, skip_lora };

pub const Serial = struct {
    gpa: std.mem.Allocator,
    adapter: looped.Adapter,
    d: dims_of.Dims,
    passes: usize,
    w: Weights,
    /// The core's input rows and the last pass's output rows, `rows * hidden` BF16 each.
    anchor: []u16 = &.{},
    prev: []u16 = &.{},
    fault: Fault = .none,
    /// Rows through each part, to show the reference ran: entries, mixers, LoRA terms.
    entries: usize = 0,
    mixers: usize = 0,
    loras: usize = 0,

    pub fn init(gpa: std.mem.Allocator, a: looped.Adapter, d: dims_of.Dims, passes: usize, src: anytype) !Serial {
        return .{ .gpa = gpa, .adapter = a, .d = d, .passes = passes, .w = try load(gpa, a, d, passes, src) };
    }

    pub fn deinit(s: *Serial) void {
        s.w.deinit();
        s.gpa.free(s.anchor);
        s.gpa.free(s.prev);
    }

    fn reserve(s: *Serial, rows: usize) !void {
        const n = try prod(rows, s.d.hidden);
        if (s.anchor.len < n) {
            s.gpa.free(s.anchor);
            s.gpa.free(s.prev);
            s.anchor = &.{};
            s.prev = &.{};
            s.anchor = try s.gpa.alloc(u16, n);
            s.prev = try s.gpa.alloc(u16, n);
        }
    }

    fn row(buf: []const u16, i: usize, n: usize, out: []f32) void {
        for (out[0..n], buf[i * n ..][0..n]) |*o, v| o.* = val(v);
    }

    /// Whether `before` reads or writes the stream for this step (the device glue skips the copies when not).
    pub fn touches(s: *const Serial, st: schedule.Step) bool {
        if (st.role != .core) return false;
        if (st.exec.layer == s.adapter.core_start and st.pass == 0) return true;
        return st.core != null;
    }

    /// What runs before a step's layer, on the host mirrors `h` and `r` (`rows * hidden` each). Returns `pending`.
    pub fn before(s: *Serial, st: schedule.Step, pending_in: bool, rows: usize, h: []u16, r: []const u16) !bool {
        if (!s.touches(st)) return pending_in;
        const n = s.d.hidden;
        const m = try prod(rows, n);
        var pending = pending_in;
        try s.reserve(rows);
        if (st.exec.layer == s.adapter.core_start and st.pass == 0) {
            if (pending) foldRows(h[0..m], r[0..m]);
            @memcpy(s.anchor[0..m], h[0..m]);
            return false;
        }
        const k = st.core.?;
        const rank = s.adapter.mixer_rank;
        const x = try s.gpa.alloc(f32, try sum(try prod(3, n), try prod(2, @max(rank, s.adapter.entry_rank))));
        defer s.gpa.free(x);
        const pf = x[0..n];
        const af = x[n .. 2 * n];
        const out = x[2 * n .. 3 * n];
        const u = x[3 * n ..][0..@max(rank, s.adapter.entry_rank)];
        if (st.entry and s.fault != .skip_entry) {
            const e = s.adapter.entry_rank;
            for (0..rows) |i| {
                row(s.prev, i, n, pf);
                row(s.anchor, i, n, af);
                ref.down(pf, s.w.norm_s, af, s.w.norm_a, s.w.entry_a, e, eps, u[0..e]);
                ref.entry(af, pf, s.w.norm_s, u[0..e], s.w.entry_b, s.w.gs[st.pass - 1], s.w.gm[st.pass - 1], eps, match_eps, out);
                for (h[i * n ..][0..n], out) |*hv, o| hv.* = bits(o);
            }
            s.entries += rows;
        }
        if (st.entry) pending = false;
        if (pending) foldRows(h[0..m], r[0..m]);
        const c = &s.w.core[k];
        if (s.fault == .skip_mixer) return false;
        s.mixers += rows;
        for (0..rows) |i| {
            row(s.prev, i, n, pf);
            row(h, i, n, out);
            ref.down(pf, c.norm, null, c.norm, c.mix_a, rank, eps, u[0..rank]);
            ref.mix(out, u[0..rank], c.mix_b, c.g[st.pass - 1], c.dk[st.pass - 1]);
            for (h[i * n ..][0..n], out) |*hv, o| hv.* = bits(o);
        }
        return false;
    }

    /// What runs after a step: a pass's last core layer saves its output (the stream plus its pending residual).
    pub fn after(s: *Serial, st: schedule.Step, pending_in: bool, rows: usize, h: []u16, r: []const u16) !bool {
        if (st.role != .core or st.exec.layer + 1 != s.adapter.core_end) return pending_in;
        const m = try prod(rows, s.d.hidden);
        try s.reserve(rows);
        if (pending_in) foldRows(h[0..m], r[0..m]);
        @memcpy(s.prev[0..m], h[0..m]);
        return false;
    }

    /// Whether the step carries a LoRA at all.
    pub fn lorad(st: schedule.Step) bool {
        return st.core != null or st.coda != null;
    }

    /// Add a step's LoRA to `out` (`rows` of `n` columns) from input `x`: `bf16(out + bf16(bf16(x @ a_t) @ b_t))`.
    pub fn add(s: *Serial, st: schedule.Step, target: Target, in: usize, n: usize, rows: usize, x: []const u16, out: []u16) !void {
        const t = @backingInt(target);
        var a_t: []const f32 = undefined;
        var b_t: []const f32 = undefined;
        var rank = s.adapter.lora_rank;
        if (st.core) |k| {
            a_t = s.w.core[k].lora_a[t];
            b_t = s.w.core[k].lora_b[st.pass - 1][t];
        } else if (st.coda) |j| {
            a_t = s.w.coda_a[j][t];
            b_t = s.w.coda_b[j][t];
            rank = s.adapter.coda_lora_rank;
        } else return;
        if (s.fault == .skip_lora) return;
        s.loras += rows;
        const buf = try s.gpa.alloc(f32, try sum(try sum(in, n), rank));
        defer s.gpa.free(buf);
        const xf = buf[0..in];
        const of = buf[in..][0..n];
        const tt = buf[in + n ..][0..rank];
        for (0..rows) |i| {
            row(x, i, in, xf);
            row(out, i, n, of);
            ref.loraDown(xf, a_t, rank, tt);
            ref.loraUp(of, 0, n, tt, b_t);
            for (out[i * n ..][0..n], of) |*ov, o| ov.* = bits(o);
        }
    }
};

fn foldRows(h: []u16, r: []const u16) void {
    for (h, r) |*hv, rv| hv.* = bits(val(hv.*) + val(rv));
}

// ---- the device side: the same calls on the engine's buffers, through host mirrors ----

fn download(e: anytype, dst: []u16, src: u64) !void {
    try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, try prod(dst.len, 2), e.stream.handle), "cuMemcpyDtoHAsync");
    try e.stream.synchronize();
}

fn upload(e: anytype, dst: u64, src: []const u16) !void {
    try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, try prod(src.len, 2), e.stream.handle), "cuMemcpyHtoDAsync");
    try e.stream.synchronize();
}

pub fn beforeDev(s: *Serial, e: anytype, st: schedule.Step, pending_in: bool, rows: usize) !bool {
    if (!s.touches(st)) return pending_in;
    const n = try prod(rows, s.d.hidden);
    const both = try s.gpa.alloc(u16, try prod(2, n));
    defer s.gpa.free(both);
    const h = both[0..n];
    const r = both[n..];
    try download(e, h, e.h);
    if (pending_in) try download(e, r, e.r);
    const pending = try s.before(st, pending_in, rows, h, r);
    try upload(e, e.h, h);
    return pending;
}

pub fn afterDev(s: *Serial, e: anytype, st: schedule.Step, pending_in: bool, rows: usize) !bool {
    if (st.role != .core or st.exec.layer + 1 != s.adapter.core_end) return pending_in;
    const n = try prod(rows, s.d.hidden);
    const both = try s.gpa.alloc(u16, try prod(2, n));
    defer s.gpa.free(both);
    const h = both[0..n];
    const r = both[n..];
    try download(e, h, e.h);
    if (pending_in) try download(e, r, e.r);
    const pending = try s.after(st, pending_in, rows, h, r);
    if (pending_in) try upload(e, e.h, h);
    return pending;
}

pub fn addDev(s: *Serial, e: anytype, st: schedule.Step, target: Target, x: u64, in: usize, out: u64, n: usize, rows: usize) !void {
    if (!Serial.lorad(st)) return;
    const xs = try s.gpa.alloc(u16, try prod(rows, in));
    defer s.gpa.free(xs);
    const os = try s.gpa.alloc(u16, try prod(rows, n));
    defer s.gpa.free(os);
    try download(e, xs, x);
    try download(e, os, out);
    try s.add(st, target, in, n, rows, xs, os);
    try upload(e, out, os);
}
