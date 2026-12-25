//! Contract suite for Qwen4 Metal 3 last_only GDN recurrence (0-ULP vs main qwen4_gdn_chain + planted control).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
pub const Mode = enum { production, bad };
pub const Gate = family.cuda_gdn.Gate;
/// Each output gate with its production case and planted control.
pub const count = std.enums.values(Mode).len * std.enums.values(Gate).len;

fn depthK(s: spec.Shape) usize {
    return s.k;
}

/// Full and partial passes up to TF_QWEN4_WIDE_PROMPT's 128 rows, on both sides of the chain's 16-row window.
const gdn_last_only_shapes = blk: {
    const rows = [_]usize{ 8, 2, 16, 17, 32, 100, 128 };
    var shapes: [rows.len]spec.Shape = undefined;
    for (&shapes, rows) |*s, r| s.* = .{ .rows = r, .n = 256, .k = 128 };
    break :blk shapes;
};

pub const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    k: family.metal_gdn.Kernels(mtl),
    bad_step: ?mtl.Pipeline = null,
    mode: Mode,
    gate: Gate,
    shape: spec.Shape = gdn_last_only_shapes[0],
    want_out: std.ArrayList(u16) = .empty,
    p_r: rig.Ref = undefined,
    cs_r: rig.Ref = undefined,
    s_r: rig.Ref = undefined,
    cw_r: rig.Ref = undefined,
    alog_r: rig.Ref = undefined,
    dt_r: rig.Ref = undefined,
    nw_r: rig.Ref = undefined,
    got_out: rig.Ref = undefined,
    ref_out: rig.Ref = undefined,
    cso_g: rig.Ref = undefined,
    so_g: rig.Ref = undefined,
    cso_r0: rig.Ref = undefined,
    so_r0: rig.Ref = undefined,
    cso_r1: rig.Ref = undefined,
    so_r1: rig.Ref = undefined,

    pub fn deinit(c: *Case) void {
        c.want_out.deinit(c.a);
        if (c.bad_step) |p| p.deinit();
        c.k.deinit();
        c.rig.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const p1: family.cuda_gdn.Params = .{ .rows = 1, .keys = 1, .values = 2, .eps = 1e-6, .gate = c.gate, .row_stride = 0, .weight_flags = 3 };
        const sz1 = try family.cuda_gdn.sizes(p1);
        const chunk_rows = @min(rows, @as(usize, 16));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var arena = std.heap.ArenaAllocator.init(c.a);
        defer arena.deinit();
        const mem = arena.allocator();
        const p_buf = try mem.alloc(u16, rows * (sz1.projection / 2));
        const cs_buf = try mem.alloc(u16, sz1.conv_state / 2);
        const s_buf = try mem.alloc(f32, sz1.state / 4);
        const cw_buf = try mem.alloc(f32, sz1.conv_weight / 4);
        const alog_buf = try mem.alloc(f32, sz1.scalar / 4);
        const dt_buf = try mem.alloc(f32, sz1.scalar / 4);
        const nw_buf = try mem.alloc(f32, sz1.norm / 4);
        for (p_buf) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (cs_buf) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (s_buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
        for (cw_buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;
        for (alog_buf) |*x| x.* = -1.0 - rng.float(f32);
        for (dt_buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
        for (nw_buf) |*x| x.* = 0.5 + rng.float(f32);
        if (fill == .nonfinite) p_buf[0] = spec.toBf16(std.math.nan(f32));
        c.p_r = try c.rig.input(std.mem.sliceAsBytes(p_buf));
        c.cs_r = try c.rig.input(std.mem.sliceAsBytes(cs_buf));
        c.s_r = try c.rig.input(std.mem.sliceAsBytes(s_buf));
        c.cw_r = try c.rig.input(std.mem.sliceAsBytes(cw_buf));
        c.alog_r = try c.rig.input(std.mem.sliceAsBytes(alog_buf));
        c.dt_r = try c.rig.input(std.mem.sliceAsBytes(dt_buf));
        c.nw_r = try c.rig.input(std.mem.sliceAsBytes(nw_buf));
        c.got_out = try c.rig.output(rows * sz1.output);
        c.ref_out = try c.rig.scratch(rows * sz1.output);
        c.cso_g = try c.rig.scratch(sz1.conv_state);
        c.so_g = try c.rig.scratch(sz1.state);
        c.cso_r0 = try c.rig.scratch(chunk_rows * sz1.conv_state);
        c.so_r0 = try c.rig.scratch(chunk_rows * sz1.state);
        c.cso_r1 = try c.rig.scratch(chunk_rows * sz1.conv_state);
        c.so_r1 = try c.rig.scratch(chunk_rows * sz1.state);
        return true;
    }

    pub fn run(c: *Case) !void {
        const rows = c.shape.rows;
        const p1: family.cuda_gdn.Params = .{ .rows = 1, .keys = 1, .values = 2, .eps = 1e-6, .gate = c.gate, .row_stride = 0, .weight_flags = 3 };
        const p_all: family.cuda_gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6, .gate = c.gate, .row_stride = 0, .weight_flags = 3 };
        const sz1 = try family.cuda_gdn.sizes(p1);
        const V = family.metal_gdn.Kernels(mtl).View;
        const pass = c.rig.begin();
        const saved_step = c.k.fast_step;
        if (c.bad_step) |bp| c.k.fast_step = bp;
        defer c.k.fast_step = saved_step;
        try c.k.encodeLastOnly(pass.e, p_all, .{
            V{ .buffer = c.p_r.buf, .offset = c.p_r.off, .len = rows * sz1.projection },
            V{ .buffer = c.cs_r.buf, .offset = c.cs_r.off, .len = sz1.conv_state },
            V{ .buffer = c.s_r.buf, .offset = c.s_r.off, .len = sz1.state },
            V{ .buffer = c.cw_r.buf, .offset = c.cw_r.off, .len = sz1.conv_weight },
            V{ .buffer = c.alog_r.buf, .offset = c.alog_r.off, .len = sz1.scalar },
            V{ .buffer = c.dt_r.buf, .offset = c.dt_r.off, .len = sz1.scalar },
            V{ .buffer = c.nw_r.buf, .offset = c.nw_r.off, .len = sz1.norm },
            V{ .buffer = c.got_out.buf, .offset = c.got_out.off, .len = rows * sz1.output },
            V{ .buffer = c.cso_g.buf, .offset = c.cso_g.off, .len = sz1.conv_state },
            V{ .buffer = c.so_g.buf, .offset = c.so_g.off, .len = sz1.state },
        }, true);
        // Compare against frozen main's legacy qwen4_gdn_chain in 16-row chunks (0-ULP output, conv, and state).
        c.k.fast_step = null;
        var off: usize = 0;
        var chunk_idx: usize = 0;
        var last_cs = c.cso_r0;
        var last_s = c.so_r0;
        var last_n: usize = 0;
        while (off < rows) : (chunk_idx += 1) {
            const n = @min(@as(usize, 16), rows - off);
            const p_chunk: family.cuda_gdn.Params = .{ .rows = n, .keys = 1, .values = 2, .eps = 1e-6, .gate = c.gate, .row_stride = 0, .weight_flags = 3 };
            const even = (chunk_idx % 2) == 0;
            const in_cs = if (chunk_idx == 0) c.cs_r else if (even) c.cso_r1 else c.cso_r0;
            const in_s = if (chunk_idx == 0) c.s_r else if (even) c.so_r1 else c.so_r0;
            const in_cs_off = if (chunk_idx == 0) 0 else (last_n - 1) * sz1.conv_state;
            const in_s_off = if (chunk_idx == 0) 0 else (last_n - 1) * sz1.state;
            const dst_cs = if (even) c.cso_r0 else c.cso_r1;
            const dst_s = if (even) c.so_r0 else c.so_r1;
            try c.k.encode(pass.e, p_chunk, .{
                V{ .buffer = c.p_r.buf, .offset = c.p_r.off + off * sz1.projection, .len = n * sz1.projection },
                V{ .buffer = in_cs.buf, .offset = in_cs.off + in_cs_off, .len = sz1.conv_state },
                V{ .buffer = in_s.buf, .offset = in_s.off + in_s_off, .len = sz1.state },
                V{ .buffer = c.cw_r.buf, .offset = c.cw_r.off, .len = sz1.conv_weight },
                V{ .buffer = c.alog_r.buf, .offset = c.alog_r.off, .len = sz1.scalar },
                V{ .buffer = c.dt_r.buf, .offset = c.dt_r.off, .len = sz1.scalar },
                V{ .buffer = c.nw_r.buf, .offset = c.nw_r.off, .len = sz1.norm },
                V{ .buffer = c.ref_out.buf, .offset = c.ref_out.off + off * sz1.output, .len = n * sz1.output },
                V{ .buffer = dst_cs.buf, .offset = dst_cs.off, .len = n * sz1.conv_state },
                V{ .buffer = dst_s.buf, .offset = dst_s.off, .len = n * sz1.state },
            });
            last_cs = dst_cs;
            last_s = dst_s;
            last_n = n;
            off += n;
        }
        try c.rig.finish(pass);
        if (c.mode == .production) {
            const ref_cs = c.rig.bytes(last_cs, last_n * sz1.conv_state)[(last_n - 1) * sz1.conv_state ..][0..sz1.conv_state];
            const ref_s = c.rig.bytes(last_s, last_n * sz1.state)[(last_n - 1) * sz1.state ..][0..sz1.state];
            if (!std.mem.eql(u8, c.rig.bytes(c.cso_g, sz1.conv_state), ref_cs)) return error.Qwen4GdnLastOnlyConvMismatch;
            if (!std.mem.eql(u8, c.rig.bytes(c.so_g, sz1.state), ref_s)) return error.Qwen4GdnLastOnlyStateMismatch;
        }
        c.want_out.clearRetainingCapacity();
        try c.want_out.resize(c.a, rows * (sz1.output / 2));
        @memcpy(std.mem.sliceAsBytes(c.want_out.items), c.rig.bytes(c.ref_out, rows * sz1.output));
    }

    pub fn count(c: *Case) usize {
        return c.shape.rows * 2 * 128;
    }
    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        for (c.want_out.items, want, mag) |bits, *w, *m| {
            w.* = spec.fromBf16(bits);
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    pub fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .out = .bf16, .served = &gdn_last_only_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

pub fn initCase(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mode: Mode, gate: Gate) !Case {
    const text = try family.metal_gdn.source(a, 1, 2, gate);
    defer a.free(text);
    var k = try family.metal_gdn.Kernels(mtl).loadMetal4(device, text, 1, 2, gate, false);
    errdefer k.deinit();
    if (!k.supportsLastOnly()) return error.Qwen4GdnLastOnlyMissing;
    var bad_step: ?mtl.Pipeline = null;
    if (mode == .bad) {
        const base = family.metal_gdn.fast_source;
        const needle = "state[j][i] = state[j][i] + kk[i] * delta;";
        if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
        const mut = try std.mem.replaceOwned(u8, a, base, needle, "state[j][i] = state[j][i];");
        defer a.free(mut);
        const mlib = try mtl.Library.fromSource(device, mut, mtl.CompileOptions.mlx());
        defer mlib.deinit();
        bad_step = try mtl.Pipeline.init(device, mlib, "qwen4_gdn_step_split", false);
    }
    return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .k = k, .bad_step = bad_step, .mode = mode, .gate = gate };
}
