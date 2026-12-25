//! Contract suite for Qwen4 batched Metal GDN and QSA (0-ULP bit-exact vs per-stream + controls).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const Mode = enum { production, bad };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const gdn_batch_shapes = [_]spec.Shape{
    .{ .rows = 8, .n = 256, .k = 128 },
    .{ .rows = 32, .n = 256, .k = 128 },
};

const GdnBatchCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    k_ref: family.metal_gdn.Kernels(mtl),
    bad_r1: ?mtl.Pipeline = null,
    bad_step: ?mtl.Pipeline = null,
    mode: Mode,
    shape: spec.Shape = gdn_batch_shapes[0],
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
    cso_b: rig.Ref = undefined,
    so_b: rig.Ref = undefined,
    cso_r: rig.Ref = undefined,
    so_r: rig.Ref = undefined,

    fn deinit(c: *GdnBatchCase) void {
        c.want_out.deinit(c.a);
        if (c.bad_step) |p| p.deinit();
        if (c.bad_r1) |p| p.deinit();
        c.k_ref.deinit();
        c.rig.deinit();
    }

    pub fn prepare(c: *GdnBatchCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const b = s.rows;
        const p1: family.cuda_gdn.Params = .{ .rows = 1, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 };
        const sz = try family.cuda_gdn.sizes(p1);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var arena = std.heap.ArenaAllocator.init(c.a);
        defer arena.deinit();
        const mem = arena.allocator();
        const p_buf = try mem.alloc(u16, b * (sz.projection / 2));
        const cs_buf = try mem.alloc(u16, b * (sz.conv_state / 2));
        const s_buf = try mem.alloc(f32, b * (sz.state / 4));
        const cw_buf = try mem.alloc(f32, sz.conv_weight / 4);
        const alog_buf = try mem.alloc(f32, sz.scalar / 4);
        const dt_buf = try mem.alloc(f32, sz.scalar / 4);
        const nw_buf = try mem.alloc(f32, sz.norm / 4);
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
        c.got_out = try c.rig.output(b * sz.output);
        c.ref_out = try c.rig.scratch(b * sz.output);
        c.cso_b = try c.rig.scratch(b * sz.conv_state);
        c.so_b = try c.rig.scratch(b * sz.state);
        c.cso_r = try c.rig.scratch(b * sz.conv_state);
        c.so_r = try c.rig.scratch(b * sz.state);
        return true;
    }

    pub fn run(c: *GdnBatchCase) !void {
        const total = c.shape.rows;
        const all_single = c.k_ref.fast_batch_step == null or total >= 16;
        const rps: usize = if (all_single) 1 else 2;
        const b: usize = total / rps;
        const p_seg: family.cuda_gdn.Params = .{ .rows = rps, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 };
        const sz1 = try family.cuda_gdn.sizes(.{ .rows = 1, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 });
        const sz_seg = try family.cuda_gdn.sizes(p_seg);
        var slots: [64]family.metal_gdn.BatchSlot = undefined;
        for (0..b) |i| {
            slots[i] = .{
                .cs = c.cs_r.buf.gpuAddress() + c.cs_r.off + i * sz1.conv_state,
                .s = c.s_r.buf.gpuAddress() + c.s_r.off + i * sz1.state,
                .cso = c.cso_b.buf.gpuAddress() + c.cso_b.off + i * rps * sz1.conv_state,
                .so = c.so_b.buf.gpuAddress() + c.so_b.off + i * rps * sz1.state,
                .row0 = @intCast(i * rps),
                .rows = @intCast(rps),
            };
        }
        const ids = [_]mtl.objc.Id{ c.cs_r.buf.id, c.s_r.buf.id, c.cso_b.buf.id, c.so_b.buf.id };
        const p_all: family.cuda_gdn.Params = .{ .rows = total, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 };
        const V = family.metal_gdn.Kernels(mtl).View;
        const pass = c.rig.begin();
        const saved_r1 = c.k_ref.fast_batch_r1;
        const saved_step = c.k_ref.fast_batch_step;
        if (c.bad_r1) |bp| c.k_ref.fast_batch_r1 = bp;
        if (c.bad_step) |bp| c.k_ref.fast_batch_step = bp;
        defer {
            c.k_ref.fast_batch_r1 = saved_r1;
            c.k_ref.fast_batch_step = saved_step;
        }
        const ok = try c.k_ref.encodeBatch(pass.e, p_all, .{
            V{ .buffer = c.p_r.buf, .offset = c.p_r.off, .len = total * sz1.projection },
            V{ .buffer = c.cw_r.buf, .offset = c.cw_r.off, .len = sz1.conv_weight },
            V{ .buffer = c.alog_r.buf, .offset = c.alog_r.off, .len = sz1.scalar },
            V{ .buffer = c.dt_r.buf, .offset = c.dt_r.off, .len = sz1.scalar },
            V{ .buffer = c.nw_r.buf, .offset = c.nw_r.off, .len = sz1.norm },
            V{ .buffer = c.got_out.buf, .offset = c.got_out.off, .len = total * sz1.output },
        }, slots[0..b], &ids, all_single);
        if (!ok) return error.Qwen4GdnBatchSkipped;
        for (0..b) |i| {
            try c.k_ref.encode(pass.e, p_seg, .{
                V{ .buffer = c.p_r.buf, .offset = c.p_r.off + i * sz_seg.projection, .len = sz_seg.projection },
                V{ .buffer = c.cs_r.buf, .offset = c.cs_r.off + i * sz1.conv_state, .len = sz1.conv_state },
                V{ .buffer = c.s_r.buf, .offset = c.s_r.off + i * sz1.state, .len = sz1.state },
                V{ .buffer = c.cw_r.buf, .offset = c.cw_r.off, .len = sz1.conv_weight },
                V{ .buffer = c.alog_r.buf, .offset = c.alog_r.off, .len = sz1.scalar },
                V{ .buffer = c.dt_r.buf, .offset = c.dt_r.off, .len = sz1.scalar },
                V{ .buffer = c.nw_r.buf, .offset = c.nw_r.off, .len = sz1.norm },
                V{ .buffer = c.ref_out.buf, .offset = c.ref_out.off + i * sz_seg.output, .len = sz_seg.output },
                V{ .buffer = c.cso_r.buf, .offset = c.cso_r.off + i * rps * sz1.conv_state, .len = rps * sz1.conv_state },
                V{ .buffer = c.so_r.buf, .offset = c.so_r.off + i * rps * sz1.state, .len = rps * sz1.state },
            });
        }
        try c.rig.finish(pass);
        if (c.mode == .production) {
            if (!std.mem.eql(u8, c.rig.bytes(c.cso_b, total * sz1.conv_state), c.rig.bytes(c.cso_r, total * sz1.conv_state)))
                return error.Qwen4GdnBatchConvMismatch;
            if (!std.mem.eql(u8, c.rig.bytes(c.so_b, total * sz1.state), c.rig.bytes(c.so_r, total * sz1.state)))
                return error.Qwen4GdnBatchStateMismatch;
        }
        c.want_out.clearRetainingCapacity();
        try c.want_out.resize(c.a, total * (sz1.output / 2));
        @memcpy(std.mem.sliceAsBytes(c.want_out.items), c.rig.bytes(c.ref_out, total * sz1.output));
    }

    pub fn count(c: *GdnBatchCase) usize {
        return c.shape.rows * 2 * 128;
    }
    pub fn reference(c: *GdnBatchCase, want: []f64, mag: []f64) !void {
        for (c.want_out.items, want, mag) |bits, *w, *m| {
            w.* = spec.fromBf16(bits);
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *GdnBatchCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    fn kernel(c: *GdnBatchCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(GdnBatchCase);
        }.v;
        const served: []const spec.Shape = if (c.k_ref.fast_batch_step != null) &gdn_batch_shapes else gdn_batch_shapes[1..];
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .out = .bf16, .served = served },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

const qsa_batch_shapes = [_]spec.Shape{
    .{ .rows = 4, .n = 1024, .k = 16 },
    .{ .rows = 32, .n = 1024, .k = 16 },
};

const QsaBatchCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    geo: family.cuda_attention.Geometry,
    batch_p16: mtl.Pipeline,
    batch_h1: mtl.Pipeline,
    parts_ref: mtl.Pipeline,
    merge_ref: mtl.Pipeline,
    mode: Mode,
    shape: spec.Shape = qsa_batch_shapes[0],
    want_out: std.ArrayList(u16) = .empty,
    q_r: rig.Ref = undefined,
    kc_r: rig.Ref = undefined,
    vc_r: rig.Ref = undefined,
    gp_r: rig.Ref = undefined,
    got_out: rig.Ref = undefined,
    ref_out: rig.Ref = undefined,
    po_r: rig.Ref = undefined,
    pm_r: rig.Ref = undefined,

    fn deinit(c: *QsaBatchCase) void {
        c.want_out.deinit(c.a);
        c.rig.deinit();
        c.merge_ref.deinit();
        c.parts_ref.deinit();
        c.batch_h1.deinit();
        c.batch_p16.deinit();
    }

    pub fn prepare(c: *QsaBatchCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const b = s.rows;
        const kv_len = s.k;
        const h = c.geo.heads;
        const kvh = c.geo.kv;
        const pw = c.geo.projectionWidth();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var arena = std.heap.ArenaAllocator.init(c.a);
        defer arena.deinit();
        const mem = arena.allocator();
        const q_h = try mem.alloc(u16, b * h * 256);
        const kc_h = try mem.alloc(u16, b * kv_len * kvh * 256);
        const vc_h = try mem.alloc(u16, b * kv_len * kvh * 256);
        const gp_h = try mem.alloc(u16, b * pw);
        for (q_h) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (kc_h) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (vc_h) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (gp_h) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        if (fill == .nonfinite) q_h[0] = spec.toBf16(std.math.nan(f32));
        c.q_r = try c.rig.input(std.mem.sliceAsBytes(q_h));
        c.kc_r = try c.rig.input(std.mem.sliceAsBytes(kc_h));
        c.vc_r = try c.rig.input(std.mem.sliceAsBytes(vc_h));
        c.gp_r = try c.rig.input(std.mem.sliceAsBytes(gp_h));
        c.got_out = try c.rig.output(b * h * 256 * 2);
        c.ref_out = try c.rig.scratch(b * h * 256 * 2);
        c.po_r = try c.rig.scratch(h * 16 * 256 * 4);
        c.pm_r = try c.rig.scratch(h * 16 * 2 * 4);
        return true;
    }

    pub fn run(c: *QsaBatchCase) !void {
        const b = c.shape.rows;
        const kv_len = c.shape.k;
        const h = c.geo.heads;
        const kvh = c.geo.kv;
        const pw = c.geo.projectionWidth();
        const kv_bytes = kv_len * kvh * 256 * 2;
        const q_bytes = h * 256 * 2;
        const gp_bytes = pw * 2;
        var streams: [32]family.metal_attention_batch.AttnBatchStream = undefined;
        for (0..b) |i| {
            var nks: [8]u32 = @splat(0);
            nks[0] = @intCast(kv_len);
            streams[i] = .{
                .q = c.q_r.buf.gpuAddress() + c.q_r.off + i * q_bytes,
                .kc = c.kc_r.buf.gpuAddress() + c.kc_r.off + i * kv_bytes,
                .vc = c.vc_r.buf.gpuAddress() + c.vc_r.off + i * kv_bytes,
                .ids = c.q_r.buf.gpuAddress() + c.q_r.off,
                .out = c.got_out.buf.gpuAddress() + c.got_out.off + i * q_bytes,
                .gp = c.gp_r.buf.gpuAddress() + c.gp_r.off + i * gp_bytes,
                .rows = 1,
                .row0 = @intCast(i),
                .ids_stride = 1,
                .nk_sparse = nks,
            };
        }
        const scale: f32 = 0.0625;
        const gate_cfg = [_]i32{ @intCast(pw), 1, 1, 0 };
        const use_h1 = b < 16;
        const ids = [_]mtl.objc.Id{ c.q_r.buf.id, c.kc_r.buf.id, c.vc_r.buf.id, c.gp_r.buf.id, c.got_out.buf.id };
        const pass = c.rig.begin();
        pass.e.useResources(&ids, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        pass.e.setPipeline(if (use_h1) c.batch_h1 else c.batch_p16);
        const n_b: u32 = @intCast(b);
        pass.e.setBytes(std.mem.sliceAsBytes(streams[0..b]), 0);
        pass.e.setBytes(std.mem.asBytes(&n_b), 1);
        pass.e.setBytes(std.mem.asBytes(&scale), 2);
        pass.e.setBytes(std.mem.sliceAsBytes(&gate_cfg), 3);
        const gx = if (use_h1) h else family.metal_attention_batch.groups(c.geo);
        pass.e.dispatchGroups(mtl.Size.of(gx, b, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        const kv_shape = [_]i32{ 1, @intCast(kvh), @intCast(kv_len), 256 };
        const id_shape = [_]i32{ 1, 1 };
        const nk_arr = [_]i32{@intCast(kv_len)};
        const sp_arr = [_]i32{0};
        const MergeArgs = extern struct { rows: u32, heads: u32, parts: u32, proj_w: u32, round_mid: u32, pad0: u32 = 0 };
        const ma: MergeArgs = .{ .rows = 1, .heads = @intCast(h), .parts = 16, .proj_w = @intCast(pw), .round_mid = 1 };
        for (0..b) |i| {
            pass.e.setPipeline(c.parts_ref);
            pass.e.setBuffer(c.q_r.buf, c.q_r.off + i * q_bytes, 0);
            pass.e.setBuffer(c.kc_r.buf, c.kc_r.off + i * kv_bytes, 1);
            pass.e.setBytes(std.mem.sliceAsBytes(&kv_shape), 2);
            pass.e.setBuffer(c.vc_r.buf, c.vc_r.off + i * kv_bytes, 3);
            pass.e.setBuffer(c.q_r.buf, c.q_r.off, 4);
            pass.e.setBytes(std.mem.sliceAsBytes(&id_shape), 5);
            pass.e.setBytes(std.mem.sliceAsBytes(&nk_arr), 6);
            pass.e.setBytes(std.mem.sliceAsBytes(&sp_arr), 7);
            pass.e.setBytes(std.mem.asBytes(&scale), 8);
            pass.e.setBuffer(c.po_r.buf, c.po_r.off, 9);
            pass.e.setBuffer(c.pm_r.buf, c.pm_r.off, 10);
            pass.e.dispatchGroups(mtl.Size.of(h, 1, 16), mtl.Size.of(256, 1, 1));
            pass.e.barrier();
            pass.e.setPipeline(c.merge_ref);
            pass.e.setBuffer(c.po_r.buf, c.po_r.off, 0);
            pass.e.setBuffer(c.pm_r.buf, c.pm_r.off, 1);
            pass.e.setBuffer(c.gp_r.buf, c.gp_r.off + i * gp_bytes, 2);
            pass.e.setBuffer(c.ref_out.buf, c.ref_out.off + i * q_bytes, 3);
            pass.e.setBytes(std.mem.asBytes(&ma), 4);
            pass.e.dispatchGroups(mtl.Size.of(h, 1, 1), mtl.Size.of(256, 1, 1));
            pass.e.barrier();
        }
        try c.rig.finish(pass);
        c.want_out.clearRetainingCapacity();
        try c.want_out.resize(c.a, b * h * 256);
        @memcpy(std.mem.sliceAsBytes(c.want_out.items), c.rig.bytes(c.ref_out, b * q_bytes));
    }

    pub fn count(c: *QsaBatchCase) usize {
        return c.shape.rows * c.geo.heads * 256;
    }
    pub fn reference(c: *QsaBatchCase, want: []f64, mag: []f64) !void {
        for (c.want_out.items, want, mag) |bits, *w, *m| {
            w.* = spec.fromBf16(bits);
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *QsaBatchCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    fn kernel(c: *QsaBatchCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QsaBatchCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .out = .bf16, .served = &qsa_batch_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

const gdn_last_only = @import("metal_qwen4_gdn_last_only.zig");

pub const Suite = struct {
    a: std.mem.Allocator,
    gdn: [2]GdnBatchCase = undefined,
    gdn_made: usize = 0,
    last_only: [gdn_last_only.count]gdn_last_only.Case = undefined,
    last_only_made: usize = 0,
    qsa: [2]QsaBatchCase = undefined,
    qsa_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 batch_gdn " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const text = try family.metal_gdn.source(a, 1, 2, .silu);
                defer a.free(text);
                var k = try family.metal_gdn.Kernels(mtl).loadMetal4(device, text, 1, 2, .silu, device.tensorUnits());
                errdefer k.deinit();
                var bad_r1: ?mtl.Pipeline = null;
                var bad_step: ?mtl.Pipeline = null;
                if (mode == .bad) {
                    const base = family.metal_gdn.fast_source;
                    const needle = "state[j][i] = state[j][i] + kk[i] * delta;";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    const mut = try std.mem.replaceOwned(u8, a, base, needle, "state[j][i] = state[j][i];");
                    defer a.free(mut);
                    const mlib = try mtl.Library.fromSource(device, mut, mtl.CompileOptions.mlx());
                    defer mlib.deinit();
                    bad_r1 = try mtl.Pipeline.init(device, mlib, "qwen4_gdn_batch_r1_split", false);
                    if (k.fast_batch_step != null) bad_step = try mtl.Pipeline.init(device, mlib, "qwen4_gdn_step_batch", false);
                }
                const c = &s.gdn[s.gdn_made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .k_ref = k, .bad_r1 = bad_r1, .bad_step = bad_step, .mode = mode };
                s.gdn_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        inline for (std.enums.values(gdn_last_only.Gate)) |gate| inline for (std.enums.values(gdn_last_only.Mode)) |mode| {
            const label = "metal Qwen4 last_only_gdn " ++ @tagName(gate) ++ " " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const c = &s.last_only[s.last_only_made];
                c.* = try gdn_last_only.initCase(a, device, queue, mode, gate);
                s.last_only_made += 1;
                try out.append(a, c.kernel(label));
            }
        };
        inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 batch_qsa " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const geo: family.cuda_attention.Geometry = .{ .heads = 4, .kv = 1, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 64 };
                const base = try family.metal_attention.source(a, geo);
                defer a.free(base);
                const bsrc = try family.metal_attention_batch.source(a, geo);
                defer a.free(bsrc);
                const use_bsrc = if (mode == .production) try a.dupe(u8, bsrc) else blk: {
                    const needle = "st.out[q4_at] = q4_batch_output_gate(xv, gv, GATE.z);";
                    if (std.mem.indexOf(u8, bsrc, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, bsrc, needle, "st.out[q4_at] = bfloat(xv);");
                };
                defer a.free(use_bsrc);
                const blib = try mtl.Library.fromSource(device, use_bsrc, mtl.CompileOptions.mlx());
                defer blib.deinit();
                const rlib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
                defer rlib.deinit();
                const mlib = try mtl.Library.fromSource(device, family.metal_bf16.source, mtl.CompileOptions.mlx());
                defer mlib.deinit();
                const c = &s.qsa[s.qsa_made];
                c.* = .{
                    .a = a,
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .geo = geo,
                    .batch_p16 = try mtl.Pipeline.init(device, blib, "qwen4_attn_batch_p16", false),
                    .batch_h1 = try mtl.Pipeline.init(device, blib, "qwen4_attn_batch_h1", false),
                    .parts_ref = try mtl.Pipeline.init(device, rlib, "qwen4_attn_parts", false),
                    .merge_ref = try mtl.Pipeline.init(device, mlib, "qwen4_qsa_merge_gated", false),
                    .mode = mode,
                };
                s.qsa_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.qsa[0..s.qsa_made]) |*c| c.deinit();
        for (s.last_only[0..s.last_only_made]) |*c| c.deinit();
        for (s.gdn[0..s.gdn_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
