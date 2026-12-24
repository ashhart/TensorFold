//! Bitwise 0-ULP Metal tree-vs-linear RoPE contracts and precise::pow planted red controls for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const tref = @import("metal_muse_glimmer_tree_ref.zig");

const c = contract.spec;
const g = contract.gates;
const TreeRowMeta = tref.TreeRowMeta;

const base = "muse_glimmer exl3 tree ";
const nan_rule = "bitwise identical to linear kernel including non-finite propagation";
const sums_why = "bitwise identity contract against linear Metal RoPE kernel";
const pos_table = [_]u32{ 0, 1, 13, 127, 1026, 4099, 8197, 16391 };

const RowMeta = extern struct { slot: u32, pos: u32 };
const QkRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, eps: f32, qk_scale: f32, theta: f32 };
const DfQkRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, ring_size: u32, ring_mask: u32, slot: u32, pos0: u32, mode: u32, eps: f32, theta: f32 };

const Kind = enum { qk_rope, df_qk_rope };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    theta: f32,
    ctl_pow: bool = false,
};

const variants = [_]Variant{
    .{ .name = base ++ "qk_rope bitwise theta=10000", .kind = .qk_rope, .theta = 10000.0 },
    .{ .name = base ++ "qk_rope bitwise theta=500000", .kind = .qk_rope, .theta = 500000.0 },
    .{ .name = base ++ "qk_rope bitwise theta=1000000", .kind = .qk_rope, .theta = 1_000_000.0 },
    .{ .name = base ++ "df_qk_rope bitwise theta=10000", .kind = .df_qk_rope, .theta = 10000.0 },
    .{ .name = base ++ "df_qk_rope bitwise theta=500000", .kind = .df_qk_rope, .theta = 500000.0 },
    .{ .name = base ++ "df_qk_rope bitwise theta=1000000", .kind = .df_qk_rope, .theta = 1_000_000.0 },
    .{ .name = base ++ "control: qk_rope precise::pow vs linear", .kind = .qk_rope, .theta = 500000.0, .ctl_pow = true },
    .{ .name = base ++ "control: df_qk_rope precise::pow vs linear", .kind = .df_qk_rope, .theta = 500000.0, .ctl_pow = true },
};

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn fillBf16(rng: std.Random, dst: []u16, scale: f32) void {
    for (dst) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn compileTreePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const fn_name: []const u8 = if (v.kind == .qk_rope) "mg_tree_qk_norm_rope_kv" else "mg_tree_df_qk_norm_rope_kv";
    if (!v.ctl_pow) return rig_.pipeline(device, sources.muse_glimmer_tree, fn_name);
    const needle = "exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta))";
    const repl = "precise::pow(a.theta, -float(2u * tid) / float(a.head_dim))";
    if (std.mem.indexOf(u8, sources.muse_glimmer_tree, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, sources.muse_glimmer_tree, needle, repl);
    defer a.free(mutated);
    return rig_.pipeline(device, mutated, fn_name);
}

fn compileLinearPipe(device: mtl.Device, kind: Kind) !mtl.Pipeline {
    return switch (kind) {
        .qk_rope => rig_.pipeline(device, sources.muse_glimmer_ops, "mg_qk_norm_rope_kv"),
        .df_qk_rope => rig_.pipeline(device, sources.muse_glimmer_dflash2, "mg_df_qk_norm_rope_kv"),
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    lin_rig: rig_.Rig,
    v: Variant,
    tree_pipe: mtl.Pipeline,
    lin_pipe: mtl.Pipeline,
    served_buf: [2]c.Shape = undefined,
    shape: c.Shape = undefined,
    ring_size: u32 = 32,
    n_heads: u32 = 4,
    n_kv: u32 = 1,
    eps: f32 = 1e-6,
    qk_scale: f32 = 3.87,

    h_q: []u16 = &.{},
    h_k: []u16 = &.{},
    h_v: []u16 = &.{},
    h_kw: []u16 = &.{},
    tm: [8]TreeRowMeta = undefined,
    rm: [8]RowMeta = undefined,

    r_in: [4]rig_.Ref = undefined,
    r_out: [3]rig_.Ref = undefined,
    l_in: [4]rig_.Ref = undefined,
    l_out: [3]rig_.Ref = undefined,
    l_dummy: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        const tp = try compileTreePipe(a, device, v);
        errdefer tp.deinit();
        const lp = try compileLinearPipe(device, v.kind);
        errdefer lp.deinit();
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .lin_rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .tree_pipe = tp,
            .lin_pipe = lp,
        };
        // Muse Glimmer RoPE kernels support head_dim=128 (TG=64 = 2 simdgroups x 32 pairs).
        p.served_buf = .{
            .{ .rows = 4, .n = 128, .k = 128 },
            .{ .rows = 8, .n = 128, .k = 128 },
        };
        return p;
    }

    fn drop(p: *Probe) void {
        inline for (.{ "h_q", "h_k", "h_v", "h_kw" }) |f| {
            p.a.free(@field(p, f));
            @field(p, f) = &.{};
        }
        p.rig.reset();
        p.lin_rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.drop();
        p.tree_pipe.deinit();
        p.lin_pipe.deinit();
        p.rig.deinit();
        p.lin_rig.deinit();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > pos_table.len or shape.n != 128 or shape.k != 128) return false;
        p.drop();
        p.shape = shape;
        const rows = shape.rows;
        p.n_heads = if (rows <= 4) 4 else 8;
        p.n_kv = if (rows <= 4) 1 else 2;
        const hd: usize = 128;
        for (0..rows) |r| {
            const pos = pos_table[r];
            p.rm[r] = .{ .slot = 0, .pos = pos };
            p.tm[r] = .{ .slot = 0, .rope_pos = pos, .cache_pos = pos, .anc_mask = (@as(u32, 1) << @intCast(r)) };
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const kv_n = rows * p.n_kv * hd;
        const c_n = p.ring_size * p.n_kv * hd;
        p.h_k = try p.a.alloc(u16, kv_n);
        p.h_v = try p.a.alloc(u16, kv_n);
        fillBf16(rng, p.h_k, 0.5);
        fillBf16(rng, p.h_v, 0.5);

        switch (p.v.kind) {
            .qk_rope => {
                const q_n = rows * p.n_heads * hd;
                p.h_q = try p.a.alloc(u16, q_n);
                fillBf16(rng, p.h_q, 0.5);
                if (fill == .nonfinite) p.h_q[0] = 0x7fc1;
                p.r_out[0] = try p.rig.output(q_n * 2);
                p.r_out[1] = try p.rig.output(c_n * 2);
                p.r_out[2] = try p.rig.output(c_n * 2);
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_k));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_v));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));

                p.l_out[0] = try p.lin_rig.output(q_n * 2);
                p.l_out[1] = try p.lin_rig.output(c_n * 2);
                p.l_out[2] = try p.lin_rig.output(c_n * 2);
                p.l_in[0] = try p.lin_rig.input(std.mem.sliceAsBytes(p.h_k));
                p.l_in[1] = try p.lin_rig.input(std.mem.sliceAsBytes(p.h_v));
                p.l_in[2] = try p.lin_rig.input(std.mem.sliceAsBytes(p.rm[0..rows]));
            },
            .df_qk_rope => {
                p.h_kw = try p.a.alloc(u16, hd);
                fillBf16(rng, p.h_kw, 0.5);
                if (fill == .nonfinite) p.h_k[0] = 0x7fc1;
                p.r_out[0] = try p.rig.output(c_n * 2);
                p.r_out[1] = try p.rig.output(c_n * 2);
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_k));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_v));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_kw));
                p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));

                p.l_out[0] = try p.lin_rig.output(c_n * 2);
                p.l_out[1] = try p.lin_rig.output(c_n * 2);
                p.l_in[0] = try p.lin_rig.input(std.mem.sliceAsBytes(p.h_k));
                p.l_in[1] = try p.lin_rig.input(std.mem.sliceAsBytes(p.h_v));
                p.l_in[2] = try p.lin_rig.input(std.mem.sliceAsBytes(p.h_kw));
                p.l_in[3] = try p.lin_rig.input(std.mem.sliceAsBytes(p.rm[0..rows]));
                p.l_dummy = try p.lin_rig.scratch(hd * 2);
            },
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const c_bytes = p.ring_size * p.n_kv * 128 * 2;
        switch (p.v.kind) {
            .qk_rope => {
                @memcpy(p.rig.bytes(p.r_out[0], p.h_q.len * 2), std.mem.sliceAsBytes(p.h_q));
                @memset(p.rig.bytes(p.r_out[1], c_bytes), 0);
                @memset(p.rig.bytes(p.r_out[2], c_bytes), 0);
            },
            .df_qk_rope => {
                @memset(p.rig.bytes(p.r_out[0], c_bytes), 0);
                @memset(p.rig.bytes(p.r_out[1], c_bytes), 0);
            },
        }
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.tree_pipe);
        switch (p.v.kind) {
            .qk_rope => {
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 0);
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 1);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 2);
                e.setBuffer(p.r_out[1].buf, p.r_out[1].off, 3);
                e.setBuffer(p.r_out[2].buf, p.r_out[2].off, 4);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 5);
                e.setValue(QkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .eps = p.eps, .qk_scale = p.qk_scale, .theta = p.v.theta }, 6);
                e.dispatchGroups(mtl.Size.of(p.n_heads + p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
            .df_qk_rope => {
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 0);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 1);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 2);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 3);
                e.setBuffer(p.r_out[1].buf, p.r_out[1].off, 4);
                e.setBuffer(p.r_in[3].buf, p.r_in[3].off, 5);
                e.setValue(DfQkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .ring_size = p.ring_size, .ring_mask = p.ring_size - 1, .slot = 0, .pos0 = 0, .mode = 0, .eps = p.eps, .theta = p.v.theta }, 6);
                e.dispatchGroups(mtl.Size.of(p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        const rows: u32 = @intCast(p.shape.rows);
        const c_bytes = p.ring_size * p.n_kv * 128 * 2;
        switch (p.v.kind) {
            .qk_rope => {
                @memcpy(p.lin_rig.bytes(p.l_out[0], p.h_q.len * 2), std.mem.sliceAsBytes(p.h_q));
                @memset(p.lin_rig.bytes(p.l_out[1], c_bytes), 0);
                @memset(p.lin_rig.bytes(p.l_out[2], c_bytes), 0);
            },
            .df_qk_rope => {
                @memset(p.lin_rig.bytes(p.l_out[0], c_bytes), 0);
                @memset(p.lin_rig.bytes(p.l_out[1], c_bytes), 0);
            },
        }
        const pass = p.lin_rig.begin();
        const e = pass.e;
        e.setPipeline(p.lin_pipe);
        switch (p.v.kind) {
            .qk_rope => {
                e.setBuffer(p.l_out[0].buf, p.l_out[0].off, 0);
                e.setBuffer(p.l_in[0].buf, p.l_in[0].off, 1);
                e.setBuffer(p.l_in[1].buf, p.l_in[1].off, 2);
                e.setBuffer(p.l_out[1].buf, p.l_out[1].off, 3);
                e.setBuffer(p.l_out[2].buf, p.l_out[2].off, 4);
                e.setBuffer(p.l_in[2].buf, p.l_in[2].off, 5);
                e.setValue(QkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .eps = p.eps, .qk_scale = p.qk_scale, .theta = p.v.theta }, 6);
                e.dispatchGroups(mtl.Size.of(p.n_heads + p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
            .df_qk_rope => {
                e.setBuffer(p.l_dummy.buf, p.l_dummy.off, 0);
                e.setBuffer(p.l_in[0].buf, p.l_in[0].off, 1);
                e.setBuffer(p.l_in[1].buf, p.l_in[1].off, 2);
                e.setBuffer(p.l_in[2].buf, p.l_in[2].off, 3);
                e.setBuffer(p.l_in[2].buf, p.l_in[2].off, 4);
                e.setBuffer(p.l_out[0].buf, p.l_out[0].off, 5);
                e.setBuffer(p.l_out[1].buf, p.l_out[1].off, 6);
                e.setBuffer(p.l_in[3].buf, p.l_in[3].off, 7);
                e.setValue(DfQkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .ring_size = p.ring_size, .ring_mask = p.ring_size - 1, .slot = 0, .pos0 = 0, .mode = 0, .eps = p.eps, .theta = p.v.theta }, 8);
                e.dispatchGroups(mtl.Size.of(p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
        }
        try p.lin_rig.finish(pass);
        return p.lin_rig.outputBytes();
    }

    pub fn count(p: *Probe) usize {
        const c_n = p.ring_size * p.n_kv * 128;
        return switch (p.v.kind) {
            .qk_rope => (p.shape.rows * p.n_heads * 128 + 2 * c_n) * 2,
            .df_qk_rope => (2 * c_n) * 2,
        };
    }

    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0.0);
        @memset(mag, 0.0);
    }

    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        const want = try p.replaced();
        const got = try p.rig.outputBytes();
        if (!std.mem.eql(u8, got, want)) return "tree RoPE bytes differ from linear RoPE kernel";
        if (gate == .nonfinite) {
            var saw_nan = false;
            var i: usize = 0;
            while (i + 1 < got.len) : (i += 2) {
                const bits = std.mem.readInt(u16, got[i..][0..2], .little);
                if ((bits & 0x7fff) > 0x7f80) {
                    saw_nan = true;
                    break;
                }
            }
            if (!saw_nan) return "nonfinite input did not propagate NaN";
        }
        return null;
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .none,
                .depth = noDepth,
                .ops = 0,
                .out = .raw,
                .replaces = if (p.v.kind == .qk_rope) "mg_qk_norm_rope_kv" else "mg_df_qk_norm_rope_kv",
                .nan = .{ .stated = nan_rule },
                .served = &p.served_buf,
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = true, .why = sums_why },
            },
            .ctx = p,
            .vt = &vt_rope,
            .control = if (p.v.ctl_pow) .shapes else null,
        };
    }

    const vt_rope = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
