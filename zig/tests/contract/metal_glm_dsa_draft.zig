//! GLM DSA drafter and solo-head production stages in the ordinary guarded Metal contract runner.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
pub const W = 256;
pub const N = 33;
pub const Kind = enum { tap, ring, embed, gemm, q4, norm, conv, residual, silu, kv, qkv, attention, walk, native_embed, head, combine, pick, confidence, native_norm, native_silu, native_gather };
pub const symbols = [_][]const u8{ "df2_tap_win", "df2_tap_ring", "df2_embed_bf16", "df2_bf16_gemm", "df2_q4_gemm", "df2_rmsnorm", "df2_conv2", "df2_conv2_resid_norm", "df2_silu_mul", "df2_kv_append", "df2_qkv_prep", "df2_attend", "df2_walk", "glm_embed_bf16", "glm_lmhead_q4_gemv", "glm_moe_combine_add", "glm_argmax_solo", "glm_argmax_solo_conf", "glm_add_rms", "glm_silu_mul", "glm_gather" };
pub const Norm = extern struct { rows: u32, width: u32, pad0: u32 = 0, pad1: u32 = 0, eps: f32 = 1e-6 };
pub const Conv = extern struct { rows: u32, width: u32, block: u32 = 8, groups: u32 = 4, branch: u32 = 0, pad0: u32 = 0 };
pub const ConvNorm = extern struct { rows: u32, width: u32, block: u32 = 8, groups: u32 = 4, branch: u32 = 1, pad0: u32 = 0, eps: f32 = 1e-6 };
pub const Kv = extern struct { rows: u32, layers: u32 = 2, kv_heads: u32 = 1, pos0: u32 = 63, ring: u32 = 64, stride_kv: u32 = 512, pad0: u32 = 0, pad1: u32 = 0, eps: f32 = 1e-6, theta: f32 = 10000 };
pub const Prep = extern struct { rows: u32, heads: u32 = 8, kv_heads: u32 = 1, pos0: u32 = 63, ring: u32 = 64, qkv_stride: u32 = 1280, pad0: u32 = 0, pad1: u32 = 0, eps: f32 = 1e-6, theta: f32 = 10000 };
pub const Attn = extern struct { rows: u32, pos0: u32 = 1022, heads: u32 = 8, kv_heads: u32 = 1, blocks: u32, first: u32 = 3, hi: u32, window: u32 = 512, ring: u32 = 1024, floor_pos: u32 = 0, scale: f32 = 0.08838834764831845 };
pub const Entry = extern struct { token: u32, score: f32 };
pub const TopRow = extern struct { nonfinite: u32 = 0, count: u32 = 2, entries: [16]Entry };
pub const Walk = extern struct { slots: u32, rank: u32 = 256, top: u32 = 2, vocab: u32 = 8, edge_w: f32 = 0.25 };
pub fn raw(kind: Kind) bool {
    return kind == .walk or kind == .pick or kind == .confidence;
}
pub fn floating(kind: Kind) bool {
    return kind == .native_embed or kind == .head or kind == .combine or kind == .native_norm or kind == .native_silu or kind == .native_gather;
}
fn depth(_: c.Shape) usize {
    return 1024;
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    bad: bool,
    name: []const u8,
    pipe: ?mtl.Pipeline = null,
    auxiliary: ?mtl.Pipeline = null,
    rows: usize = 0,
    x: rig_.Ref = undefined,
    xf: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    extra: rig_.Ref = undefined,
    base: rig_.Ref = undefined,
    nw: rig_.Ref = undefined,
    ids: rig_.Ref = undefined,
    table: rig_.Ref = undefined,
    out: [3]rig_.Ref = undefined,
    lens: [3]usize = @splat(0),
    made: usize = 0,
    pack: rig_.Ref = undefined,
    scales: rig_.Ref = undefined,
    pm: rig_.Ref = undefined,
    pl: rig_.Ref = undefined,
    po: rig_.Ref = undefined,
    bounds_: std.ArrayList(f64) = .empty,
    pub fn deinit(p: *Probe) void {
        if (p.pipe) |pipe| pipe.deinit();
        if (p.auxiliary) |pipe| pipe.deinit();
        p.bounds_.deinit(p.a);
        p.rig.deinit();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = .{ .name = p.name, .accum = if (raw(p.kind) or p.kind == .tap or p.kind == .ring or p.kind == .embed or p.kind == .native_embed) .none else .f32, .out = if (raw(p.kind)) .raw else if (floating(p.kind)) .f32 else .bf16, .depth = depth, .ops = 32, .mids = 4, .served = &.{ .{ .rows = 1, .n = W, .k = W }, .{ .rows = 2, .n = W, .k = W }, .{ .rows = 8, .n = W, .k = W }, .{ .rows = 9, .n = W, .k = W }, .{ .rows = 17, .n = W, .k = W } }, .nan = if (raw(p.kind)) .{ .stated = "Selector comparisons use ordered greater-than; the scalar walk checks IDs and confidence separately" } else .propagate, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Stage references include declared BF16 nodes; these panels do not claim a narrower-accumulator discriminator" } }, .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null };
    }
    const vt = g.hooks(Probe);
    pub fn values(p: *Probe, comptime T: type, b: rig_.Ref, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.rig.bytes(b, n * @sizeOf(T))));
    }
    fn input(p: *Probe, comptime T: type, n: usize, random: std.Random) !rig_.Ref {
        const data = try p.a.alloc(T, n);
        defer p.a.free(data);
        for (data) |*v| {
            const f: f32 = @as(f32, @floatFromInt(random.intRangeAtMost(i8, -16, 16))) / 16;
            v.* = if (T == u16) c.toBf16(f) else f;
        }
        return p.rig.input(std.mem.sliceAsBytes(data));
    }
    fn output(p: *Probe, n: usize) !void {
        p.out[p.made] = try p.rig.output(n);
        p.lens[p.made] = n;
        p.made += 1;
    }
    fn native(p: *Probe) bool {
        return @backingInt(p.kind) >= @backingInt(Kind.native_embed);
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n != W or s.k != W) return false;
        p.rig.reset();
        p.rows = s.rows;
        p.made = 0;
        p.lens = @splat(0);
        if (p.pipe == null) {
            const text = if (p.native()) sources.glm_dsa_glue else sources.glm_dsa_dflash2;
            p.pipe = try rig_.pipeline(p.rig.device, text, symbols[@backingInt(p.kind)]);
            if (p.kind == .q4 or p.kind == .head) p.auxiliary = try rig_.pipeline(p.rig.device, text, if (p.kind == .head) "glm_quant_lmhead_q4" else "df2_quant_q4");
            if (p.kind == .attention) p.auxiliary = try rig_.pipeline(p.rig.device, text, "df2_attend_merge");
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        p.x = try p.input(u16, s.rows * 1280, random);
        p.xf = try p.input(f32, s.rows * 2 * W, random);
        p.w = try p.input(u16, N * W, random);
        p.extra = try p.input(u16, @max(1024 * 128, 8 * W), random);
        p.base = try p.input(u16, 4 * W, random);
        p.nw = try p.input(u16, W, random);
        p.ids = try p.input(f32, s.rows, random);
        for (p.values(u32, p.ids, s.rows), 0..) |*v, i| v.* = @intCast(i % 8);
        if (fill == .nonfinite) {
            p.values(u16, p.x, s.rows * 1280)[0] = 0x7fc0;
            p.values(f32, p.xf, s.rows * 2 * W)[0] = std.math.nan(f32);
            if (p.kind == .embed or p.kind == .native_embed) p.values(u16, p.extra, 1024 * 128)[0] = 0x7fc0;
        }
        if (p.kind == .walk) {
            const rows = try p.a.alloc(TopRow, s.rows);
            defer p.a.free(rows);
            for (rows, 0..) |*row, i| {
                row.* = .{ .entries = @splat(.{ .token = 0xffffffff, .score = -std.math.inf(f32) }) };
                row.entries[0] = .{ .token = @intCast((i + 1) % 8), .score = 0 };
                row.entries[1] = .{ .token = @intCast((i + 2) % 8), .score = -0.5 };
            }
            p.table = try p.rig.input(std.mem.sliceAsBytes(rows));
            try p.output((s.rows + 1) * 4);
            try p.output(s.rows * 4);
        } else if (p.kind == .pick or p.kind == .confidence) {
            try p.output(s.rows * 4);
            if (p.kind == .confidence) try p.output(s.rows * 4);
        } else if (p.kind == .tap or p.kind == .ring) {
            try p.output((if (p.kind == .ring) @as(usize, 64) else s.rows) * 3 * W * 2);
        } else if (p.kind == .kv) {
            try p.output(2 * 64 * 128 * 2);
            try p.output(2 * 64 * 128 * 2);
        } else if (p.kind == .qkv) {
            try p.output(s.rows * 8 * 128 * 2);
            try p.output(64 * 128 * 2);
            try p.output(64 * 128 * 2);
        } else if (p.kind == .attention) {
            try p.output(s.rows * 8 * 128 * 2);
            const blocks = (1022 + s.rows + 127) / 128 - 3;
            p.pm = try p.rig.scratch(8 * s.rows * blocks * 4);
            p.pl = try p.rig.scratch(8 * s.rows * blocks * 4);
            p.po = try p.rig.scratch(8 * s.rows * blocks * 128 * 4);
        } else if (p.kind == .residual) {
            try p.output(s.rows * W * 2);
            try p.output(s.rows * W * 2);
        } else if (p.kind == .native_norm) {
            try p.output(s.rows * W * 4);
            try p.output(s.rows * W * 4);
        } else try p.output(s.rows * (if (p.kind == .gemm or p.kind == .q4 or p.kind == .head) @as(usize, N) else W) * (if (floating(p.kind)) @as(usize, 4) else 2));
        if (p.kind == .q4 or p.kind == .head) {
            p.pack = try p.rig.scratch(N * (W / 32) * 16);
            p.scales = try p.rig.scratch(N * (W / 32) * 2);
        }
        return true;
    }
    pub fn bind(e: mtl.ComputeEncoder, index: usize, b: rig_.Ref) void {
        e.setBuffer(b.buf, b.off, index);
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        const r: u32 = @intCast(p.rows);
        var out = p.out[0];
        if (p.bad) out.off += 4;
        e.setPipeline(p.pipe.?);
        switch (p.kind) {
            .tap => {
                bind(e, 0, p.xf);
                e.setValue([4]u32{ r, W, 3, 1 }, 1);
                bind(e, 2, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .ring => {
                bind(e, 0, p.xf);
                e.setValue([8]u32{ r, W, 3, 1, 63, 64, 0, 0 }, 1);
                bind(e, 2, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .embed, .native_embed => {
                bind(e, 0, p.ids);
                bind(e, 1, p.extra);
                if (p.kind == .native_embed) e.setValue(@import("tensorfold").glm_dsa.kernels.GlueArgs{ .width = W, .x_stride = W, .y_stride = W }, 2) else e.setValue([4]u32{ r, W, W, 0 }, 2);
                bind(e, 3, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .gemm => {
                bind(e, 0, p.x);
                bind(e, 1, p.w);
                e.setValue([4]u32{ r, W, N, W / 32 }, 2);
                bind(e, 3, out);
                e.dispatchGroups(.{ .width = (N + 7) / 8, .height = (p.rows + 7) / 8 }, .{ .width = 256 });
            },
            .q4, .head => {
                e.setPipeline(p.auxiliary.?);
                bind(e, 0, p.w);
                e.setValue([4]u32{ N, W, W / 32, 0 }, 1);
                bind(e, 2, p.pack);
                bind(e, 3, p.scales);
                e.dispatchGroups(.{ .width = W / 32, .height = (N + 7) / 8 }, .{ .width = 256 });
                e.barrier();
                e.setPipeline(p.pipe.?);
                bind(e, 0, if (p.kind == .head) p.xf else p.x);
                bind(e, 1, p.pack);
                bind(e, 2, p.scales);
                e.setValue([4]u32{ r, W, N, W / 32 }, 3);
                bind(e, 4, out);
                e.dispatchGroups(.{ .width = if (p.kind == .head) (N + 7) / 8 else (N + 31) / 32, .height = if (p.kind == .head) p.rows else (p.rows + 7) / 8 }, .{ .width = if (p.kind == .head) @as(usize, 256) else 128 });
            },
            .norm => {
                bind(e, 0, p.x);
                bind(e, 1, p.nw);
                e.setValue(Norm{ .rows = r, .width = W }, 2);
                bind(e, 3, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .conv => {
                bind(e, 0, p.x);
                bind(e, 1, p.extra);
                bind(e, 2, p.base);
                e.setValue(Conv{ .rows = r, .width = W }, 3);
                bind(e, 4, out);
                e.dispatchGroups(.{ .width = 1, .height = p.rows }, .{ .width = 256 });
            },
            .residual => {
                @memcpy(p.rig.bytes(p.out[0], p.lens[0]), p.rig.bytes(p.x, p.lens[0]));
                bind(e, 0, p.x);
                bind(e, 1, p.extra);
                bind(e, 2, p.base);
                bind(e, 3, out);
                bind(e, 4, p.nw);
                e.setValue(ConvNorm{ .rows = r, .width = W }, 5);
                bind(e, 6, p.out[1]);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .silu => {
                bind(e, 0, p.x);
                e.setValue([4]u32{ r, W, 0, 0 }, 1);
                bind(e, 2, out);
                e.dispatchGroups(.{ .width = 1, .height = p.rows }, .{ .width = 256 });
            },
            .kv => {
                bind(e, 0, p.x);
                bind(e, 1, p.nw);
                e.setValue(Kv{ .rows = r }, 2);
                bind(e, 3, out);
                bind(e, 4, p.out[1]);
                e.dispatchGroups(.{ .width = 1, .height = p.rows, .depth = 2 }, .{ .width = 32 });
            },
            .qkv => {
                bind(e, 0, p.x);
                bind(e, 1, p.nw);
                bind(e, 2, p.nw);
                e.setValue(Prep{ .rows = r }, 3);
                bind(e, 4, out);
                bind(e, 5, p.out[1]);
                bind(e, 6, p.out[2]);
                e.dispatchGroups(.{ .width = 9, .height = p.rows }, .{ .width = 32 });
            },
            .attention => {
                const args = Attn{ .rows = r, .blocks = @intCast((1022 + p.rows + 127) / 128 - 3), .hi = @intCast(1022 + p.rows) };
                bind(e, 0, p.x);
                bind(e, 1, p.extra);
                bind(e, 2, p.extra);
                e.setValue(args, 3);
                bind(e, 4, p.pm);
                bind(e, 5, p.pl);
                bind(e, 6, p.po);
                e.dispatchGroups(.{ .width = 1, .height = p.rows, .depth = args.blocks }, .{ .width = 256 });
                e.barrier();
                e.setPipeline(p.auxiliary.?);
                bind(e, 0, p.pm);
                bind(e, 1, p.pl);
                bind(e, 2, p.po);
                e.setValue(args, 3);
                bind(e, 4, out);
                e.dispatchGroups(.{ .width = 8, .height = p.rows }, .{ .width = 32 });
            },
            .walk => {
                p.values(u32, p.out[0], p.rows + 1)[0] = 0;
                bind(e, 0, p.table);
                bind(e, 1, p.x);
                bind(e, 2, p.extra);
                bind(e, 3, p.w);
                e.setValue(Walk{ .slots = r }, 4);
                bind(e, 5, out);
                bind(e, 6, p.out[1]);
                e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            },
            .combine => {
                @memset(p.values(f32, p.out[0], p.rows * W), 0);
                bind(e, 0, p.xf);
                bind(e, 1, p.xf);
                e.setValue([4]u32{ W, 2, 0, 0 }, 2);
                bind(e, 3, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .native_norm => {
                @memcpy(p.rig.bytes(p.out[0], p.lens[0]), p.rig.bytes(p.xf, p.lens[0]));
                bind(e, 0, out);
                bind(e, 1, p.xf);
                bind(e, 2, p.nw);
                e.setValue(@import("tensorfold").glm_dsa.kernels.GlueArgs{ .width = W, .x_stride = W, .y_stride = W, .eps = 1e-6 }, 3);
                bind(e, 4, p.out[1]);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .native_silu => {
                bind(e, 0, p.xf);
                e.setValue(@import("tensorfold").glm_dsa.kernels.GlueArgs{ .width = W, .x_stride = 2 * W, .y_stride = W }, 1);
                bind(e, 2, out);
                e.dispatchGroups(.{ .width = 1, .height = p.rows }, .{ .width = 256 });
            },
            .native_gather => {
                bind(e, 0, p.xf);
                bind(e, 1, p.ids);
                e.setValue(@import("tensorfold").glm_dsa.kernels.GlueArgs{ .width = W, .x_stride = W, .y_stride = W }, 2);
                bind(e, 3, out);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 256 });
            },
            .pick, .confidence => {
                bind(e, 0, p.xf);
                e.setValue([4]u32{ 2 * W, 7, W, 0 }, 1);
                bind(e, 2, out);
                if (p.kind == .confidence) bind(e, 3, p.out[1]);
                e.dispatchGroups(.{ .width = p.rows }, .{ .width = 1024 });
            },
        }
        try p.rig.finish(pass);
    }
    pub fn count(p: *Probe) usize {
        var bytes: usize = 0;
        for (p.lens) |n| bytes += n;
        return bytes / (if (raw(p.kind)) @as(usize, 1) else if (floating(p.kind)) @as(usize, 4) else 2);
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try @import("metal_glm_dsa_draft_values.zig").reference(p, want, mag);
    }
    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        return @import("metal_glm_dsa_draft_values.zig").check(p, gate);
    }
    pub fn simulate(p: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try p.a.alloc(f64, out.len);
        defer p.a.free(mag);
        try p.reference(out, mag);
    }
};
pub const Suite = struct {
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        for (std.enums.values(Kind)) |kind| for ([_]bool{ false, true }) |bad| {
            const name = try std.fmt.allocPrint(a, "{s}glm dsa stage {s}", .{ if (bad) "control: " else "", symbols[@backingInt(kind)] });
            if (only) |filter| if (std.mem.indexOf(u8, name, filter) == null) {
                a.free(name);
                continue;
            };
            try s.probes.ensureUnusedCapacity(a, 1);
            try kernels.ensureUnusedCapacity(a, 1);
            const p = try a.create(Probe);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = d, .queue = q }, .kind = kind, .bad = bad, .name = name };
            s.probes.appendAssumeCapacity(p);
            kernels.appendAssumeCapacity(p.kernel());
        };
    }
    pub fn deinit(s: *Suite, a: std.mem.Allocator) void {
        for (s.probes.items) |p| {
            a.free(p.name);
            p.deinit();
            a.destroy(p);
        }
        s.probes.deinit(a);
    }
};
