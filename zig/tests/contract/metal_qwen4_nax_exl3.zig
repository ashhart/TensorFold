//! Contract suite for Qwen4 Metal 4 EXL3 MoE NAX (4/2.5 bpw) and vectorized 2.5 bpw decode GEMV + red controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const r1_cases = @import("metal_qwen4_nax_exl3_r1.zig");
const route_r1_cases = @import("metal_qwen4_route_r1.zig");
const rows_512_cases = @import("metal_qwen4_exl3_512_rows.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;
const NaxArgs = r1_cases.NaxArgs;
const ExpertDesc = r1_cases.ExpertDesc;
const depthK = r1_cases.depthK;

const Exl3Mode = enum { nax_p32_4bpw, nax_p32_2p5bpw, nax_m1_2p5bpw, gemv_2p5bpw };
const Exl3Control = enum { production, bad_fp16_sums, bad_2p5bpw_gemv };
const p32_shapes = [_]spec.Shape{.{ .rows = 32, .n = 128, .k = 512 }};
const r1_shapes = [_]spec.Shape{.{ .rows = 1, .n = 128, .k = 512 }};

fn mul1Half(pat: u16) f16 {
    const x: u32 = @as(u32, pat) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const s: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
    const b: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
    return @floatCast(@mulAdd(f32, @floatFromInt(h), s, b));
}

fn mappedState(tile: []const u8, halves: u32, i: u32, cc: u32) u16 {
    const ring: u32 = 128 * halves;
    const m: u32 = (i & 7) >> 1;
    const n_sub: u32 = (i & 1) + 2 * ((i >> 3) & 1);
    const p: u32 = (4 * (cc & 7) + m) * 8 + 4 * (cc >> 3) + n_sub;
    const end: u32 = ((p + 1) * halves) >> 1;
    const start: u32 = (end + ring - 16) % ring;
    const wi: u32 = start >> 5;
    const off: u5 = @intCast(start & 31);
    const next: u32 = if (wi + 1 == 4 * halves) 0 else wi + 1;
    const lo: u32 = std.mem.readInt(u32, tile[4 * wi ..][0..4], .little);
    const hi: u32 = std.mem.readInt(u32, tile[4 * next ..][0..4], .little);
    const carry: u32 = if (off != 0) (hi >> @intCast(32 - @as(u6, off))) else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

const Exl3NaxCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    bkt_pipe: ?mtl.Pipeline,
    gu_pipe: mtl.Pipeline,
    mode: Exl3Mode,
    control: Exl3Control,
    shape: spec.Shape = p32_shapes[0],
    x_h: std.ArrayList(f16) = .empty,
    w_full: std.ArrayList(f16) = .empty,
    x_r: rig.Ref = undefined,
    trellis_r: rig.Ref = undefined,
    desc_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    bkts_r: rig.Ref = undefined,
    bp_r: rig.Ref = undefined,
    bc_r: rig.Ref = undefined,
    p2s_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,

    fn deinit(c: *Exl3NaxCase) void {
        c.w_full.deinit(c.a);
        c.x_h.deinit(c.a);
        c.rig.deinit();
        c.gu_pipe.deinit();
        if (c.bkt_pipe) |bp| bp.deinit();
    }

    pub fn prepare(c: *Exl3NaxCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        const k_tiles = k / 16;
        const n_tiles = n / 16;
        const n_pairs = n_tiles / 2;
        const is_2p5 = c.mode != .nax_p32_4bpw;
        const halves: u32 = if (is_2p5) 5 else 8;
        const tile_b: usize = if (is_2p5) 80 else 128;
        const trellis = try c.a.alloc(u8, k_tiles * n_tiles * tile_b);
        defer c.a.free(trellis);
        c.w_full.clearRetainingCapacity();
        try c.w_full.resize(c.a, k * n);
        for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |half_pair| {
            const nt = np * 2 + half_pair;
            const off = np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + half_pair * tile_b;
            const tile = trellis[off..][0..tile_b];
            if (fill == .stress) {
                @memset(tile, 0);
            } else if (is_2p5) {
                for (tile, 0..) |*byte, bi| byte.* = @truncate((kt * 17 + nt * 31 + bi * 13 + 7) & 255);
            } else {
                const nib: u16 = @intCast((kt * 3 + nt * 5) & 15);
                const pat: u16 = nib * 0x1111;
                for (0..tile_b / 2) |wi| std.mem.writeInt(u16, tile[wi * 2 ..][0..2], pat, .little);
            }
            for (0..16) |ki| for (0..16) |ni| {
                const st = mappedState(tile, halves, @intCast(ki), @intCast(ni));
                c.w_full.items[(kt * 16 + ki) * n + (nt * 16 + ni)] = mul1Half(st);
            };
        };
        c.x_h.clearRetainingCapacity();
        try c.x_h.resize(c.a, rows * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            const hk = k / 2;
            for (0..rows) |r| {
                for (0..hk) |i| {
                    c.x_h.items[r * k + i] = @floatCast(@as(f32, 32.0));
                    c.x_h.items[r * k + hk + i] = @floatCast(@as(f32, -32.0));
                }
                c.x_h.items[r * k + 0] = @floatCast(@as(f32, 48.0));
                c.x_h.items[r * k + hk + 0] = @floatCast(@as(f32, -31.875));
            }
        } else {
            for (c.x_h.items) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) c.x_h.items[0] = std.math.nan(f16);
        }
        const picks = try c.a.alloc(i32, rows);
        defer c.a.free(picks);
        @memset(picks, 0);
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_h.items));
        c.trellis_r = try c.rig.input(trellis);
        const desc = [_]ExpertDesc{.{
            .trellis = c.trellis_r.buf.gpuAddress() + c.trellis_r.off,
            .tile_k_stride = tile_b * 2,
            .tile_n_stride = k_tiles * tile_b * 2,
            .halves = halves,
            .codebook = 2,
        }};
        c.desc_r = try c.rig.input(std.mem.sliceAsBytes(&desc));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.bkts_r = try c.rig.scratch(rows * 16 + 16);
        c.bp_r = try c.rig.scratch(rows * 4 + 16);
        c.p2s_r = try c.rig.scratch(rows * 4 + 16);
        c.bc_r = try c.rig.scratch(16);
        c.sg_r = try c.rig.output(rows * n * 4);
        c.su_r = try c.rig.scratch(rows * n * 4);
        return true;
    }

    pub fn run(c: *Exl3NaxCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const nargs: NaxArgs = .{
            .rows = @intCast(c.shape.rows),
            .hidden = @intCast(c.shape.k),
            .num_experts = 1,
            .top_k = 1,
            .moe_inter = @intCast(c.shape.n),
            .use_buckets = if (c.mode == .nax_p32_4bpw or c.mode == .nax_p32_2p5bpw) 1 else 0,
        };
        e.useResource(c.trellis_r.buf, mtl.ResourceUsage.read);
        if (c.mode == .gemv_2p5bpw) {
            e.setPipeline(c.gu_pipe);
            e.setBuffer(c.x_r.buf, c.x_r.off, 0);
            e.setBuffer(c.x_r.buf, c.x_r.off, 1);
            e.setBuffer(c.desc_r.buf, c.desc_r.off, 2);
            e.setBuffer(c.desc_r.buf, c.desc_r.off, 3);
            e.setBuffer(c.picks_r.buf, c.picks_r.off, 4);
            e.setBuffer(c.sg_r.buf, c.sg_r.off, 5);
            e.setBuffer(c.su_r.buf, c.su_r.off, 6);
            e.setBytes(std.mem.asBytes(&nargs), 7);
            e.dispatchGroups(.{ .width = (c.shape.n + 31) / 32, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            try c.rig.finish(pass);
            return;
        }
        if (nargs.use_buckets != 0) {
            e.setPipeline(c.bkt_pipe.?);
            e.setBuffer(c.picks_r.buf, c.picks_r.off, 0);
            e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 1);
            e.setBuffer(c.bp_r.buf, c.bp_r.off, 2);
            e.setBuffer(c.bc_r.buf, c.bc_r.off, 3);
            e.setBuffer(c.p2s_r.buf, c.p2s_r.off, 4);
            e.setBytes(std.mem.asBytes(&nargs), 5);
            e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }
        e.setPipeline(c.gu_pipe);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.x_r.buf, c.x_r.off, 1);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 2);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 3);
        e.setBuffer(c.picks_r.buf, c.picks_r.off, 4);
        e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 5);
        e.setBuffer(c.bp_r.buf, c.bp_r.off, 6);
        e.setBuffer(c.bc_r.buf, c.bc_r.off, 7);
        e.setBuffer(c.sg_r.buf, c.sg_r.off, 8);
        e.setBuffer(c.su_r.buf, c.su_r.off, 9);
        e.setBytes(std.mem.asBytes(&nargs), 10);
        if (c.mode == .nax_m1_2p5bpw) {
            e.dispatchGroups(.{ .width = (c.shape.n + 31) / 32, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            e.dispatchGroups(.{ .width = (c.shape.n + 127) / 128, .height = 1 + c.shape.rows / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Exl3NaxCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Exl3NaxCase, want: []f64, mag: []f64) !void {
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                const p = xv * wv;
                sum += p;
                mg += @abs(p);
            }
            want[r * c.shape.n + j] = sum;
            mag[r * c.shape.n + j] = mg;
        };
    }

    pub fn simulate(c: *Exl3NaxCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                terms[kk] = xv * wv;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Exl3NaxCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3NaxCase);
        }.v;
        const served: []const spec.Shape = if (c.mode == .nax_m1_2p5bpw or c.mode == .gemv_2p5bpw) &r1_shapes else &p32_shapes;
        return .{
            .spec = .{ .name = name, .accum = .f32, .depth = depthK, .ops = 1, .out = .f32, .served = served, .sums = .{ .f16 = 50, .bf16 = 50, .exact = true } },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_fp16_sums => .sums,
                .bad_2p5bpw_gemv => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    exl3: [6]Exl3NaxCase = undefined,
    exl3_made: usize = 0,
    r1: [r1_cases.count_max]r1_cases.Case = undefined,
    r1_made: usize = 0,
    route_r1: [route_r1_cases.count_max]route_r1_cases.Case = undefined,
    route_r1_made: usize = 0,
    rows_512: [rows_512_cases.count_max]rows_512_cases.Case = undefined,
    rows_512_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { label: []const u8, fn_name: []const u8, mode: Exl3Mode, control: Exl3Control, needs_nax: bool };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 moe_exl3_nax production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1", .mode = .nax_p32_4bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax bad_fp16_sums", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1", .mode = .nax_p32_4bpw, .control = .bad_fp16_sums, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax p32_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw", .mode = .nax_p32_2p5bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax m1_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_m1_mul1_2p5bpw", .mode = .nax_m1_2p5bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3 gemv_2p5bpw production", .fn_name = "qwen4_moe_exl3_gu_matmul", .mode = .gemv_2p5bpw, .control = .production, .needs_nax = false },
            .{ .label = "metal Qwen4 moe_exl3 gemv_2p5bpw bad_2p5bpw_gemv", .fn_name = "qwen4_moe_exl3_gu_matmul", .mode = .gemv_2p5bpw, .control = .bad_2p5bpw_gemv, .needs_nax = false },
        };
        for (entries) |item| {
            if (item.needs_nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const base = if (item.mode == .gemv_2p5bpw) family.metal_exl3_nax.source else family.metal_exl3_nax.nax_source;
            const src = switch (item.control) {
                .production => try a.dupe(u8, base),
                .bad_fp16_sums => blk: {
                    const needle = "*(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "*(device float4*)out = float4(half4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]));");
                },
                .bad_2p5bpw_gemv => blk: {
                    const needle = "const uint u1 = (v0 << 20) | (v1 >> 12);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint u1 = 0u;");
                },
            };
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const bkt: ?mtl.Pipeline = if (item.mode == .nax_p32_4bpw or item.mode == .nax_p32_2p5bpw) try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_bucket", false) else null;
            errdefer if (bkt) |bp| bp.deinit();
            const gu = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            errdefer gu.deinit();
            const c = &s.exl3[s.exl3_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .bkt_pipe = bkt, .gu_pipe = gu, .mode = item.mode, .control = item.control };
            s.exl3_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        try route_r1_cases.append(a, device, queue, &s.route_r1, &s.route_r1_made, out, only);
        if (!device.tensorUnits()) return s;
        try r1_cases.append(a, device, queue, &s.r1, &s.r1_made, out, only);
        try rows_512_cases.append(a, device, queue, &s.rows_512, &s.rows_512_made, out, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.rows_512[0..s.rows_512_made]) |*c| c.deinit();
        for (s.route_r1[0..s.route_r1_made]) |*c| c.deinit();
        for (s.r1[0..s.r1_made]) |*c| c.deinit();
        for (s.exl3[0..s.exl3_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
