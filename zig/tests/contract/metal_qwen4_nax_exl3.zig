//! Contract suite for Qwen4 Metal 4 EXL3 MoE NAX (FP32 intermediate sums) + planted FP16-narrowing control.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64 = 0,
    sv: u64 = 0,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32 = 8,
    codebook: u32 = 2,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    reserved: u32 = 1,
};

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const Exl3Control = enum { production, bad_fp16_sums };
const exl3_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 128, .k = 512 },
};

fn mul1Half(pat: u16) f16 {
    const x: u32 = @as(u32, pat) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const s: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
    const b: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
    return @floatCast(@mulAdd(f32, @floatFromInt(h), s, b));
}

const Exl3NaxCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    bkt_pipe: mtl.Pipeline,
    gu_pipe: mtl.Pipeline,
    control: Exl3Control,
    shape: spec.Shape = exl3_shapes[0],
    x_h: std.ArrayList(f16) = .empty,
    w_tile: std.ArrayList(f16) = .empty,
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
        c.w_tile.deinit(c.a);
        c.x_h.deinit(c.a);
        c.rig.deinit();
        c.gu_pipe.deinit();
        c.bkt_pipe.deinit();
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
        const tile_b: usize = 128;
        const trellis = try c.a.alloc(u8, k_tiles * n_tiles * tile_b);
        defer c.a.free(trellis);
        c.w_tile.clearRetainingCapacity();
        try c.w_tile.resize(c.a, k_tiles * n_tiles);
        for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |half_pair| {
            const nt = np * 2 + half_pair;
            const nib: u16 = if (fill == .stress) 0 else @intCast((kt * 3 + nt * 5) & 15);
            const pat: u16 = nib * 0x1111;
            c.w_tile.items[kt * n_tiles + nt] = mul1Half(pat);
            const off = np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + half_pair * tile_b;
            for (0..tile_b / 2) |wi| std.mem.writeInt(u16, trellis[off + wi * 2 ..][0..2], pat, .little);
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
                // Peak -28288 (exact to 1/512 in f32); net -55.681640625 loses >800x when narrowed to f16.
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
        const nargs: NaxArgs = .{ .rows = @intCast(c.shape.rows), .hidden = @intCast(c.shape.k), .num_experts = 1, .top_k = 1, .moe_inter = @intCast(c.shape.n), .use_buckets = 1 };
        e.useResource(c.trellis_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.bkt_pipe);
        e.setBuffer(c.picks_r.buf, c.picks_r.off, 0);
        e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 1);
        e.setBuffer(c.bp_r.buf, c.bp_r.off, 2);
        e.setBuffer(c.bc_r.buf, c.bc_r.off, 3);
        e.setBuffer(c.p2s_r.buf, c.p2s_r.off, 4);
        e.setBytes(std.mem.asBytes(&nargs), 5);
        e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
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
        e.dispatchGroups(.{ .width = (c.shape.n + 127) / 128, .height = 1 + c.shape.rows / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *Exl3NaxCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Exl3NaxCase, want: []f64, mag: []f64) !void {
        const n_tiles = c.shape.n / 16;
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_tile.items[(kk / 16) * n_tiles + (j / 16)]);
                const p = xv * wv;
                sum += p;
                mg += @abs(p);
            }
            want[r * c.shape.n + j] = sum;
            mag[r * c.shape.n + j] = mg;
        };
    }

    pub fn simulate(c: *Exl3NaxCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const n_tiles = c.shape.n / 16;
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_tile.items[(kk / 16) * n_tiles + (j / 16)]);
                terms[kk] = xv * wv;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Exl3NaxCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3NaxCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .f32, .depth = depthK, .ops = 1, .out = .f32, .served = &exl3_shapes, .sums = .{ .f16 = 50, .bf16 = 50, .exact = true } },
            .ctx = c,
            .vt = vt,
            .control = if (c.control == .bad_fp16_sums) .sums else null,
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    exl3: [2]Exl3NaxCase = undefined,
    exl3_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        inline for (std.enums.values(Exl3Control)) |ctrl| {
            const label = "metal Qwen4 moe_exl3_nax " ++ @tagName(ctrl);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const base = family.metal_exl3_nax.nax_source;
                const src = if (ctrl == .production) try a.dupe(u8, base) else blk: {
                    const needle = "*(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "*(device float4*)out = float4(half4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]));");
                };
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const bkt = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_bucket", false);
                errdefer bkt.deinit();
                const gu = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_nax_gu_p32_mul1", false);
                errdefer gu.deinit();
                const c = &s.exl3[s.exl3_made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .bkt_pipe = bkt, .gu_pipe = gu, .control = ctrl };
                s.exl3_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.exl3[0..s.exl3_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
