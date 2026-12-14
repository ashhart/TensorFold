//! MoE EXL3 default-off bit-exact contract helper for metal_qwen4_nax_i8_default.zig.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const common = @import("metal_qwen4_nax_exl3_i8.zig");

const g = ct.gates;
const spec = ct.spec;
const fast_ops = family.metal_gpu_fast;
const Exl3I8 = family.metal_int8_prefill.Kernels(mtl);
const MoeNax = family.metal_exl3_nax.Experts(mtl);

const moe_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 512, .k = 512 },
    .{ .rows = 35, .n = 512, .k = 512 },
};

fn depthZero(_: spec.Shape) usize {
    return 0;
}

const Tensor = struct { buffer: mtl.Buffer, offset: usize = 0, rows: usize, width: usize };

fn uploadShared(device: mtl.Device, data: []const u8) !mtl.Buffer {
    const buf = try device.buffer(data.len, mtl.ResourceOptions.shared);
    @memcpy(buf.contents()[0..data.len], data);
    return buf;
}

pub const MoeDefaultCase = struct {
    const ExpertDesc = extern struct {
        trellis: u64,
        su: u64,
        sv: u64,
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
    a: std.mem.Allocator,
    rig: rig.Rig,
    moe: MoeNax,
    ex_i8: ?Exl3I8,
    leak: bool,
    shape: spec.Shape = moe_shapes[0],
    slab_b: ?mtl.Buffer = null,
    dg_b: ?mtl.Buffer = null,
    du_b: ?mtl.Buffer = null,
    dd_b: ?mtl.Buffer = null,
    x_r: rig.Ref = undefined,
    sh_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    wt_r: rig.Ref = undefined,
    y_r: rig.Ref = undefined,
    want_r: rig.Ref = undefined,

    fn clearWeights(c: *MoeDefaultCase) void {
        c.moe.layers.clearRetainingCapacity();
        inline for (.{ "dd_b", "du_b", "dg_b", "slab_b" }) |f| {
            if (@field(c, f)) |b| b.deinit();
            @field(c, f) = null;
        }
    }

    pub fn deinit(c: *MoeDefaultCase) void {
        c.clearWeights();
        c.moe.layers.deinit(c.a);
        c.moe.scratch.deinit();
        c.moe.r1_cnt.deinit();
        if (c.moe.nax) |*n| n.deinit();
        c.moe.rot_out_combine.deinit();
        c.moe.down_matmul.deinit();
        c.moe.swiglu_rot_in.deinit();
        c.moe.gu_matmul.deinit();
        c.moe.route_rot_gu_r1.deinit();
        c.moe.rot_gu_in.deinit();
        c.moe.route.deinit();
        c.rig.deinit();
        if (c.ex_i8) |*k| k.deinit();
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, leak: bool) !MoeDefaultCase {
        const elib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
        defer elib.deinit();
        const route = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_route", false);
        errdefer route.deinit();
        const rot_gu = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_gu_in", false);
        errdefer rot_gu.deinit();
        const r1 = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_route_rot_gu_r1", false);
        errdefer r1.deinit();
        const gu = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_gu_matmul", false);
        errdefer gu.deinit();
        const sw = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_swiglu_rot_in", false);
        errdefer sw.deinit();
        const dn = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_down_matmul", false);
        errdefer dn.deinit();
        const comb = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_out_combine", false);
        errdefer comb.deinit();
        const nax = MoeNax.NaxPipes.load(device, family.metal_exl3_nax.nax_source, true) orelse return error.MoeNaxUnavailable;
        const scratch = try device.buffer(4 * 1024 * 1024, mtl.ResourceOptions.shared);
        errdefer scratch.deinit();
        const r1_cnt = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer r1_cnt.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .moe = .{
                .a = a,
                .route = route,
                .rot_gu_in = rot_gu,
                .route_rot_gu_r1 = r1,
                .gu_matmul = gu,
                .swiglu_rot_in = sw,
                .down_matmul = dn,
                .rot_out_combine = comb,
                .nax = nax,
                .scratch = scratch,
                .r1_cnt = r1_cnt,
                .max_rows = 64,
            },
            .ex_i8 = if (leak) Exl3I8.load(a, device, true, false, true) orelse return error.Exl3Int8Unavailable else null,
            .leak = leak,
        };
    }

    pub fn prepare(c: *MoeDefaultCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k != 512 or s.n != 512) return false;
        c.clearWeights();
        c.rig.reset();
        c.shape = s;
        const rows, const hidden, const inter = .{ s.rows, s.k, s.n };
        const tile_b: usize = 8 * 16;
        const tr_bytes = (hidden / 16) * (inter / 16) * tile_b;
        const slab = try c.a.alloc(u8, tr_bytes * 3 + hidden * 2 + inter * 2);
        defer c.a.free(slab);
        for (0..3) |w_i| {
            const base_off = w_i * tr_bytes;
            const k_tiles, const n_pairs = .{ hidden / 16, (inter / 16) / 2 };
            for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |hp| {
                const off = base_off + np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + hp * tile_b;
                common.fillTile(slab[off..][0..tile_b], 8, w_i * 100 + kt * 17 + (np * 2 + hp) * 31);
            };
        }
        const su = try c.a.alloc(f16, hidden);
        defer c.a.free(su);
        const sv = try c.a.alloc(f16, inter);
        defer c.a.free(sv);
        for (su, 0..) |*v, i| v.* = if ((i & 1) == 0) @floatCast(@as(f32, 1.0)) else @floatCast(@as(f32, -1.0));
        for (sv, 0..) |*v, i| v.* = if ((i & 3) == 0) @floatCast(@as(f32, -1.0)) else @floatCast(@as(f32, 1.0));
        @memcpy(slab[3 * tr_bytes ..][0 .. hidden * 2], std.mem.sliceAsBytes(su));
        @memcpy(slab[3 * tr_bytes + hidden * 2 ..][0 .. inter * 2], std.mem.sliceAsBytes(sv));
        c.slab_b = try uploadShared(c.rig.device, slab);
        const base = c.slab_b.?.gpuAddress();
        const su_addr = base + 3 * tr_bytes;
        const sv_addr = su_addr + hidden * 2;
        const dg = [_]ExpertDesc{.{ .trellis = base, .su = su_addr, .sv = sv_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2 }};
        const du = [_]ExpertDesc{.{ .trellis = base + tr_bytes, .su = su_addr, .sv = sv_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2 }};
        const dd = [_]ExpertDesc{.{ .trellis = base + 2 * tr_bytes, .su = sv_addr, .sv = su_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (inter / 16) * tile_b * 2 }};
        c.dg_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(&dg));
        c.du_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(&du));
        c.dd_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(&dd));
        try c.moe.layers.append(c.a, .{ .slab = c.slab_b.?, .gate = c.dg_b.?, .up = c.du_b.?, .down = c.dd_b.?, .nax_cb = 2 });
        const x_h = try c.a.alloc(u16, rows * hidden);
        defer c.a.free(x_h);
        const sh_h = try c.a.alloc(u16, rows * hidden);
        defer c.a.free(sh_h);
        const sg_h = try c.a.alloc(u16, rows);
        defer c.a.free(sg_h);
        const wt_h = try c.a.alloc(u16, rows);
        defer c.a.free(wt_h);
        const picks = try c.a.alloc(u32, rows);
        defer c.a.free(picks);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        for (sh_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.2);
        @memset(sg_h, spec.toBf16(0.5));
        @memset(wt_h, spec.toBf16(1.0));
        @memset(picks, 0);
        if (fill == .nonfinite) {
            x_h[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) x_h[hidden + 3] = spec.toBf16(std.math.inf(f32));
        }
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(x_h));
        c.sh_r = try c.rig.input(std.mem.sliceAsBytes(sh_h));
        c.sg_r = try c.rig.input(std.mem.sliceAsBytes(sg_h));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.wt_r = try c.rig.input(std.mem.sliceAsBytes(wt_h));
        c.y_r = try c.rig.output(rows * hidden * 2);
        c.want_r = try c.rig.scratch(rows * hidden * 2);
        return true;
    }

    fn execMoe(c: *MoeDefaultCase, with_int8: bool, out_ref: rig.Ref) !void {
        const rows, const hidden = .{ c.shape.rows, c.shape.k };
        const Gpu = struct {
            const Cfg = struct { hidden: usize = 512, intermediate: usize = 512, experts: usize = 1, top_k: usize = 1 };
            c: Cfg = .{},
            int8_prefill: fast_ops.Int8Prefill(mtl) = .{},
        };
        var gpu: Gpu = .{ .int8_prefill = .{ .exl3 = if (with_int8) c.ex_i8 else null } };
        const xt = Tensor{ .buffer = c.x_r.buf, .offset = c.x_r.off, .rows = rows, .width = hidden };
        const pt = Tensor{ .buffer = c.picks_r.buf, .offset = c.picks_r.off, .rows = rows, .width = 1 };
        const wt = Tensor{ .buffer = c.wt_r.buf, .offset = c.wt_r.off, .rows = rows, .width = 1 };
        const sgt = Tensor{ .buffer = c.sg_r.buf, .offset = c.sg_r.off, .rows = rows, .width = 1 };
        const sht = Tensor{ .buffer = c.sh_r.buf, .offset = c.sh_r.off, .rows = rows, .width = hidden };
        const yt = Tensor{ .buffer = out_ref.buf, .offset = out_ref.off, .rows = rows, .width = hidden };
        const pass = c.rig.begin();
        const e = pass.e;
        c.moe.encodePreMatmul(e, &gpu, 0, xt, pt, true);
        c.moe.encodeGu(e, &gpu, 0, xt, pt, true);
        c.moe.encodeSwigluRot(e, &gpu, 0, rows, pt, true);
        c.moe.encodeDown(e, &gpu, 0, rows, pt, true);
        c.moe.encodeCombine(e, &gpu, 0, rows, sgt, sht, pt, wt, yt);
        if (with_int8) c.ex_i8 = gpu.int8_prefill.exl3;
        try c.rig.finish(pass);
    }

    pub fn run(c: *MoeDefaultCase) !void {
        try c.execMoe(c.leak, c.y_r);
    }

    pub fn count(c: *MoeDefaultCase) usize {
        return c.shape.rows * c.shape.k * 2;
    }

    pub fn replaced(c: *MoeDefaultCase) ![]const u8 {
        try c.execMoe(false, c.want_r);
        return c.rig.bytes(c.want_r, c.count());
    }

    pub fn check(c: *MoeDefaultCase, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try c.replaced(), try c.rig.outputBytes())) null else "default-off MoE EXL3 output bytes differ from exact baseline";
    }

    pub fn reference(c: *MoeDefaultCase, want: []f64, mag: []f64) !void {
        for (want, mag, try c.replaced()) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }

    pub fn kernel(c: *MoeDefaultCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(MoeDefaultCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .replaces = "exact default Metal 4 NAX MoE EXL3 prefill",
                .nan = .{ .stated = "default-off MoE EXL3 preserves exact baseline bytes including NaN/Inf" },
                .served = &moe_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.leak) .shapes else null,
        };
    }
};
