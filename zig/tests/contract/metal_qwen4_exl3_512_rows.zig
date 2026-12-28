//! Contract row-invariance suite for 512-expert/top-10/inter-640/hidden-2560 Metal 4 NAX EXL3 MoE (rows=1 vs N).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const r1_cases = @import("metal_qwen4_nax_exl3_r1.zig");

const g = ct.gates;
const spec = ct.spec;
const ExpertDesc = r1_cases.ExpertDesc;
const MoeNax = family.metal_exl3_nax.Experts(mtl);

const Mode = enum { production, unfused_gu, bad_route_512, bad_p32_splitk, bad_p64_splitk };
pub const count_max = std.enums.values(Mode).len;
const hidden_dim: usize = 2560;
const inter_dim: usize = 640;
const num_experts: usize = 512;
const top_k: usize = 10;
const max_rows: usize = 1037;
const pool_experts: usize = 8;
const shapes_512 = [_]spec.Shape{
    .{ .rows = 1, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 2, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 4, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 8, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 16, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 32, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 64, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 1024, .n = inter_dim, .k = hidden_dim },
    .{ .rows = 1037, .n = inter_dim, .k = hidden_dim },
};

const BiasSlice = struct { start: usize, count: usize, base: usize };
const p32_bias = [_]BiasSlice{
    .{ .start = 0, .count = 24, .base = 0 },
    .{ .start = 24, .count = 32, .base = 1 },
};
const p64_bias = [_]BiasSlice{
    .{ .start = 0, .count = 20, .base = 0 },
    .{ .start = 20, .count = 40, .base = 1 },
    .{ .start = 60, .count = 56, .base = 2 },
    .{ .start = 116, .count = 128, .base = 3 },
};

fn applySharedTop10Bias(logits_h: []u16, rows: usize, slices: []const BiasSlice, rng: std.Random) void {
    for (0..rows) |r| {
        for (slices) |sl| for (0..top_k) |k| {
            logits_h[r * num_experts + sl.base + k * 51] = spec.toBf16(-12.0);
        };
    }
    for (slices) |sl| {
        for (sl.start..sl.start + sl.count) |r| for (0..top_k) |k| {
            const v: f32 = 12.0 + @as(f32, @floatFromInt(k)) * 0.25 + rng.float(f32) * 0.1;
            logits_h[r * num_experts + sl.base + k * 51] = spec.toBf16(v);
        };
    }
}

fn depthZero(_: spec.Shape) usize {
    return 0;
}

const Tensor = struct { buffer: mtl.Buffer, offset: usize = 0, rows: usize, width: usize };

fn uploadShared(device: mtl.Device, data: []const u8) !mtl.Buffer {
    const buf = try device.buffer(data.len, mtl.ResourceOptions.shared);
    @memcpy(buf.contents()[0..data.len], data);
    return buf;
}

fn fillScales(buf: []u8, r: std.Random) void {
    for (0..buf.len / 2) |i| {
        const v: f16 = @floatCast((r.float(f32) * 2.0 - 1.0) * 0.5);
        std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(v), .little);
    }
}

pub const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    moe: MoeNax,
    mode: Mode,
    shape: spec.Shape = shapes_512[0],
    slab_b: ?mtl.Buffer = null,
    dg_b: ?mtl.Buffer = null,
    du_b: ?mtl.Buffer = null,
    dd_b: ?mtl.Buffer = null,
    x_r: rig.Ref = undefined,
    logits_r: rig.Ref = undefined,
    sh_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    wt_r: rig.Ref = undefined,
    y_batch: rig.Ref = undefined,
    y_solo: rig.Ref = undefined,

    fn clearWeights(c: *Case) void {
        c.moe.layers.clearRetainingCapacity();
        inline for (.{ "dd_b", "du_b", "dg_b", "slab_b" }) |f| {
            if (@field(c, f)) |b| b.deinit();
            @field(c, f) = null;
        }
    }

    pub fn deinit(c: *Case) void {
        c.clearWeights();
        c.moe.layers.deinit(c.a);
        c.moe.scratch.deinit();
        c.moe.r1_cnt.deinit();
        if (c.moe.nax) |*n| n.deinit();
        inline for (.{ c.moe.rot_out_combine, c.moe.down_matmul, c.moe.swiglu_rot_in, c.moe.gu_matmul, c.moe.route_rot_gu_r1, c.moe.rot_gu_in, c.moe.route }) |p| p.deinit();
        c.rig.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > max_rows or s.k != hidden_dim or s.n != inter_dim) return false;
        c.clearWeights();
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        if (rows > c.moe.max_rows) {
            var sc_cfg: family.Config = undefined;
            sc_cfg.hidden = hidden_dim;
            sc_cfg.intermediate = inter_dim;
            sc_cfg.experts = num_experts;
            sc_cfg.top_k = top_k;
            const next = try c.rig.device.buffer(try family.metal_exl3_nax.scratchBytes(&sc_cfg, rows), mtl.ResourceOptions.shared);
            c.moe.scratch.deinit();
            c.moe.scratch = next;
            c.moe.max_rows = rows;
        }
        const tile_b: usize = 8 * 16;
        const gu_tb = (hidden_dim / 16) * (inter_dim / 16) * tile_b;
        const dn_tb = (inter_dim / 16) * (hidden_dim / 16) * tile_b;
        const su_h = hidden_dim * 2;
        const sv_i = inter_dim * 2;
        const per_exp = gu_tb * 2 + dn_tb + (su_h + sv_i) * 3;
        const slab = try c.a.alloc(u8, pool_experts * per_exp);
        defer c.a.free(slab);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        rng.bytes(slab);
        var pool_g: [pool_experts]ExpertDesc = undefined;
        var pool_u: [pool_experts]ExpertDesc = undefined;
        var pool_d: [pool_experts]ExpertDesc = undefined;
        var off: usize = 0;
        for (0..pool_experts) |e| {
            const g_off = off;
            off += gu_tb;
            const g_su = off;
            fillScales(slab[g_su..][0..su_h], rng);
            off += su_h;
            const g_sv = off;
            fillScales(slab[g_sv..][0..sv_i], rng);
            off += sv_i;
            const u_off = off;
            off += gu_tb;
            const u_su = off;
            fillScales(slab[u_su..][0..su_h], rng);
            off += su_h;
            const u_sv = off;
            fillScales(slab[u_sv..][0..sv_i], rng);
            off += sv_i;
            const d_off = off;
            off += dn_tb;
            const d_su = off;
            fillScales(slab[d_su..][0..sv_i], rng);
            off += sv_i;
            const d_sv = off;
            fillScales(slab[d_sv..][0..su_h], rng);
            off += su_h;
            pool_g[e] = .{ .trellis = g_off, .su = g_su, .sv = g_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden_dim / 16) * tile_b * 2 };
            pool_u[e] = .{ .trellis = u_off, .su = u_su, .sv = u_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden_dim / 16) * tile_b * 2 };
            pool_d[e] = .{ .trellis = d_off, .su = d_su, .sv = d_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (inter_dim / 16) * tile_b * 2 };
        }
        c.slab_b = try uploadShared(c.rig.device, slab);
        const base = c.slab_b.?.gpuAddress();
        const dg = try c.a.alloc(ExpertDesc, num_experts);
        defer c.a.free(dg);
        const du = try c.a.alloc(ExpertDesc, num_experts);
        defer c.a.free(du);
        const dd = try c.a.alloc(ExpertDesc, num_experts);
        defer c.a.free(dd);
        for (0..num_experts) |e| {
            const p = e % pool_experts;
            dg[e] = pool_g[p];
            du[e] = pool_u[p];
            dd[e] = pool_d[p];
            inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
                d.trellis += base;
                d.su += base;
                d.sv += base;
            }
        }
        c.dg_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(dg));
        c.du_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(du));
        c.dd_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(dd));
        try c.moe.layers.append(c.a, .{ .slab = c.slab_b.?, .gate = c.dg_b.?, .up = c.du_b.?, .down = c.dd_b.?, .nax_cb = 2 });
        const x_h = try c.a.alloc(u16, rows * hidden_dim);
        defer c.a.free(x_h);
        const logits_h = try c.a.alloc(u16, rows * num_experts);
        defer c.a.free(logits_h);
        const sh_h = try c.a.alloc(u16, rows * hidden_dim);
        defer c.a.free(sh_h);
        const sg_h = try c.a.alloc(u16, rows);
        defer c.a.free(sg_h);
        for (x_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.4);
        for (logits_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 3.0);
        for (sh_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
        for (sg_h) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.75);
        if (fill == .nonfinite) {
            x_h[0] = spec.toBf16(std.math.nan(f32));
            logits_h[if (rows > 1) num_experts + 300 else 300] = spec.toBf16(std.math.nan(f32));
        } else if (rows == 64) {
            applySharedTop10Bias(logits_h, rows, &p32_bias, rng);
        } else if (rows == 1037) {
            applySharedTop10Bias(logits_h, rows, &p64_bias, rng);
        }
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(x_h));
        c.logits_r = try c.rig.input(std.mem.sliceAsBytes(logits_h));
        c.sh_r = try c.rig.input(std.mem.sliceAsBytes(sh_h));
        c.sg_r = try c.rig.input(std.mem.sliceAsBytes(sg_h));
        c.picks_r = try c.rig.scratch(rows * top_k * 4);
        c.wt_r = try c.rig.scratch(rows * top_k * 2);
        c.y_batch = try c.rig.output(rows * hidden_dim * 2);
        c.y_solo = try c.rig.scratch(rows * hidden_dim * 2);
        @memset(c.moe.r1_cnt.contents()[0..512], 0);
        return true;
    }

    pub fn run(c: *Case) !void {
        const rows = c.shape.rows;
        var cfg: family.Config = undefined;
        cfg.hidden = hidden_dim;
        cfg.intermediate = inter_dim;
        cfg.experts = num_experts;
        cfg.top_k = top_k;
        const Gpu = struct { c: *const family.Config };
        var gpu: Gpu = .{ .c = &cfg };
        {
            const pass = c.rig.begin();
            const e = pass.e;
            const xt = Tensor{ .buffer = c.x_r.buf, .offset = c.x_r.off, .rows = rows, .width = hidden_dim };
            const lt = Tensor{ .buffer = c.logits_r.buf, .offset = c.logits_r.off, .rows = rows, .width = num_experts };
            const pt = Tensor{ .buffer = c.picks_r.buf, .offset = c.picks_r.off, .rows = rows, .width = top_k };
            const wt = Tensor{ .buffer = c.wt_r.buf, .offset = c.wt_r.off, .rows = rows, .width = top_k };
            const sgt = Tensor{ .buffer = c.sg_r.buf, .offset = c.sg_r.off, .rows = rows, .width = 1 };
            const sht = Tensor{ .buffer = c.sh_r.buf, .offset = c.sh_r.off, .rows = rows, .width = hidden_dim };
            const yb = Tensor{ .buffer = c.y_batch.buf, .offset = c.y_batch.off, .rows = rows, .width = hidden_dim };
            c.moe.encodeRouteAndPreMatmul(e, &gpu, 0, xt, lt, pt, wt);
            c.moe.encodeMatmulsAndCombine(e, &gpu, 0, xt, sgt, sht, pt, wt, yb);
            try c.rig.finish(pass);
        }
        var base: usize = 0;
        while (base < rows) : (base += 64) {
            const end = @min(base + 64, rows);
            const pass = c.rig.begin();
            const e = pass.e;
            for (base..end) |r| {
                const xr = Tensor{ .buffer = c.x_r.buf, .offset = c.x_r.off + r * hidden_dim * 2, .rows = 1, .width = hidden_dim };
                const lr = Tensor{ .buffer = c.logits_r.buf, .offset = c.logits_r.off + r * num_experts * 2, .rows = 1, .width = num_experts };
                const pr = Tensor{ .buffer = c.picks_r.buf, .offset = c.picks_r.off, .rows = 1, .width = top_k };
                const wr = Tensor{ .buffer = c.wt_r.buf, .offset = c.wt_r.off, .rows = 1, .width = top_k };
                const sgr = Tensor{ .buffer = c.sg_r.buf, .offset = c.sg_r.off + r * 2, .rows = 1, .width = 1 };
                const shr = Tensor{ .buffer = c.sh_r.buf, .offset = c.sh_r.off + r * hidden_dim * 2, .rows = 1, .width = hidden_dim };
                const yr = Tensor{ .buffer = c.y_solo.buf, .offset = c.y_solo.off + r * hidden_dim * 2, .rows = 1, .width = hidden_dim };
                c.moe.encodeRouteAndPreMatmul(e, &gpu, 0, xr, lr, pr, wr);
                c.moe.encodeMatmulsAndCombine(e, &gpu, 0, xr, sgr, shr, pr, wr, yr);
            }
            try c.rig.finish(pass);
        }
    }

    pub fn count(c: *Case) usize {
        return c.shape.rows * hidden_dim * 2;
    }

    pub fn replaced(c: *Case) ![]const u8 {
        return c.rig.bytes(c.y_solo, c.count());
    }

    pub fn check(c: *Case, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try c.replaced(), try c.rig.outputBytes())) null else "batched 512-expert top-10 NAX EXL3 output differs from rows=1 solo";
    }

    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        for (want, mag, try c.replaced()) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .replaces = "solo rows=1 Metal 4 NAX 512-expert top-10 EXL3 MoE",
                .nan = .{ .stated = "batched 512/10 NAX EXL3 preserves rows=1 solo bytes including NaN inputs" },
                .served = &shapes_512,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad_route_512 or c.mode == .bad_p32_splitk or c.mode == .bad_p64_splitk) .shapes else null,
        };
    }
};

pub fn append(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, slots: *[count_max]Case, made: *usize, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    inline for (std.enums.values(Mode)) |mode| {
        const label = "metal Qwen4 moe_exl3_512_row_invariance " ++ @tagName(mode);
        if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
            const elib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
            defer elib.deinit();
            const route = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot_gu = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot_gu.deinit();
            const r1 = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_route_rot_gu_r1_512", false);
            errdefer r1.deinit();
            const gu = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_gu_matmul", false);
            errdefer gu.deinit();
            const sw = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer sw.deinit();
            const dn = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_down_matmul", false);
            errdefer dn.deinit();
            const comb = try mtl.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer comb.deinit();
            const base_nax = family.metal_exl3_nax.nax_source;
            const nax_src = switch (mode) {
                .production, .unfused_gu => try a.dupe(u8, base_nax),
                .bad_route_512 => blk: {
                    const needle = "const uint slots = (ne + 31u) >> 5;";
                    if (std.mem.indexOf(u8, base_nax, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base_nax, needle, "const uint slots = 8u;");
                },
                .bad_p32_splitk => blk: {
                    const needle = "uint seg = 0u, seg_end = k_tiles / SK;";
                    if (std.mem.indexOf(u8, base_nax, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base_nax, needle, "uint seg = 0u, seg_end = IS_P64 ? (k_tiles / SK) : k_tiles;");
                },
                .bad_p64_splitk => blk: {
                    const needle = "uint seg = 0u, seg_end = k_tiles / SK;";
                    if (std.mem.indexOf(u8, base_nax, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base_nax, needle, "uint seg = 0u, seg_end = IS_P64 ? k_tiles : (k_tiles / SK);");
                },
            };
            defer a.free(nax_src);
            var nax = MoeNax.NaxPipes.load(device, nax_src, true) orelse return error.MoeNaxUnavailable;
            errdefer nax.deinit();
            if (mode == .unfused_gu) if (nax.gu_fused) |*gf| {
                for (0..4) |ci| for (0..2) |mi| gf[ci][mi].deinit();
                nax.gu_fused = null;
            };
            var sc_cfg: family.Config = undefined;
            sc_cfg.hidden = hidden_dim;
            sc_cfg.intermediate = inter_dim;
            sc_cfg.experts = num_experts;
            sc_cfg.top_k = top_k;
            const scratch = try device.buffer(try family.metal_exl3_nax.scratchBytes(&sc_cfg, 1), mtl.ResourceOptions.shared);
            errdefer scratch.deinit();
            const r1_cnt = try device.buffer(512, mtl.ResourceOptions.shared);
            errdefer r1_cnt.deinit();
            const c = &slots[made.*];
            c.* = .{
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
                    .max_rows = 1,
                },
                .mode = mode,
            };
            made.* += 1;
            try out.append(a, c.kernel(label));
        }
    }
}
