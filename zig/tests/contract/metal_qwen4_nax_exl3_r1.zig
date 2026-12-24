//! Contract cases for Qwen4 Metal 4 fused row-1 EXL3 MoE NAX kernels and bad-shared control.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;

pub const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
pub const ExpertDesc = extern struct {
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

pub fn depthK(s: spec.Shape) usize {
    return s.k;
}

const R1Mode = enum { mcg, mul1, mul1_8bpw, bad_shared };
pub const count_max = std.enums.values(R1Mode).len;
const exl3_r1_shapes = [_]spec.Shape{
    .{ .rows = 1, .n = 256, .k = 512 },
    .{ .rows = 1, .n = 640, .k = 512 },
};
const MoeBaseArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };

pub const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    ref_rig: rig.Rig,
    mode: R1Mode,
    gu_fused: mtl.Pipeline,
    dn_fused: mtl.Pipeline,
    gu_ref: mtl.Pipeline,
    swiglu_ref: mtl.Pipeline,
    dn_ref: mtl.Pipeline,
    comb_ref: mtl.Pipeline,
    shape: spec.Shape = exl3_r1_shapes[0],
    top_k: usize = 8,
    xrg_r: rig.Ref = undefined,
    xru_r: rig.Ref = undefined,
    slab_r: rig.Ref = undefined,
    dg_r: rig.Ref = undefined,
    du_r: rig.Ref = undefined,
    dd_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    wts_r: rig.Ref = undefined,
    sh_out_r: rig.Ref = undefined,
    sh_gate_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,
    act_r: rig.Ref = undefined,
    sd_r: rig.Ref = undefined,
    cnt_r: rig.Ref = undefined,
    out_r: rig.Ref = undefined,
    ref_out_r: rig.Ref = undefined,
    ref_sg_r: rig.Ref = undefined,
    ref_su_r: rig.Ref = undefined,
    ref_act_r: rig.Ref = undefined,
    ref_sd_r: rig.Ref = undefined,
    ref_bkt_r: rig.Ref = undefined,

    pub fn deinit(c: *Case) void {
        c.ref_rig.deinit();
        c.rig.deinit();
        c.comb_ref.deinit();
        c.dn_ref.deinit();
        c.swiglu_ref.deinit();
        c.gu_ref.deinit();
        c.dn_fused.deinit();
        c.gu_fused.deinit();
    }

    fn withShared(mode: R1Mode) bool {
        return mode != .mul1_8bpw;
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.ref_rig.reset();
        c.shape = s;
        c.top_k = if (s.n == 640) 10 else 8;
        const hidden = s.k;
        const inter = s.n;
        const ne = c.top_k;
        const is_8bpw = c.mode == .mul1_8bpw;
        const halves: u32 = if (is_8bpw) 16 else 8;
        const codebook: u32 = if (c.mode == .mcg) 1 else 2;
        const tile_b: usize = halves * 16;
        const gu_tbytes = (hidden / 16) * (inter / 16) * tile_b;
        const dn_tbytes = (inter / 16) * (hidden / 16) * tile_b;
        const su_h_bytes = hidden * 2;
        const sv_i_bytes = inter * 2;
        const per_exp = gu_tbytes * 2 + dn_tbytes + (su_h_bytes + sv_i_bytes) * 3;
        const slab = try c.a.alloc(u8, ne * per_exp);
        defer c.a.free(slab);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        rng.bytes(slab);
        var dg = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(dg);
        var du = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(du);
        var dd = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(dd);
        const setScales = struct {
            fn fillScale(buf: []u8, r: std.Random) void {
                for (0..buf.len / 2) |i| {
                    const v: f16 = @floatCast((r.float(f32) * 2.0 - 1.0) * 0.5);
                    std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(v), .little);
                }
            }
        }.fillScale;
        var off: usize = 0;
        for (0..ne) |e| {
            const g_off = off;
            off += gu_tbytes;
            const g_su = off;
            setScales(slab[g_su..][0..su_h_bytes], rng);
            off += su_h_bytes;
            const g_sv = off;
            setScales(slab[g_sv..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const u_off = off;
            off += gu_tbytes;
            const u_su = off;
            setScales(slab[u_su..][0..su_h_bytes], rng);
            off += su_h_bytes;
            const u_sv = off;
            setScales(slab[u_sv..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const d_off = off;
            off += dn_tbytes;
            const d_su = off;
            setScales(slab[d_su..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const d_sv = off;
            setScales(slab[d_sv..][0..su_h_bytes], rng);
            off += su_h_bytes;
            dg[e] = .{ .trellis = g_off, .su = g_su, .sv = g_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
            du[e] = .{ .trellis = u_off, .su = u_su, .sv = u_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
            dd[e] = .{ .trellis = d_off, .su = d_su, .sv = d_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (inter / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
        }
        if (fill == .nonfinite) {
            const bad_off: usize = @intCast(dd[1].sv);
            const nan_bits: u16 = @bitCast(std.math.nan(f16));
            for (0..128) |j| std.mem.writeInt(u16, slab[bad_off + j * 2 ..][0..2], nan_bits, .little);
        }
        c.slab_r = try c.rig.input(slab);
        const base = c.slab_r.buf.gpuAddress() + c.slab_r.off;
        for (0..ne) |e| inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
            d.trellis += base;
            d.su += base;
            d.sv += base;
        };
        const xrg = try c.a.alloc(f16, ne * hidden);
        defer c.a.free(xrg);
        const xru = try c.a.alloc(f16, ne * hidden);
        defer c.a.free(xru);
        for (xrg) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        for (xru) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        const picks = try c.a.alloc(i32, ne);
        defer c.a.free(picks);
        const wts = try c.a.alloc(u16, ne);
        defer c.a.free(wts);
        for (0..ne) |i| {
            picks[i] = @intCast((i * 3 + 1) % ne);
            wts[i] = spec.toBf16(0.125);
        }
        const sh_out = try c.a.alloc(u16, hidden);
        defer c.a.free(sh_out);
        for (sh_out) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const sh_gate = [_]u16{spec.toBf16(0.75)};
        const zeros = try c.a.alloc(u8, 512);
        defer c.a.free(zeros);
        @memset(zeros, 0);
        c.xrg_r = try c.rig.input(std.mem.sliceAsBytes(xrg));
        c.xru_r = try c.rig.input(std.mem.sliceAsBytes(xru));
        c.dg_r = try c.rig.input(std.mem.sliceAsBytes(dg));
        c.du_r = try c.rig.input(std.mem.sliceAsBytes(du));
        c.dd_r = try c.rig.input(std.mem.sliceAsBytes(dd));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.wts_r = try c.rig.input(std.mem.sliceAsBytes(wts));
        c.sh_out_r = try c.rig.input(std.mem.sliceAsBytes(sh_out));
        c.sh_gate_r = try c.rig.input(std.mem.sliceAsBytes(&sh_gate));
        c.sg_r = try c.rig.scratch(ne * inter * 4);
        c.su_r = try c.rig.scratch(ne * inter * 4);
        c.act_r = try c.rig.scratch(ne * inter * 2);
        c.sd_r = try c.rig.scratch(ne * hidden * 4);
        c.cnt_r = try c.rig.scratch(zeros.len);
        @memcpy(c.cnt_r.buf.contents()[c.cnt_r.off..][0..zeros.len], zeros);
        c.out_r = try c.rig.output(hidden * 2);
        c.ref_sg_r = try c.ref_rig.scratch(ne * inter * 4);
        c.ref_su_r = try c.ref_rig.scratch(ne * inter * 4);
        c.ref_act_r = try c.ref_rig.scratch(ne * inter * 2);
        c.ref_sd_r = try c.ref_rig.scratch(ne * hidden * 4);
        c.ref_bkt_r = try c.ref_rig.scratch(256);
        c.ref_out_r = try c.ref_rig.output(hidden * 2);
        return true;
    }

    pub fn run(c: *Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const hidden = c.shape.k;
        const inter = c.shape.n;
        const gu_args: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = 0 };
        const dn_args: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(withShared(c.mode)) };
        const dn_cnt_off = std.mem.alignForward(usize, c.top_k * (inter / 128) * 4, 16);
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.gu_fused);
        inline for (.{ c.xrg_r, c.xru_r, c.dg_r, c.du_r, c.dd_r, c.picks_r, c.sg_r, c.su_r, c.act_r, c.cnt_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&gu_args), 10);
        e.dispatchGroups(.{ .width = inter / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.dn_fused);
        inline for (.{ c.act_r, c.dd_r, c.picks_r, c.wts_r, c.sh_out_r, c.sh_gate_r, c.sd_r, c.out_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(c.cnt_r.buf, c.cnt_r.off + dn_cnt_off, 8);
        e.setBytes(std.mem.asBytes(&dn_args), 9);
        e.dispatchGroups(.{ .width = hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
        const cnt_words = std.mem.bytesAsSlice(u32, c.cnt_r.buf.contents()[c.cnt_r.off..][0..512]);
        for (cnt_words) |w| if (w != 0) return error.Qwen4R1CounterNotReset;
    }

    pub fn count(c: *Case) usize {
        return c.shape.k;
    }

    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        const pass = c.ref_rig.begin();
        const e = pass.e;
        const hidden = c.shape.k;
        const inter = c.shape.n;
        const nargs: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = 0 };
        const bargs: MoeBaseArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .has_shared = @intFromBool(withShared(c.mode)) };
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.gu_ref);
        inline for (.{ c.xrg_r, c.xru_r, c.dg_r, c.du_r, c.picks_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_sg_r, c.ref_su_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&nargs), 10);
        e.dispatchGroups(.{ .width = inter / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.swiglu_ref);
        inline for (.{ c.ref_sg_r, c.ref_su_r, c.dg_r, c.du_r, c.dd_r, c.picks_r, c.ref_act_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&bargs), 7);
        e.setBuffer(c.ref_bkt_r.buf, c.ref_bkt_r.off, 8);
        e.dispatchGroups(.{ .width = inter / 128, .height = c.top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.dn_ref);
        inline for (.{ c.ref_act_r, c.dd_r, c.picks_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_sd_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&nargs), 7);
        e.dispatchGroups(.{ .width = hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.comb_ref);
        inline for (.{ c.ref_sd_r, c.dd_r, c.picks_r, c.wts_r, c.sh_out_r, c.sh_gate_r, c.ref_out_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&bargs), 7);
        e.setBuffer(c.ref_bkt_r.buf, c.ref_bkt_r.off, 8);
        e.dispatchGroups(.{ .width = hidden / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try c.ref_rig.finish(pass);
        const ref_bf16 = std.mem.bytesAsSlice(u16, try c.ref_rig.outputBytes());
        for (ref_bf16, want, mag) |v, *w, *m| {
            w.* = spec.fromBf16(v);
            m.* = 0.0;
        }
    }

    pub fn bounds(_: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 1, .out = .bf16, .served = &exl3_r1_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad_shared) .shapes else null,
        };
    }
};

pub fn append(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, slots: *[count_max]Case, made: *usize, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    inline for (std.enums.values(R1Mode)) |mode| {
        const label = "metal Qwen4 moe_exl3_nax_r1_fused " ++ @tagName(mode);
        if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
            const sfx = switch (mode) {
                .mcg => "mcg",
                .mul1, .bad_shared => "mul1",
                .mul1_8bpw => "mul1_8bpw",
            };
            const base = family.metal_exl3_nax.nax_source;
            const fsrc = if (mode != .bad_shared) try a.dupe(u8, base) else blk: {
                const needle = "out[base + tid] = bfloat(float(bfloat(acc_hi)) + float(gated));";
                if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                break :blk try std.mem.replaceOwned(u8, a, base, needle, "out[base + tid] = bfloat(acc_hi);");
            };
            defer a.free(fsrc);
            const flib = try mtl.Library.fromSource(device, fsrc, mtl.CompileOptions.mlx());
            defer flib.deinit();
            const rlib = try mtl.Library.fromSource(device, family.metal_exl3_nax.nax_source, mtl.CompileOptions.mlx());
            defer rlib.deinit();
            const blib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
            defer blib.deinit();
            const gu_f = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_nax_gu_swiglu_m1_" ++ sfx, false);
            errdefer gu_f.deinit();
            const dn_f = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_nax_down_comb_m1_" ++ sfx, false);
            errdefer dn_f.deinit();
            const gu_r = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_nax_gu_m1_" ++ sfx, false);
            errdefer gu_r.deinit();
            const sw_r = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer sw_r.deinit();
            const dn_r = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_nax_down_m1_" ++ sfx, false);
            errdefer dn_r.deinit();
            const cb_r = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer cb_r.deinit();
            const c = &slots[made.*];
            c.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .ref_rig = .{ .a = a, .device = device, .queue = queue },
                .mode = mode,
                .gu_fused = gu_f,
                .dn_fused = dn_f,
                .gu_ref = gu_r,
                .swiglu_ref = sw_r,
                .dn_ref = dn_r,
                .comb_ref = cb_r,
            };
            made.* += 1;
            try out.append(a, c.kernel(label));
        }
    }
}
