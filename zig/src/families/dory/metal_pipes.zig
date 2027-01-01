//! Metal pipeline families and specialized kernel source builders for Dory 1.0.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const ink_exl3_src = @import("inkling2_exl3_metal");
const exl3 = @import("../../core/exl3_projection.zig");
const frags = @import("../../core/frags.zig");
const config = @import("config.zig");

const Config = config.Config;

/// Reused 128x128 OCP E4M3FN Block-FP8 GEMM pipelines (NAX on M5 tensor units, dedicated Metal 3 otherwise).
pub const Fp8HeadPipes = union(enum) {
    nax: Nax,
    m3: [8]mtl.Pipeline, // m3_r8, m3_r16, m3_r32, m3_m1_argmax, m3_r16_argmax, m3_r32_argmax, m3_r64_argmax, m3_argmax_reduce

    pub const Nax = struct {
        gemm: [5]mtl.Pipeline, // r8, r16, r32, r64, pf64
        head: [4]mtl.Pipeline, // fused logit_eff + argmax: r8, r16, r32, r64
        reduce_argmax: mtl.Pipeline,
        gemm_nax41: ?[5]mtl.Pipeline = null,
        head_nax41: ?[4]mtl.Pipeline = null,
    };

    fn loadOptionalArray(comptime N: usize, device: mtl.Device, lib: mtl.Library, names: [N][:0]const u8, thr: [N]usize) ?[N]mtl.Pipeline {
        var out: [N]mtl.Pipeline = undefined;
        var made: usize = 0;
        for (names, thr, &out) |nm, need, *dst| {
            const p = mtl.Pipeline.initOptional(device, lib, nm, false) catch {
                for (out[0..made]) |prev| prev.deinit();
                return null;
            };
            if (p.maxThreads() < need) {
                p.deinit();
                for (out[0..made]) |prev| prev.deinit();
                return null;
            }
            dst.* = p;
            made += 1;
        }
        return out;
    }

    pub fn naxSource() []const u8 {
        return ks.nax ++ "\n" ++ ks.dory_fp8_head_nax;
    }

    pub fn load(device: mtl.Device) !Fp8HeadPipes {
        // TF_METAL_FP8_NAX41 is read before any library is built, so a malformed value is refused with nothing to free.
        const nax41 = try @import("sys").metal_fp8_nax41.read();
        const use_nax = device.tensorUnits();
        const source = if (use_nax) ink_exl3_src.fp8_matmul_nax else ks.dory_fp8_pre_m5;
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        if (use_nax) {
            const head_lib = try mtl.Library.fromSource(device, naxSource(), mtl.CompileOptions.mlx());
            defer head_lib.deinit();
            const gemm_names = [_][:0]const u8{
                "tf_ink2_fp8_gemm_nax_r8",
                "tf_ink2_fp8_gemm_nax_r16",
                "tf_ink2_fp8_gemm_nax_r32",
                "tf_ink2_fp8_gemm_nax_r64",
                "tf_ink2_fp8_gemm_nax_pf64",
            };
            const head_names = [_][:0]const u8{
                "tf_dory_fp8_head_nax_r8",
                "tf_dory_fp8_head_nax_r16",
                "tf_dory_fp8_head_nax_r32",
                "tf_dory_fp8_head_nax_r64",
            };
            var gemm: [5]mtl.Pipeline = undefined;
            var gm: usize = 0;
            errdefer for (gemm[0..gm]) |p| p.deinit();
            for (gemm_names, &gemm) |nm, *dst| {
                dst.* = try mtl.Pipeline.init(device, lib, nm, false);
                gm += 1;
            }
            var head: [4]mtl.Pipeline = undefined;
            var hm: usize = 0;
            errdefer for (head[0..hm]) |p| p.deinit();
            for (head_names, &head) |nm, *dst| {
                dst.* = try mtl.Pipeline.init(device, head_lib, nm, false);
                hm += 1;
            }
            const red = try mtl.Pipeline.init(device, head_lib, "tf_dory_fp8_head_reduce_argmax", false);
            const gemm41 = if (!nax41) null else loadOptionalArray(5, device, lib, .{
                "tf_ink2_fp8_gemm_nax41_r8",
                "tf_ink2_fp8_gemm_nax41_r16",
                "tf_ink2_fp8_gemm_nax41_r32",
                "tf_ink2_fp8_gemm_nax41_r64",
                "tf_ink2_fp8_gemm_nax41_pf64",
            }, .{ 32, 32, 32, 64, 128 });
            const head41 = if (!nax41) null else loadOptionalArray(4, device, head_lib, ks.dory_fp8_head_nax41.names, ks.dory_fp8_head_nax41.threads);
            return .{ .nax = .{ .gemm = gemm, .head = head, .reduce_argmax = red, .gemm_nax41 = gemm41, .head_nax41 = head41 } };
        }
        const names = [_][:0]const u8{
            "tf_dory_fp8_m3_r8",
            "tf_dory_fp8_m3_r16",
            "tf_dory_fp8_m3_r32",
            "tf_dory_fp8_m3_m1_argmax",
            "tf_dory_fp8_m3_r16_argmax",
            "tf_dory_fp8_m3_r32_argmax",
            "tf_dory_fp8_m3_r64_argmax",
            "tf_dory_fp8_m3_argmax_reduce",
        };
        var arr: [8]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (arr[0..made]) |p| p.deinit();
        for (names, &arr) |nm, *dst| {
            dst.* = try mtl.Pipeline.init(device, lib, nm, false);
            made += 1;
        }
        return .{ .m3 = arr };
    }

    pub fn deinit(p: *Fp8HeadPipes) void {
        switch (p.*) {
            .nax => |n| {
                if (n.head_nax41) |arr| for (arr) |x| x.deinit();
                if (n.gemm_nax41) |arr| for (arr) |x| x.deinit();
                for (n.gemm) |x| x.deinit();
                for (n.head) |x| x.deinit();
                n.reduce_argmax.deinit();
            },
            .m3 => |arr| for (arr) |x| x.deinit(),
        }
    }
};

/// Dense EXL3-K3/K4/K5 (mcg) Metal 4 NAX pipelines: single, split-K4, fused gate+up/qkvg, rotations.
pub const Exl3NaxPipes = struct {
    rot_in: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    rot_out_gu: mtl.Pipeline,
    rot_out_qkvg: mtl.Pipeline,
    single: [3][7]mtl.Pipeline,
    sk4: [3][7]mtl.Pipeline,
    gu: [3][7]mtl.Pipeline,
    qkvg: [3][7]mtl.Pipeline,
    deq_f16: [3]mtl.Pipeline,
    fp16_gemm_f32: mtl.Pipeline,

    pub fn band(rows: usize) usize {
        return if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else if (rows <= 32) 5 else 6;
    }

    pub fn bitsIndex(halves: u16) ?usize {
        return switch (halves) {
            6 => 0,
            8 => 1,
            10 => 2,
            else => null,
        };
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Exl3NaxPipes {
        const src = try exl3NaxSource(gpa);
        defer gpa.free(src);
        const lib = try mtl.Library.fromSource(device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var out: Exl3NaxPipes = undefined;
        var made: [92]mtl.Pipeline = undefined;
        var n_made: usize = 0;
        errdefer for (made[0..n_made]) |pp| pp.deinit();

        const rot_names = [_][:0]const u8{
            "tf_dory_exl3_rot_in",
            "tf_dory_exl3_rot_out",
            "tf_dory_exl3_rot_out_gu",
            "tf_dory_exl3_rot_out_qkvg",
        };
        for (rot_names) |nm| {
            made[n_made] = try mtl.Pipeline.init(device, lib, nm, false);
            n_made += 1;
        }
        out.rot_in = made[0];
        out.rot_out = made[1];
        out.rot_out_gu = made[2];
        out.rot_out_qkvg = made[3];

        const k_tags = [_][]const u8{ "k3", "k4", "k5" };
        const b_tags = [_][]const u8{ "m1", "m2", "m4", "m8", "m16", "m32", "pf" };
        var nm_buf: [64]u8 = undefined;
        for (k_tags, 0..) |kt, ki| {
            for (b_tags, 0..) |bt, bi| {
                const n0 = try std.fmt.bufPrintSentinel(&nm_buf, "tf_dory_exl3_{s}_{s}", .{ kt, bt }, 0);
                out.single[ki][bi] = try mtl.Pipeline.init(device, lib, n0, false);
                made[n_made] = out.single[ki][bi];
                n_made += 1;
                const n1 = try std.fmt.bufPrintSentinel(&nm_buf, "tf_dory_exl3_{s}_sk4_{s}", .{ kt, bt }, 0);
                out.sk4[ki][bi] = try mtl.Pipeline.init(device, lib, n1, false);
                made[n_made] = out.sk4[ki][bi];
                n_made += 1;
                const n2 = try std.fmt.bufPrintSentinel(&nm_buf, "tf_dory_exl3_{s}_gu_{s}", .{ kt, bt }, 0);
                out.gu[ki][bi] = try mtl.Pipeline.init(device, lib, n2, false);
                made[n_made] = out.gu[ki][bi];
                n_made += 1;
                const n3 = try std.fmt.bufPrintSentinel(&nm_buf, "tf_dory_exl3_{s}_qkvg_{s}", .{ kt, bt }, 0);
                out.qkvg[ki][bi] = try mtl.Pipeline.init(device, lib, n3, false);
                made[n_made] = out.qkvg[ki][bi];
                n_made += 1;
            }
            const np0 = try std.fmt.bufPrintSentinel(&nm_buf, "tf_dory_exl3_{s}_deq_f16", .{kt}, 0);
            out.deq_f16[ki] = try mtl.Pipeline.init(device, lib, np0, false);
            made[n_made] = out.deq_f16[ki];
            n_made += 1;
        }
        out.fp16_gemm_f32 = try mtl.Pipeline.init(device, lib, "tf_dory_fp16_gemm_f32", false);
        made[n_made] = out.fp16_gemm_f32;
        n_made += 1;
        return out;
    }

    pub fn deinit(p: *Exl3NaxPipes) void {
        p.rot_in.deinit();
        p.rot_out.deinit();
        p.rot_out_gu.deinit();
        p.rot_out_qkvg.deinit();
        for (p.single) |row| for (row) |x| x.deinit();
        for (p.sk4) |row| for (row) |x| x.deinit();
        for (p.gu) |row| for (row) |x| x.deinit();
        for (p.qkvg) |row| for (row) |x| x.deinit();
        p.fp16_gemm_f32.deinit();
        for (p.deq_f16) |x| x.deinit();
    }
};

/// True for wide-GPU hosts (Max / Ultra / 32+ GiB working set) that favor 8-SG EXL3 tiles.
pub fn isHighCoreDevice(dev: mtl.Device) bool {
    const nm = std.mem.span(dev.name());
    if (std.mem.indexOf(u8, nm, "Ultra") != null or std.mem.indexOf(u8, nm, "Max") != null) return true;
    return dev.maxWorkingSet() >= (32 << 30);
}

/// Dory dense EXL3 Metal 3 source specialized for 4-SG (Apple7/8) or 8-SG (Apple9 high-core) tile width.
pub fn exl3M3Source(a: std.mem.Allocator, high_core: bool) ![]u8 {
    return std.fmt.allocPrint(a, "#define DORY_M3_TILE_SGS {d}u\n{s}", .{ if (high_core) @as(u32, 8) else 4, ks.dory_exl3_pre_m5 });
}

/// Dense EXL3 Metal 3 simdgroup_matrix pipelines for pre-M5 GPUs and non-NAX matrices.
pub const Exl3M3Pipes = struct {
    pub const Family = struct {
        single: [3]mtl.Pipeline, // m8, m16, m32 (0-ULP)
        sk4: [3]mtl.Pipeline, // sk4_m8, sk4_m16, sk4_m32
        gu: [3]mtl.Pipeline, // gu_m8, gu_m16, gu_m32
        qkvg: [3]mtl.Pipeline, // qkvg_m8, qkvg_m16, qkvg_m32
        sk_gu: [3]mtl.Pipeline, // sk_gu_m8, sk_gu_m16, sk_gu_m32
        sk_qkvg: [3]mtl.Pipeline, // sk_qkvg_m8, sk_qkvg_m16, sk_qkvg_m32
        mv1: ?[6]mtl.Pipeline = null, // m1, sk_m1, gu_m1, qkvg_m1, sk_gu_m1, sk_qkvg_m1 (K3/K4/K5 mcg)
        mv4: ?[6]mtl.Pipeline = null, // m4, sk_m4, gu_m4, qkvg_m4, sk_gu_m4, sk_qkvg_m4 (K3/K4/K5 mcg, rows=2..4)

        fn deinit(f: *const Family) void {
            for (f.single) |x| x.deinit();
            for (f.sk4) |x| x.deinit();
            for (f.gu) |x| x.deinit();
            for (f.qkvg) |x| x.deinit();
            for (f.sk_gu) |x| x.deinit();
            for (f.sk_qkvg) |x| x.deinit();
            if (f.mv1) |mv| for (mv) |x| x.deinit();
            if (f.mv4) |mv| for (mv) |x| x.deinit();
        }
    };

    rot_in: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    rot_out_gu: mtl.Pipeline,
    rot_out_qkvg: mtl.Pipeline,
    k5_head_m1_argmax: mtl.Pipeline,
    k5_head_m1_raw: mtl.Pipeline,
    k5_head_m16_argmax: mtl.Pipeline,
    argmax_reduce: mtl.Pipeline,
    k3: Family,
    k4: Family,
    k5: Family,
    gen: Family,
    lut: mtl.Buffer, // 128 KB FP16 mcg codebook LUT (65536 * 2 B, 0-ULP bit-exact)
    tile_threads: usize, // 128 (4 SGs) on base Apple7/8, 256 (8 SGs) on Pro/Max/Ultra
    high_core: bool, // true on Max/Ultra (>= 32 GiB WS)

    pub fn band(p: *const Exl3M3Pipes, rows: usize) usize {
        if (rows <= 8) return 0;
        if (rows <= 32 or !p.high_core) return 1;
        return 2;
    }

    pub fn familyFor(p: *const Exl3M3Pipes, halves: u16, cb: exl3.format.Codebook) *const Family {
        if (cb == .mcg) {
            if (halves == 8) return &p.k4;
            if (halves == 6) return &p.k3;
            if (halves == 10) return &p.k5;
        }
        return &p.gen;
    }

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Exl3M3Pipes {
        const high_core = isHighCoreDevice(device);
        const src = try exl3M3Source(gpa, high_core);
        defer gpa.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_dory_exl3_m3_rot_in",
            "tf_dory_exl3_m3_rot_out",
            "tf_dory_exl3_m3_rot_out_gu",
            "tf_dory_exl3_m3_rot_out_qkvg",
            "tf_dory_exl3_m3_k5_head_m1_argmax",
            "tf_dory_exl3_m3_k5_head_m1_raw",
            "tf_dory_exl3_m3_k5_head_m16_argmax",
            "tf_dory_exl3_m3_argmax_reduce",
            "tf_dory_exl3_m3_k3_m8",
            "tf_dory_exl3_m3_k3_m16",
            "tf_dory_exl3_m3_k3_m32",
            "tf_dory_exl3_m3_k3_sk4_m8",
            "tf_dory_exl3_m3_k3_sk4_m16",
            "tf_dory_exl3_m3_k3_sk4_m32",
            "tf_dory_exl3_m3_k3_gu_m8",
            "tf_dory_exl3_m3_k3_gu_m16",
            "tf_dory_exl3_m3_k3_gu_m32",
            "tf_dory_exl3_m3_k3_qkvg_m8",
            "tf_dory_exl3_m3_k3_qkvg_m16",
            "tf_dory_exl3_m3_k3_qkvg_m32",
            "tf_dory_exl3_m3_k3_sk_gu_m8",
            "tf_dory_exl3_m3_k3_sk_gu_m16",
            "tf_dory_exl3_m3_k3_sk_gu_m32",
            "tf_dory_exl3_m3_k3_sk_qkvg_m8",
            "tf_dory_exl3_m3_k3_sk_qkvg_m16",
            "tf_dory_exl3_m3_k3_sk_qkvg_m32",
            "tf_dory_exl3_m3_k4_m8",
            "tf_dory_exl3_m3_k4_m16",
            "tf_dory_exl3_m3_k4_m32",
            "tf_dory_exl3_m3_k4_sk4_m8",
            "tf_dory_exl3_m3_k4_sk4_m16",
            "tf_dory_exl3_m3_k4_sk4_m32",
            "tf_dory_exl3_m3_k4_gu_m8",
            "tf_dory_exl3_m3_k4_gu_m16",
            "tf_dory_exl3_m3_k4_gu_m32",
            "tf_dory_exl3_m3_k4_qkvg_m8",
            "tf_dory_exl3_m3_k4_qkvg_m16",
            "tf_dory_exl3_m3_k4_qkvg_m32",
            "tf_dory_exl3_m3_k4_sk_gu_m8",
            "tf_dory_exl3_m3_k4_sk_gu_m16",
            "tf_dory_exl3_m3_k4_sk_gu_m32",
            "tf_dory_exl3_m3_k4_sk_qkvg_m8",
            "tf_dory_exl3_m3_k4_sk_qkvg_m16",
            "tf_dory_exl3_m3_k4_sk_qkvg_m32",
            "tf_dory_exl3_m3_k5_m8",
            "tf_dory_exl3_m3_k5_m16",
            "tf_dory_exl3_m3_k5_m32",
            "tf_dory_exl3_m3_k5_sk4_m8",
            "tf_dory_exl3_m3_k5_sk4_m16",
            "tf_dory_exl3_m3_k5_sk4_m32",
            "tf_dory_exl3_m3_k5_gu_m8",
            "tf_dory_exl3_m3_k5_gu_m16",
            "tf_dory_exl3_m3_k5_gu_m32",
            "tf_dory_exl3_m3_k5_qkvg_m8",
            "tf_dory_exl3_m3_k5_qkvg_m16",
            "tf_dory_exl3_m3_k5_qkvg_m32",
            "tf_dory_exl3_m3_k5_sk_gu_m8",
            "tf_dory_exl3_m3_k5_sk_gu_m16",
            "tf_dory_exl3_m3_k5_sk_gu_m32",
            "tf_dory_exl3_m3_k5_sk_qkvg_m8",
            "tf_dory_exl3_m3_k5_sk_qkvg_m16",
            "tf_dory_exl3_m3_k5_sk_qkvg_m32",
            "tf_dory_exl3_m3_gen_m8",
            "tf_dory_exl3_m3_gen_m16",
            "tf_dory_exl3_m3_gen_m32",
            "tf_dory_exl3_m3_gen_sk4_m8",
            "tf_dory_exl3_m3_gen_sk4_m16",
            "tf_dory_exl3_m3_gen_sk4_m32",
            "tf_dory_exl3_m3_gen_gu_m8",
            "tf_dory_exl3_m3_gen_gu_m16",
            "tf_dory_exl3_m3_gen_gu_m32",
            "tf_dory_exl3_m3_gen_qkvg_m8",
            "tf_dory_exl3_m3_gen_qkvg_m16",
            "tf_dory_exl3_m3_gen_qkvg_m32",
            "tf_dory_exl3_m3_gen_sk_gu_m8",
            "tf_dory_exl3_m3_gen_sk_gu_m16",
            "tf_dory_exl3_m3_gen_sk_gu_m32",
            "tf_dory_exl3_m3_gen_sk_qkvg_m8",
            "tf_dory_exl3_m3_gen_sk_qkvg_m16",
            "tf_dory_exl3_m3_gen_sk_qkvg_m32",
            "tf_dory_exl3_m3_k3_m1",
            "tf_dory_exl3_m3_k3_sk_m1",
            "tf_dory_exl3_m3_k3_gu_m1",
            "tf_dory_exl3_m3_k3_qkvg_m1",
            "tf_dory_exl3_m3_k3_sk_gu_m1",
            "tf_dory_exl3_m3_k3_sk_qkvg_m1",
            "tf_dory_exl3_m3_k3_m4",
            "tf_dory_exl3_m3_k3_sk_m4",
            "tf_dory_exl3_m3_k3_gu_m4",
            "tf_dory_exl3_m3_k3_qkvg_m4",
            "tf_dory_exl3_m3_k3_sk_gu_m4",
            "tf_dory_exl3_m3_k3_sk_qkvg_m4",
            "tf_dory_exl3_m3_k4_m1",
            "tf_dory_exl3_m3_k4_sk_m1",
            "tf_dory_exl3_m3_k4_gu_m1",
            "tf_dory_exl3_m3_k4_qkvg_m1",
            "tf_dory_exl3_m3_k4_sk_gu_m1",
            "tf_dory_exl3_m3_k4_sk_qkvg_m1",
            "tf_dory_exl3_m3_k4_m4",
            "tf_dory_exl3_m3_k4_sk_m4",
            "tf_dory_exl3_m3_k4_gu_m4",
            "tf_dory_exl3_m3_k4_qkvg_m4",
            "tf_dory_exl3_m3_k4_sk_gu_m4",
            "tf_dory_exl3_m3_k4_sk_qkvg_m4",
            "tf_dory_exl3_m3_k5_m1",
            "tf_dory_exl3_m3_k5_sk_m1",
            "tf_dory_exl3_m3_k5_gu_m1",
            "tf_dory_exl3_m3_k5_qkvg_m1",
            "tf_dory_exl3_m3_k5_sk_gu_m1",
            "tf_dory_exl3_m3_k5_sk_qkvg_m1",
            "tf_dory_exl3_m3_k5_m4",
            "tf_dory_exl3_m3_k5_sk_m4",
            "tf_dory_exl3_m3_k5_gu_m4",
            "tf_dory_exl3_m3_k5_qkvg_m4",
            "tf_dory_exl3_m3_k5_sk_gu_m4",
            "tf_dory_exl3_m3_k5_sk_qkvg_m4",
        };
        var arr: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (arr[0..made]) |pp| pp.deinit();
        for (names, &arr) |nm, *dst| {
            dst.* = try mtl.Pipeline.init(device, lib, nm, false);
            made += 1;
        }
        const lut = try device.buffer(65536 * 2, mtl.ResourceOptions.shared);
        errdefer lut.deinit();
        const lp = lut.slice(f16, 65536);
        for (lp, 0..) |*slot, s| {
            const x: u32 = ((@as(u32, @intCast(s)) *% 0xCBAC1FED) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
            const lo: f16 = @bitCast(@as(u16, @truncate(x)));
            const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
            slot.* = lo + hi;
        }
        const makeFam = struct {
            fn f(s: []const mtl.Pipeline, mv1: ?[]const mtl.Pipeline, mv4: ?[]const mtl.Pipeline) Family {
                return .{
                    .single = s[0..3].*,
                    .sk4 = s[3..6].*,
                    .gu = s[6..9].*,
                    .qkvg = s[9..12].*,
                    .sk_gu = s[12..15].*,
                    .sk_qkvg = s[15..18].*,
                    .mv1 = if (mv1) |m| m[0..6].* else null,
                    .mv4 = if (mv4) |m| m[0..6].* else null,
                };
            }
        }.f;
        return .{
            .rot_in = arr[0],
            .rot_out = arr[1],
            .rot_out_gu = arr[2],
            .rot_out_qkvg = arr[3],
            .k5_head_m1_argmax = arr[4],
            .k5_head_m1_raw = arr[5],
            .k5_head_m16_argmax = arr[6],
            .argmax_reduce = arr[7],
            .k3 = makeFam(arr[8..26], arr[80..86], arr[86..92]),
            .k4 = makeFam(arr[26..44], arr[92..98], arr[98..104]),
            .k5 = makeFam(arr[44..62], arr[104..110], arr[110..116]),
            .gen = makeFam(arr[62..80], null, null),
            .lut = lut,
            .tile_threads = if (high_core) 256 else 128,
            .high_core = high_core,
        };
    }

    pub fn deinit(p: *Exl3M3Pipes) void {
        p.lut.deinit();
        p.rot_in.deinit();
        p.rot_out.deinit();
        p.rot_out_gu.deinit();
        p.rot_out_qkvg.deinit();
        p.k5_head_m1_argmax.deinit();
        p.k5_head_m1_raw.deinit();
        p.k5_head_m16_argmax.deinit();
        p.argmax_reduce.deinit();
        p.k3.deinit();
        p.k4.deinit();
        p.k5.deinit();
        p.gen.deinit();
    }
};

/// Dory dense EXL3-K4 (mcg) Metal 4 NAX source (nax.h prepended, M5 tensor units only).
pub fn exl3NaxSource(a: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n{s}", .{ ks.nax, ks.dory_exl3_nax });
}

/// Dory glue source specialized for `head_dim` (`DORY_DH`), compiled with precise math.
pub const max_taps: usize = 5;

pub fn glueSource(a: std.mem.Allocator, head_dim: usize) ![]u8 {
    return std.fmt.allocPrint(a, "#define DORY_DH {d}\n{s}", .{ head_dim, ks.dory_glue });
}

/// Sliding (`sliding == true`) or full prompt attention source (NAX on M5, compact <= 8 KB Metal 3 on pre-M5).
pub fn attentionSource(device: mtl.Device, a: std.mem.Allocator, c: Config, ring: usize, sliding: bool) ![]u8 {
    const g_ratio = c.heads / c.kv_heads;
    const use_gqa_pa = device.tensorUnits() and g_ratio > 0 and g_ratio <= 32 and (32 % g_ratio == 0);
    const body = if (device.tensorUnits())
        try frags.source(device, a, if (use_gqa_pa) ks.dory_attention_gqa_nax else ks.dory_attention_nax)
    else
        try a.dupe(u8, ks.dory_prompt_attention_pre_m5);
    defer a.free(body);
    const f = c.factors();
    return std.fmt.allocPrint(
        a,
        "#define DH {d}\n#define NQ {d}\n#define G {d}\n#define KVH {d}\n#define WINDOW {d}\n#define RING {d}\n#define SCALE {e}f\n{s}",
        .{
            c.head_dim,
            c.heads,
            c.heads / c.kv_heads,
            c.kv_heads,
            if (sliding) c.window else 0,
            if (sliding) ring else 0,
            f.attn,
            body,
        },
    );
}

pub const SamplePipes = struct {
    full: mtl.Pipeline,
    slices: mtl.Pipeline,
    topk_rule: mtl.Pipeline,
    rule_1024: mtl.Pipeline,

    pub fn load(device: mtl.Device) !SamplePipes {
        const lib_full = try mtl.Library.fromSource(device, ks.nemotron_sample, mtl.CompileOptions.mlx());
        defer lib_full.deinit();
        const full = try mtl.Pipeline.init(device, lib_full, "tf_sample_full_f32", false);
        errdefer full.deinit();
        const slices = try mtl.Pipeline.init(device, lib_full, "tf_topk_slices_f32", false);
        errdefer slices.deinit();
        const lib_ink = try mtl.Library.fromSource(device, ks.inkling2_sample, mtl.CompileOptions.mlx());
        defer lib_ink.deinit();
        const topk_rule = try mtl.Pipeline.init(device, lib_ink, "tf_ink2_topk_rule_f32", false);
        errdefer topk_rule.deinit();
        const rule_1024 = try mtl.Pipeline.init(device, lib_ink, "tf_ink2_rule_1024_f32", false);
        errdefer rule_1024.deinit();
        if (full.maxThreads() < 1024 or slices.maxThreads() < 512 or topk_rule.maxThreads() < 64 or rule_1024.maxThreads() < 1024) {
            return error.UnsupportedDorySampleThreads;
        }
        return .{ .full = full, .slices = slices, .topk_rule = topk_rule, .rule_1024 = rule_1024 };
    }

    pub fn deinit(s: *SamplePipes) void {
        s.rule_1024.deinit();
        s.topk_rule.deinit();
        s.slices.deinit();
        s.full.deinit();
    }
};
