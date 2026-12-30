//! Bit-exact FITQ 2.0 Metal 3.2 decode GEMV contracts, FP64 audit, and seven adversarial controls.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const v2 = plan.v2;
const ref = @import("metal_fitq_v2_ref.zig");
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const options = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };
const v2_sha256 = [15][]const u8{
    "c5a9922f5feafe38da74f9b912735f837dc8a1525357e64a6cf4b3e1e698f161", "372e7d4abcb125ae53b9cc2e85a4945d91f59f1610f487ba39f40c5ca3b234c6", "02aa98b573a890c9c8fffa293a70e58f90108b92872a88ab3bf3d83e1e7b7e28", "992e9c5793df2bc41eae9c911e2d31acd41c494500257b2f2ac14098f9d4f6f6", "be686f918013246574560c189031a01c0e4bf990038c4ef17f5f8c8f701b1701",
    "ed3fd012903dd76d55031ba3a2da410ba3d7d26383442902e52024067baf999c", "07ac8c524bb544d8a4cef7c885c2636e80e932ce19a1f0749135fb40cdc6a184", "f9e668e159228a7c4d40eb6f8b91bd162d63ba3287af559b852038a37a12121b", "00aa0d66258d3b65020de98fef1c3773b72e4ab8afd867a2397cd0f2b05c76dd", "34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374",
    "4eea9e7590868ffb827f4916e0fc214755cc938d8fc71e42ea2afde267236d99", "96fa36f4a473060752f4c24fea1a7bd6e5e1806b1366e85ff4aec5dcfb88b1f7", "7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba", "3b02281d00a0df2552d8f16f109230ffd433ebf8d8afa8f1ee3d96e1a1d9e706", "be7c335ae67f6174274b5279b96172dbd51c64435f5eea4ae46796c92b6bf938",
};
fn pipeOf(device: M.Device, lib: M.Library, sym: []const u8) !M.Pipeline {
    return M.Pipeline.init(device, lib, sym, false);
}
const CaseCfg = struct {
    code: u32,
    m: usize,
    dr: u32,
    n: usize,
    k: usize,
    sk: u32,
    ri: u32 = 1,
    ro: u32 = 1,
    ow: usize = 0,
    ox: usize = 0,
    out_f32: bool = true,
    corrupt_scale: bool = false,
    repeats: usize = 1,
    zero_output: bool = false,
    non_finite: bool = false,
    stress_cancel: bool = false,
    shared_backing: bool = false,
    sym: ?[]const u8 = null,
    want_copy: ?[]u8 = null,
};
fn runCase(a: std.mem.Allocator, device: M.Device, lib_g: M.Library, r: *R.Rig, cfg: CaseCfg, out_copy: ?[]u8, fp64_max: *f64) !bool {
    r.reset();
    const s_row = try a.alloc(f32, cfg.n);
    defer a.free(s_row);
    for (s_row, 0..) |*v, i| v.* = if (cfg.stress_cancel) 1.0 else 0.02 + 0.001 * @as(f32, @floatFromInt((i * 13) % 37));
    const raw = try a.alloc(u8, @intCast(try v2.payloadBytes(@intCast(cfg.n), @intCast(cfg.k), cfg.code)));
    defer a.free(raw);
    var st_w: u32 = 0xA1B20001 +% cfg.code *% 31;
    for (raw) |*b| b.* = @truncate(ref.xorshift(&st_w) >> 16);
    const x = try a.alloc(f32, cfg.m * cfg.k);
    defer a.free(x);
    var st: u32 = 0x55667788;
    for (x, 0..) |*v, i| v.* = if (cfg.stress_cancel) (if (i % cfg.k == 0) 65504.0 else if (i % cfg.k == 1) 0.25 else if (i % cfg.k == cfg.k - 1) -65504.0 else 0.0) else @as(f32, @floatFromInt(@as(i32, @intCast(ref.xorshift(&st) & 0xFFFF)) - 32768)) / 32768.0;
    if (cfg.non_finite) {
        if (cfg.k >= 320) x[19 * 16 + 7] = @bitCast(@as(u32, 0x7FC01234));
        if (cfg.k >= 512) x[23 + 64] = std.math.inf(f32);
        if (cfg.k >= 128) {
            x[37] = -std.math.inf(f32);
            x[5] = @bitCast(@as(u32, 0x7F800001));
        }
        s_row[3] = std.math.inf(f32);
        s_row[7] = @bitCast(@as(u32, 0x7FC00042));
    }
    const si_bytes = try a.alloc(u8, @intCast(try v2.signBytes(cfg.k)));
    const so_bytes = try a.alloc(u8, @intCast(try v2.signBytes(cfg.n)));
    defer a.free(si_bytes);
    defer a.free(so_bytes);
    for (si_bytes) |*b| b.* = @truncate(ref.xorshift(&st) >> 8);
    for (so_bytes) |*b| b.* = @truncate(ref.xorshift(&st) >> 8);
    const x_eff = try a.dupe(f32, x);
    defer a.free(x_eff);
    if (cfg.ri == 128) ref.refRot128In(x, si_bytes, true, cfg.m, cfg.k, x_eff);
    const out_bytes = cfg.m * cfg.n * (if (cfg.out_f32) @as(usize, 4) else 2);
    const want = try a.alloc(u8, out_bytes);
    defer a.free(want);
    try ref.refGemvExact(a, raw, s_row, x_eff, cfg.code, cfg.m, cfg.n, cfg.k, cfg.sk, cfg.ro, so_bytes, cfg.out_f32, want);
    if (cfg.want_copy) |dst| @memcpy(dst, want);
    if (cfg.out_f32 and !cfg.non_finite and !cfg.corrupt_scale and !cfg.stress_cancel and cfg.n <= 512) {
        const d64 = try ref.auditFp64Bound(a, raw, s_row, x, cfg.code, cfg.m, cfg.n, cfg.k, cfg.ri, si_bytes, cfg.ro, so_bytes, @alignCast(std.mem.bytesAsSlice(f32, want)));
        if (d64 > fp64_max.*) fp64_max.* = d64;
    }
    if (cfg.corrupt_scale) s_row[0] *= 1.5;
    const wp = try a.alloc(u8, raw.len + cfg.ow);
    const xp = try a.alloc(u8, x.len * 4 + cfg.ox);
    defer a.free(wp);
    defer a.free(xp);
    @memset(wp, 0xEE);
    @memcpy(wp[cfg.ow..][0..raw.len], raw);
    @memset(xp, 0xDD);
    @memcpy(xp[cfg.ox..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    const rw = try r.input(wp);
    const rs = try r.input(std.mem.sliceAsBytes(s_row));
    const rx = try r.input(xp);
    const rsi = try r.input(si_bytes);
    const rso = try r.input(so_bytes);
    const rxr = try r.scratch(x.len * 4);
    var rp: R.Ref = undefined;
    var ry: R.Ref = undefined;
    var w_ref: R.Ref = .{ .buf = rw.buf, .off = rw.off + cfg.ow };
    var x_ref: R.Ref = .{ .buf = rx.buf, .off = rx.off + cfg.ox };
    if (cfg.shared_backing) {
        const seg = 256 * 1024;
        const pool = try r.output(seg * 4);
        w_ref = .{ .buf = pool.buf, .off = pool.off };
        x_ref = .{ .buf = pool.buf, .off = pool.off + seg };
        rp = .{ .buf = pool.buf, .off = pool.off + seg * 2 };
        ry = .{ .buf = pool.buf, .off = pool.off + seg * 3 };
        @memcpy(pool.buf.contents()[w_ref.off..][0..raw.len], raw);
        @memcpy(pool.buf.contents()[x_ref.off..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    } else {
        rp = try r.scratch(@max(1, @as(usize, cfg.sk)) * cfg.m * cfg.n * 4);
        ry = try r.output(out_bytes);
        if (cfg.zero_output) @memset(r.bytes(ry, out_bytes), 0);
    }
    const args = v2.GemvArgs{ .n = @intCast(cfg.n), .k = @intCast(cfg.k), .rows = @intCast(cfg.m), .rot_out = cfg.ro, .has_out_signs = @intFromBool(cfg.ro == 128), .out_f32 = @intFromBool(cfg.out_f32), .split_k = cfg.sk, .code = cfg.code };
    const need_post = (args.split_k > 1 or cfg.ro == 128);
    var gargs = args;
    gargs.rows = cfg.dr;
    if (need_post) gargs.out_f32 = 1;
    const sym = cfg.sym orelse try v2.gemvKernel(gargs);
    const pg = try pipeOf(device, lib_g, sym);
    defer pg.deinit();
    const pr = try pipeOf(device, lib_g, if (cfg.ro == 128) "tf_fitq2_gemv_reduce_sk_rot128" else "tf_fitq2_gemv_reduce_sk");
    defer pr.deinit();
    const pin = try pipeOf(device, lib_g, "tf_fitq2_rot128_in");
    defer pin.deinit();
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    var first_got: ?[]u8 = null;
    defer if (first_got) |fg| a.free(fg);
    for (0..cfg.repeats) |_| {
        const pass = r.begin();
        var xg = x_ref;
        if (cfg.ri == 128) {
            try v2.encodeRot128In(pass.e, pin, x_ref, rsi, rxr, @intCast(cfg.m), @intCast(cfg.k), 1);
            xg = rxr;
        }
        try v2.encodeGemvG1(pass.e, pg, sym, w_ref, rs, xg, if (need_post) rp else ry, rp, gargs);
        if (need_post) try v2.encodeReduce(pass.e, pr, pr, rp, rso, ry, args);
        try r.finish(pass);
        if (!try r.intact()) return error.FitqGuard;
        if (!std.mem.eql(u8, before, try r.inputBytes())) return false;
        const got = r.bytes(ry, out_bytes);
        if (first_got == null) first_got = try a.dupe(u8, got) else if (!std.mem.eql(u8, first_got.?, got)) return false;
        if (!ref.equalBytes(want, got, cfg.out_f32, cfg.non_finite)) return false;
        if (cfg.non_finite and ref.countNonFinite(got, cfg.out_f32) == 0) return false;
        if (out_copy) |dst| @memcpy(dst, got);
    }
    return true;
}
fn checkSha(a: std.mem.Allocator, r: *R.Rig, pipe: M.Pipeline, code: u32, off_t: usize, off_o: usize, corrupt: bool) !bool {
    r.reset();
    const ntiles: usize = 256;
    const in_bytes = try a.alloc(u8, ntiles * v2.specs[code].W * 4 + off_t);
    defer a.free(in_bytes);
    @memset(in_bytes, 0xCC);
    var st: u32 = 0x12345678;
    for (0..ntiles * v2.specs[code].W) |i| std.mem.writeInt(u32, in_bytes[off_t + i * 4 ..][0..4], ref.xorshift(&st), .little);
    if (corrupt) in_bytes[off_t + 3] ^= 1;
    const tin = try r.input(in_bytes);
    const out = try r.output(ntiles * 256 + off_o);
    const pass = r.begin();
    pass.e.setPipeline(pipe);
    pass.e.setBuffer(tin.buf, tin.off + off_t, 0);
    pass.e.setBuffer(out.buf, out.off + off_o, 1);
    pass.e.setValue(code, 2);
    pass.e.setValue(@as(u32, ntiles), 3);
    pass.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    if (!try r.intact()) return error.FitqGuard;
    var dig: [32]u8 = undefined;
    Sha256.hash(out.buf.contents()[out.off + off_o ..][0 .. ntiles * 256], &dig, .{});
    const hex = std.fmt.bytesToHex(dig, .lower);
    return std.mem.eql(u8, &hex, v2_sha256[code]);
}
fn isErr(res: anytype, want: anyerror) bool {
    return if (res) |_| false else |e| e == want;
}
fn checkAliasAndAlignRefusals(device: M.Device, lib_g: M.Library, r: *R.Rig) !bool {
    r.reset();
    const pool = try r.output(65536);
    @memset(pool.buf.contents()[pool.off..][0..65536], 0);
    const rw: R.Ref, const rs: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off }, .{ .buf = pool.buf, .off = pool.off + 8192 } };
    const rx: R.Ref, const rx_ov: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off + 8704 }, .{ .buf = pool.buf, .off = pool.off + 8960 } };
    const rx_mis: R.Ref = .{ .buf = pool.buf, .off = pool.off + 8706 };
    const ry: R.Ref, const rp: R.Ref = .{ .{ .buf = pool.buf, .off = pool.off + 16384 }, .{ .buf = pool.buf, .off = 24576 + pool.off } };
    @memset(pool.buf.contents()[rx.off..][0..512], 0xA5);
    var before: [512]u8 = undefined;
    @memcpy(&before, pool.buf.contents()[rx.off..][0..512]);
    const ga0 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 0, .code = 10 };
    const ga1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    const ga2 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 10 };
    const s1 = try v2.gemvKernel(ga1);
    const s2 = try v2.gemvKernel(ga2);
    const pg1, const pg2 = .{ try pipeOf(device, lib_g, s1), try pipeOf(device, lib_g, s2) };
    const pr, const pin = .{ try pipeOf(device, lib_g, "tf_fitq2_gemv_reduce_sk"), try pipeOf(device, lib_g, "tf_fitq2_rot128_in") };
    defer for ([_]M.Pipeline{ pg1, pg2, pr, pin }) |p| p.deinit();
    const pass = r.begin();
    const ok0 = isErr(v2.gemvKernel(ga0), error.InvalidSplitK) and isErr(v2.encodeGemvG1(pass.e, pg1, s1, rw, rs, rx, ry, rp, ga0), error.InvalidSplitK) and isErr(v2.encodeReduce(pass.e, pr, pr, rp, rs, ry, ga0), error.InvalidSplitK);
    const ok1 = isErr(v2.encodeGemvG1(pass.e, pg1, s1, rw, rs, rx, rx, rp, ga1), error.AliasedBuffer) and isErr(v2.encodeGemvG1(pass.e, pg1, s1, rw, rs, rx, rx_ov, rp, ga1), error.AliasedBuffer) and isErr(v2.encodeGemvG1(pass.e, pg1, s1, rw, rs, rx_mis, ry, rp, ga1), error.MisalignedBuffer);
    try v2.encodeGemvG1(pass.e, pg1, s1, rw, rs, rx, ry, rp, ga1);
    const ok2 = isErr(v2.encodeGemvG1(pass.e, pg2, s2, rw, rs, rx, ry, rx, ga2), error.AliasedBuffer) and isErr(v2.encodeGemvG1(pass.e, pg2, s2, rw, rs, rx, ry, rx_ov, ga2), error.AliasedBuffer);
    try v2.encodeGemvG1(pass.e, pg2, s2, rw, rs, rx, ry, rp, ga2);
    const ok_rr = isErr(v2.encodeRot128In(pass.e, pin, rx, rs, rx, 1, 128, 0), error.AliasedBuffer) and isErr(v2.encodeReduce(pass.e, pr, pr, rp, rs, rp, ga1), error.AliasedBuffer);
    try r.finish(pass);
    return ok0 and ok1 and ok2 and ok_rr and (try r.intact()) and std.mem.eql(u8, &before, pool.buf.contents()[rx.off..][0..512]);
}
fn compileCtl(a: std.mem.Allocator, device: M.Device, def: []const u8) !M.Library {
    const src = try std.mem.concat(a, u8, &.{ def, sources.core_fitq2_gemv });
    defer a.free(src);
    return M.Library.fromSource(device, src, options);
}
fn checkRawAliasTrips(a: std.mem.Allocator, device: M.Device, lib_g: M.Library, r: *R.Rig) !bool {
    r.reset();
    var x: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const rx = try r.input(std.mem.sliceAsBytes(&x));
    const rsi = try r.input(&@as([16]u8, @splat(0)));
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    const pin = try pipeOf(device, lib_g, "tf_fitq2_rot128_in");
    defer pin.deinit();
    const pass = r.begin();
    pass.e.setPipeline(pin);
    pass.e.setBuffer(rx.buf, rx.off, 0);
    pass.e.setBuffer(rsi.buf, rsi.off, 1);
    pass.e.setBuffer(rx.buf, rx.off, 2);
    pass.e.setValue([4]u32{ 1, 128, 0, 0 }, 3);
    pass.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    return !std.mem.eql(u8, before, try r.inputBytes());
}
pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ", s) == null and std.mem.indexOf(u8, s, "fitq") == null) return;
    const lib_g = try M.Library.fromSource(device, sources.core_fitq2_gemv, options);
    defer lib_g.deinit();
    const lib_f16 = try compileCtl(a, device, "#define TF_FQ2_CTL_F16_ACC 1\n");
    const lib_nf = try compileCtl(a, device, "#define TF_FQ2_CTL_FLUSH_NF 1\n");
    const lib_rep = try compileCtl(a, device, "#define TF_FQ2_CTL_BAD_REPEAT 1\n");
    const lib_mut = try compileCtl(a, device, "#define TF_FQ2_CTL_MUTATE_IN 1\n");
    defer lib_f16.deinit();
    defer lib_nf.deinit();
    defer lib_rep.deinit();
    defer lib_mut.deinit();
    var r: R.Rig = .{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    var passed: usize = 0;
    var failed: usize = 0;
    var caught: usize = 0;
    var fp64_max: f64 = 0.0;
    const p_unp = try pipeOf(device, lib_g, "tf_fitq2_unpack_tiles");
    defer p_unp.deinit();
    for (0..15) |ci| if (try checkSha(a, &r, p_unp, @intCast(ci), 0, 0, false)) {
        passed += 1;
    } else {
        failed += 1;
    };
    for ([_][2]usize{ .{ 4, 4 }, .{ 8, 8 }, .{ 12, 12 } }) |offs| if (try checkSha(a, &r, p_unp, 10, offs[0], offs[1], false)) {
        passed += 1;
    } else {
        failed += 1;
    };
    if (failed == 0) std.debug.print("PASS exact FITQ2 unpack: 15/15 SHA-256 + misaligned (+4/+8/+12) witnesses\n", .{});
    const f_mat = failed;
    const cases = [_]CaseCfg{
        .{ .code = 0, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 1, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 2, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1 },
        .{ .code = 3, .m = 4, .dr = 4, .n = 144, .k = 144, .sk = 2 },
        .{ .code = 4, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128 },
        .{ .code = 5, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .sym = "tf_fitq2_gemv_bw_fq2_1_sg1" },
        .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .out_f32 = false, .sym = "tf_fitq2_gemv_bw_fq2_1_sg2" },
        .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .ow = 4, .ox = 8, .sym = "tf_fitq2_gemv_bw_fq2_1" },
        .{ .code = 6, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2, .ri = 128, .ro = 128 },
        .{ .code = 6, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .out_f32 = false },
        .{ .code = 7, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 8, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ow = 4, .ox = 4 },
        .{ .code = 8, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .sym = "tf_fitq2_gemv_bw_fq3_1_sg1" },
        .{ .code = 8, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 8, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128 },
        .{ .code = 9, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ri = 128, .ro = 128, .sym = "tf_fitq2_gemv_bw_fq3p5_1_sg1" },
        .{ .code = 9, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .ow = 8, .ox = 12, .sym = "tf_fitq2_gemv_bw_fq3p5_1_sg2" },
        .{ .code = 9, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .sym = "tf_fitq2_gemv_bw_fq3p5_1" },
        .{ .code = 9, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 9, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .out_f32 = false },
        .{ .code = 10, .m = 1, .dr = 1, .n = 144, .k = 144, .sk = 1, .ow = 8, .ox = 12 },
        .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128, .out_f32 = false },
        .{ .code = 10, .m = 1, .dr = 1, .n = 15360, .k = 128, .sk = 1 },
        .{ .code = 10, .m = 1, .dr = 1, .n = 15360, .k = 128, .sk = 2 },
        .{ .code = 10, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 10, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .repeats = 5 },
        .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .shared_backing = true },
        .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .stress_cancel = true },
        .{ .code = 11, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .sym = "tf_fitq2_gemv_bw_fq5_1_sg1" },
        .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .ow = 12, .ox = 4, .sym = "tf_fitq2_gemv_bw_fq5_1_sg2" },
        .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .sym = "tf_fitq2_gemv_bw_fq5_1" },
        .{ .code = 12, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 12, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 2, .out_f32 = false },
        .{ .code = 13, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 14, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .sym = "tf_fitq2_gemv_bw_fq6_1_sg1" },
        .{ .code = 14, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 2, .ow = 4, .ox = 4, .sym = "tf_fitq2_gemv_bw_fq6_1_sg2" },
        .{ .code = 14, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .sym = "tf_fitq2_gemv_bw_fq6_1" },
        .{ .code = 14, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 2 },
        .{ .code = 14, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4 },
        .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .ri = 128, .ro = 128, .ow = 1, .ox = 4 },
        .{ .code = 15, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = 1, .out_f32 = false },
        .{ .code = 15, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = 2, .out_f32 = false },
        .{ .code = 15, .m = 4, .dr = 4, .n = 144, .k = 512, .sk = 4 },
        .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 8, .ri = 128, .ro = 128, .out_f32 = false },
        .{ .code = 12, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 12, .ri = 128, .ro = 128, .out_f32 = true },
        .{ .code = 12, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 16, .ri = 128, .ro = 128, .out_f32 = false },
    };
    for (cases) |tc| if (try runCase(a, device, lib_g, &r, tc, null, &fp64_max)) {
        passed += 1;
    } else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 code={d} m={d} sk={d} f32={any}\n", .{ tc.code, tc.m, tc.sk, tc.out_f32 });
    };
    if (failed == f_mat) std.debug.print("PASS exact FITQ2 15-code+plain8 Apex matrix: {d} cases bit-exact (max_abs=0.0)\n", .{cases.len});
    const f_inv = failed;
    for ([_]u32{ 6, 8, 9, 10, 12, 14, 15 }) |cd| {
        const sk = v2.chooseSplitK(256, 512, cd);
        const y1 = try a.alloc(u8, 1024);
        const y2 = try a.alloc(u8, 2048);
        const y4 = try a.alloc(u8, 4096);
        defer a.free(y1);
        defer a.free(y2);
        defer a.free(y4);
        const ok1 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = sk }, y1, &fp64_max);
        const ok2 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = sk }, y2, &fp64_max);
        const ok4 = try runCase(a, device, lib_g, &r, .{ .code = cd, .m = 4, .dr = 4, .n = 256, .k = 512, .sk = sk }, y4, &fp64_max);
        if (ok1 and ok2 and ok4 and std.mem.eql(u8, y1, y2[0..1024]) and std.mem.eql(u8, y2, y4[0..2048])) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL exact FITQ2 row-invariance code={d}\n", .{cd});
        }
    }
    if (failed == f_inv) std.debug.print("PASS exact FITQ2 row-invariance: M=1,2,4 byte-identical per row across fq2..fq6+plain8\n", .{});
    const f_fq5 = failed;
    {
        const base_sk = v2.chooseSplitK(256, 512, 12);
        if (base_sk != 8) {
            failed += 1;
            std.debug.print("FAIL exact FITQ2 FQ5 base chooseSplitK={d} expected 8\n", .{base_sk});
        }
        var all_codes_8 = true;
        for (0..16) |ci| {
            if (v2.chooseSplitK(256, 512, @intCast(ci)) != 8) all_codes_8 = false;
        }
        if (!all_codes_8) {
            failed += 1;
            std.debug.print("FAIL exact FITQ2 chooseSplitK(256,512) not 8 for every code\n", .{});
        }
        const y1 = try a.alloc(u8, 1024);
        const y2 = try a.alloc(u8, 2048);
        const y4 = try a.alloc(u8, 4096);
        const w1 = try a.alloc(u8, 1024);
        defer a.free(y1);
        defer a.free(y2);
        defer a.free(y4);
        defer a.free(w1);
        const ok1 = try runCase(a, device, lib_g, &r, .{ .code = 12, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 8, .want_copy = w1 }, y1, &fp64_max);
        const ok2 = try runCase(a, device, lib_g, &r, .{ .code = 12, .m = 2, .dr = 2, .n = 256, .k = 512, .sk = 8 }, y2, &fp64_max);
        const ok4 = try runCase(a, device, lib_g, &r, .{ .code = 12, .m = 4, .dr = 4, .n = 256, .k = 512, .sk = 8 }, y4, &fp64_max);
        var diff_bytes: usize = 0;
        for (y1, w1) |g, w| {
            if (g != w) diff_bytes += 1;
        }
        const ok = ok1 and ok2 and ok4 and diff_bytes == 0 and std.mem.eql(u8, y1, y2[0..1024]) and std.mem.eql(u8, y1, y4[0..1024]);
        if (ok) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL exact FITQ2 FQ5 N=256 K=512 base split_k=8 diff_bytes={d}\n", .{diff_bytes});
        }
    }
    if (failed == f_fq5) std.debug.print("PASS exact FITQ2 FQ5 N=256 K=512 base split_k=8: diff_bytes=0 vs CPU @mulAdd, M=1,2,4 row0 invariant\n", .{});
    const f_nf = failed;
    const nf1 = try runCase(a, device, lib_g, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 2, .ri = 128, .ro = 128, .non_finite = true }, null, &fp64_max);
    const nf2 = try runCase(a, device, lib_g, &r, .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .out_f32 = false, .non_finite = true }, null, &fp64_max);
    if (nf1 and nf2) passed += 1 else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 non-finite parity\n", .{});
    }
    if (failed == f_nf) std.debug.print("PASS exact FITQ2 non-finite: NaN/sNaN/+Inf/-Inf parity (BF16 bit-exact, FP32 qNaN canonical)\n", .{});
    const f_al = failed;
    if (try checkAliasAndAlignRefusals(device, lib_g, &r)) passed += 1 else {
        failed += 1;
        std.debug.print("FAIL exact FITQ2 alias/align refusals\n", .{});
    }
    if (failed == f_al) std.debug.print("PASS exact FITQ2 alias/align: overlapping/misaligned refused, adjacent sub-buffers bit-exact\n", .{});
    if (!try checkSha(a, &r, p_unp, 10, 0, 0, true)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 unpack_corrupt_word: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_g, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .corrupt_scale = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 gemv_corrupt_scale: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_rep, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .repeats = 5, .zero_output = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 repeat: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_mut, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1 }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 immutable-input: red as planted\n", .{});
    }
    if (try checkRawAliasTrips(a, device, lib_g, &r)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 alias: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_nf, &r, .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 512, .sk = 1, .out_f32 = false, .non_finite = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 non-finite: red as planted\n", .{});
    }
    if (!try runCase(a, device, lib_f16, &r, .{ .code = 10, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .stress_cancel = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 accumulator: red as planted\n", .{});
    }
    std.debug.print("AUDIT FITQ2 FP64 bound (decoupled): max |y_f32_exact - y_f64_ref| = {e}\n", .{fp64_max});
    std.debug.print("SUMMARY FITQ2: {d} passed, {d} failed, {d}/7 controls red as planted\n", .{ passed, failed, caught });
    if (failed != 0 or caught != 7) return error.Fitq2ContractFailed;
}
