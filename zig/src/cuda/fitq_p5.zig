//! Extended FITQ CUDA kernels: pipelined plain8, M=1 fused rot+decode, 4-warp prefill, multi-sign rot.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
pub const rf = @import("fitq_rf.zig");
const Code = host.Code;
const Seg = host.Seg;

const dec_threads: u32 = 128;
const narrow_threads: u32 = 32 * host.narrow_warps;
const rot_narrow_m1_smem: u32 = 20480; // 4096B s_xq + max(16384B WHT tmp, 8*132*4+16 = 4240B red+flag)
const rot_sk_2k_smem: u32 = 10240; // 2048B s_xq + 8192B WHT tmp
const rot_sk_4k_smem: u32 = 12288; // 4096B s_xq + 8192B WHT tmp
const rot_sk_r128_512_smem: u32 = 1024; // 512B s_xq + 512B red
const rot_sk_r128_2k_smem: u32 = 2560; // 2048B s_xq + 512B red
const rot_sk_r128_4k_smem: u32 = 4608; // 4096B s_xq + 512B red
const pre_4w64_smem_t8: u32 = 37392; // 32 KiB sW + 4 KiB sX + 1 KiB sS/flags (TT=64 plain8)
const pre_4w64_smem_pk: u32 = 34304; // 24 KiB sW + 4 KiB sX + 3 KiB sS/flags (TT=64 packed)
const pre_4w32_smem_t8: u32 = 3 * (8192 + 32 * 64); // 30720 B (occ=3 sm_86, 5 sm_80)
const pre_4w32_smem_pk: u32 = 3 * (6144 + 32 * 64); // 24576 B (occ=3 sm_86, 5 sm_80)
const pre_4w16_smem_pk: u32 = 3 * (6144 + 16 * 64); // 21504 B (occ=3-4 sm_86, 5 sm_80)

const codes = std.enums.values(Code);

fn decShared(ntx: u32) u32 {
    return host.decode_warps * 8 * @as(u32, @min(ntx, 4)) * 128 * 4 + 16;
}

fn segBlocks(segs: []const Seg) u32 {
    var nb: u32 = 0;
    for (segs) |sg| nb += @intCast(sg.n128 >> 7);
    return nb;
}

/// Dynamic Split-K factor for 4w64 (128x64) dense verify/prefill (65..128 rows).
pub fn pre4w64Splits(ntiles: u32, kt: u32, sms: u32, max_slices: u32) u32 {
    if (ntiles == 0 or ntiles >= sms or kt < 8 or max_slices == 0) return 1;
    var sp = @min(sms / ntiles, kt / 4);
    if (ntiles * sp > max_slices) sp = max_slices / ntiles;
    return @max(sp, 1);
}

pub const Kernels = struct {
    sms: u32 = 0,
    smem_optin: u32 = 0,
    plain8_hp_fns: [2]Function = undefined,
    plain8_hp_grid: [2]u32 = .{ 0, 0 },
    rot_multi_512_fn: Function = undefined,
    rot_2048_16_4k_fn: Function = undefined,
    rot_narrow_plain8_m1_fn: Function = undefined,
    rot_narrow_plain8_m1_grid: u32 = 0,
    rot_sk_plain8_u1_fn: Function = undefined,
    rot_sk_plain8_u1_grid: u32 = 0,
    rot_sk_t5_m1_2k_fn: Function = undefined,
    rot_sk_t5_m1_2k_grid: u32 = 0,
    rot_sk_t6_m1_2k_fn: Function = undefined,
    rot_sk_t6_m1_2k_grid: u32 = 0,
    rot_sk_t6_m1_4k_fn: Function = undefined,
    rot_sk_t6_m1_4k_grid: u32 = 0,
    rot_sk_fq6_r128_fns: [3]Function = undefined,
    rot_sk_fq6_r128_grids: [3]u32 = .{ 0, 0, 0 },
    pre_4w64_fns: [codes.len]Function = undefined,
    pre_4w32_t5_fn: Function = undefined,
    pre_4w32_t6_fn: Function = undefined,
    pre_4w32_fq6_fn: Function = undefined,
    pre_4w32_plain8_fn: Function = undefined,
    pre_4w16_t5_fn: Function = undefined,
    pre_4w16_t6_fn: Function = undefined,
    pre_4w16_fq6_fn: Function = undefined,
    rfk: rf.Kernels = undefined,

    pub fn load(d: *const Driver, dec_mod: Module, pre_mod: Module, rot_mod: Module, sms: u32, smem_optin: u32) !Kernels {
        var p: Kernels = undefined;
        p.sms = sms;
        p.smem_optin = smem_optin;
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try dec_mod.function("tf_fitq_dec_plain8_hp_1" ++ suffix);
            p.plain8_hp_fns[v] = f;
            p.plain8_hp_grid[v] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        p.rot_multi_512_fn = try rot_mod.function("tf_fitq_rot_multi_512_8");
        p.rot_2048_16_4k_fn = try rot_mod.function("tf_fitq_rot_2048_16_4k");

        p.rot_narrow_plain8_m1_fn = try dec_mod.function("tf_fitq_dec_rot_narrow_plain8_m1");
        p.rot_narrow_plain8_m1_grid = sms * @max(try p.rot_narrow_plain8_m1_fn.occupancy(narrow_threads, rot_narrow_m1_smem), 1);

        p.rot_sk_plain8_u1_fn = try dec_mod.function("tf_fitq_dec_rot_sk_plain8_u1");
        p.rot_sk_plain8_u1_grid = sms * @max(try p.rot_sk_plain8_u1_fn.occupancy(dec_threads, rot_sk_2k_smem), 1);

        p.rot_sk_t5_m1_2k_fn = try dec_mod.function("tf_fitq_dec_rot_sk_t5_m1_2k");
        p.rot_sk_t5_m1_2k_grid = sms * @max(try p.rot_sk_t5_m1_2k_fn.occupancy(dec_threads, rot_sk_2k_smem), 1);

        p.rot_sk_t6_m1_2k_fn = try dec_mod.function("tf_fitq_dec_rot_sk_t6_m1_2k");
        p.rot_sk_t6_m1_2k_grid = sms * @max(try p.rot_sk_t6_m1_2k_fn.occupancy(dec_threads, rot_sk_2k_smem), 1);

        p.rot_sk_t6_m1_4k_fn = try dec_mod.function("tf_fitq_dec_rot_sk_t6_m1_4k");
        p.rot_sk_t6_m1_4k_grid = sms * @max(try p.rot_sk_t6_m1_4k_fn.occupancy(dec_threads, rot_sk_4k_smem), 1);

        const r128_names = [3][:0]const u8{ "tf_fitq_dec_rot_sk_fq6_m1_r128_512", "tf_fitq_dec_rot_sk_fq6_m1_r128_2k", "tf_fitq_dec_rot_sk_fq6_m1_r128_4k" };
        const r128_smems = [3]u32{ rot_sk_r128_512_smem, rot_sk_r128_2k_smem, rot_sk_r128_4k_smem };
        inline for (r128_names, r128_smems, 0..) |nm, sh, idx| {
            p.rot_sk_fq6_r128_fns[idx] = try dec_mod.function(nm);
            p.rot_sk_fq6_r128_grids[idx] = sms * @max(try p.rot_sk_fq6_r128_fns[idx].occupancy(dec_threads, sh), 1);
        }

        inline for (codes) |c| {
            const ci = @backingInt(c);
            const f = try pre_mod.function("tf_fitq_pre_w3_4w64_" ++ @tagName(c));
            const sh = if (c == .plain8) pre_4w64_smem_t8 else pre_4w64_smem_pk;
            if (smem_optin >= sh) try f.allowDynamicShared(sh);
            p.pre_4w64_fns[ci] = f;
        }

        p.pre_4w32_t5_fn = try pre_mod.function("tf_fitq_pre_w3_4w32_t5");
        p.pre_4w32_t6_fn = try pre_mod.function("tf_fitq_pre_w3_4w32_t6");
        p.pre_4w32_fq6_fn = try pre_mod.function("tf_fitq_pre_w3_4w32_fq6");
        p.pre_4w32_plain8_fn = try pre_mod.function("tf_fitq_pre_w3_4w32_plain8");
        p.pre_4w16_t5_fn = try pre_mod.function("tf_fitq_pre_w3_4w16_t5");
        p.pre_4w16_t6_fn = try pre_mod.function("tf_fitq_pre_w3_4w16_t6");
        p.pre_4w16_fq6_fn = try pre_mod.function("tf_fitq_pre_w3_4w16_fq6");
        p.rfk = try rf.Kernels.load(d, dec_mod, pre_mod, sms, smem_optin);
        return p;
    }

    pub fn unload(p: *Kernels) void {
        p.rfk.unload();
    }

    pub fn produceMulti512(p: *const Kernels, s: Stream, m: host.RotMulti256, rows: u32) !void {
        if (rows == 0 or m.n <= 0 or m.n > 4) return;
        const d: u32 = @intCast(m.d);
        const cfg: launch.Config = .{ .grid = .{ .x = rows, .y = @intCast(m.n), .z = 1 }, .block = .{ .x = host.rotThreads(d, 8) }, .shared = host.rotShared(d, 512, 8) };
        var a: launch.Args = .{};
        a.add(m);
        try launch.launch(p.rot_multi_512_fn, cfg, s, &a);
    }

    /// 256-thread (2xQ4X) rot_2048 producer for D=4096.
    pub fn produce2048_4k(p: *const Kernels, s: Stream, in: u64, ldi: u32, signs: u64, x: host.Rows, rows: u32) !void {
        if (rows == 0) return;
        var a: launch.Args = .{};
        inline for (.{ in, @as(i32, @intCast(ldi)), @as(i32, 4096), signs, @as(u64, 0), @as(i32, 0), x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum }) |v| a.add(v);
        try launch.launch(p.rot_2048_16_4k_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 16384 }, s, &a);
    }

    pub fn launchPlain8Hp(p: *const Kernels, s: Stream, v: usize, total_units: u32, a: *launch.Args) !void {
        const grid = @min(p.plain8_hp_grid[v], @max(total_units, 1));
        try launch.launch(p.plain8_hp_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
    }

    /// Local-SMEM M=1 fused rot_4096 and narrow_plain8 decode.
    pub fn tryLaunchRotNarrowPlain8M1(p: *const Kernels, s: Stream, seg: Seg, in: u64, isign: u64) !bool {
        if (seg.kt != 64 or isign == 0 or in % 16 != 0 or seg.tok_in != 0 or seg.kts < host.narrow_cta_kts) return false;
        const units: u32 = @intCast(@max(seg.units, 1));
        const grid = @min(p.rot_narrow_plain8_m1_grid, units);
        var a: launch.Args = .{};
        inline for (.{ seg, in, isign }) |v| a.add(v);
        try launch.launch(p.rot_narrow_plain8_m1_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = narrow_threads }, .shared = rot_narrow_m1_smem }, s, &a);
        return true;
    }

    /// Local-SMEM M=1 fused rot_2048 + Stream-K plain8_u1 (K=2048, nb <= 2*sms; skips huge lm_head).
    pub fn tryLaunchRotSkPlain8M1(p: *const Kernels, s: Stream, segs: []const Seg, in: u64, isign: u64) !bool {
        if (segs.len == 0 or segs[0].kt != 32 or isign == 0 or in % 16 != 0 or segs[0].tok_in != 0) return false;
        const nb = segBlocks(segs);
        if (nb == 0 or nb > 2 * p.sms) return false;
        const grid = @min(p.rot_sk_plain8_u1_grid, @max(nb * 8, 1));
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), in, isign }) |v| a.add(v);
        try launch.launch(p.rot_sk_plain8_u1_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = rot_sk_2k_smem }, s, &a);
        return true;
    }

    /// Local-SMEM M=1 fused rot_2048 + Stream-K t5/t6 (K in {2048, 4096}, nb <= 2*sms).
    pub fn tryLaunchRotSkT56M1(p: *const Kernels, s: Stream, code: Code, segs: []const Seg, in: u64, isign: u64) !bool {
        if (segs.len == 0 or isign == 0 or in % 16 != 0 or segs[0].tok_in != 0) return false;
        const kt = segs[0].kt;
        const nb = segBlocks(segs);
        if (nb == 0 or nb > 2 * p.sms) return false;
        const fn_, const max_grid, const sh = if (code == .t5 and kt == 32)
            .{ p.rot_sk_t5_m1_2k_fn, p.rot_sk_t5_m1_2k_grid, rot_sk_2k_smem }
        else if (code == .t6 and kt == 32)
            .{ p.rot_sk_t6_m1_2k_fn, p.rot_sk_t6_m1_2k_grid, rot_sk_2k_smem }
        else if (code == .t6 and kt == 64)
            .{ p.rot_sk_t6_m1_4k_fn, p.rot_sk_t6_m1_4k_grid, rot_sk_4k_smem }
        else
            return false;
        const grid = @min(max_grid, @max(nb * (@as(u32, @intCast(kt)) / 4), 1));
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), in, isign }) |v| a.add(v);
        try launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = sh }, s, &a);
        return true;
    }

    /// Local-SMEM M=1 fused rot_128 + Stream-K fq6 (K in {512, 2048, 4096}, nb <= 2*sms).
    pub fn tryLaunchRotSkFq6M1R128(p: *const Kernels, s: Stream, segs: []const Seg, in: u64, isign: u64) !bool {
        if (segs.len == 0 or in % 16 != 0 or segs[0].tok_in != 0) return false;
        const kt = segs[0].kt;
        for (segs[1..]) |sg| if (sg.kt != kt or sg.tok_in != 0) return false;
        const nb = segBlocks(segs);
        if (nb == 0 or nb > 2 * p.sms) return false;
        const idx: usize, const sh: u32 = switch (kt) {
            8 => .{ 0, rot_sk_r128_512_smem },
            32 => .{ 1, rot_sk_r128_2k_smem },
            64 => .{ 2, rot_sk_r128_4k_smem },
            else => return false,
        };
        const div: u32 = if (kt <= 8) 2 else 4;
        const grid = @min(p.rot_sk_fq6_r128_grids[idx], @max(nb * (@as(u32, @intCast(kt)) / div), 1));
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), in, isign }) |v| a.add(v);
        try launch.launch(p.rot_sk_fq6_r128_fns[idx], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = sh }, s, &a);
        return true;
    }

    /// 4-warp 128x16 Direct/Split-K W3Slice for small/medium-N t5/t6 at M=2..16.
    pub fn tryLaunchPre4w16(p: *const Kernels, s: Stream, code: Code, segs: []const Seg, blocks: u32, k_most: u32, rows: u32) !bool {
        if (segs.len == 0 or blocks == 0 or rows < 2 or rows > 16 or blocks > 2 * p.sms) return false;
        const max_blk: u32 = if (rows <= 8) 32 else 64;
        if (blocks > max_blk) return false;
        const fn_ = switch (code) {
            .t5 => p.pre_4w16_t5_fn,
            .t6 => p.pre_4w16_t6_fn,
            .fq6 => p.pre_4w16_fq6_fn,
            else => return false,
        };
        if (pre_4w16_smem_pk > p.smem_optin) return false;
        const ntiles = blocks;
        const kt: u32 = (k_most + 63) / 64;
        var nsplits: u32 = 1;
        var sk_ptr: u64 = 0;
        var sk_cnt: u64 = 0;
        if (p.rfk.sk) |buf| {
            const sp = pre4w64Splits(ntiles, kt, p.sms, 8 * p.rfk.sk_max_slices);
            if (sp > 1 and ntiles <= rf.pre_sk_max_tiles) {
                nsplits = sp;
                sk_ptr = buf.ptr;
                sk_cnt = buf.ptr + p.rfk.sk_cnt_off;
            }
        }
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |v| a.add(v);
        try launch.launch(fn_, .{ .grid = .{ .x = ntiles * nsplits, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = pre_4w16_smem_pk }, s, &a);
        return true;
    }

    /// 4-warp 128x32 Direct/Split-K W3Slice for plain8/t5/t6 at M=17..32 (replaces dec_*_4c / dec_t6_4).
    pub fn tryLaunchPre4w32(p: *const Kernels, s: Stream, code: Code, segs: []const Seg, blocks: u32, k_most: u32, rows: u32) !bool {
        if (segs.len == 0 or blocks == 0 or rows < 17 or rows > 32 or blocks > 2 * p.sms) return false;
        const fn_, const sh: u32 = switch (code) {
            .t5 => .{ p.pre_4w32_t5_fn, pre_4w32_smem_pk },
            .t6 => .{ p.pre_4w32_t6_fn, pre_4w32_smem_pk },
            .fq6 => .{ p.pre_4w32_fq6_fn, pre_4w32_smem_pk },
            .plain8 => .{ p.pre_4w32_plain8_fn, pre_4w32_smem_t8 },
            else => return false,
        };
        if (sh > p.smem_optin) return false;
        const ntiles = blocks;
        const kt: u32 = (k_most + 63) / 64;
        var nsplits: u32 = 1;
        var sk_ptr: u64 = 0;
        var sk_cnt: u64 = 0;
        if (p.rfk.sk) |buf| {
            const sp = pre4w64Splits(ntiles, kt, p.sms, 4 * p.rfk.sk_max_slices);
            if (sp > 1 and ntiles <= rf.pre_sk_max_tiles) {
                nsplits = sp;
                sk_ptr = buf.ptr;
                sk_cnt = buf.ptr + p.rfk.sk_cnt_off;
            }
        }
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |v| a.add(v);
        try launch.launch(fn_, .{ .grid = .{ .x = ntiles * nsplits, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = sh }, s, &a);
        return true;
    }

    /// 4-warp 128x64 direct and Split-K dense prefill/verify for 65..128 rows and blocks <= 2*sms.
    pub fn tryLaunchPre4w64(
        p: *const Kernels,
        s: Stream,
        code: Code,
        segs: []const Seg,
        blocks: u32,
        k_most: u32,
        rows: u32,
    ) !bool {
        if (segs.len == 0 or blocks == 0 or rows <= 32 or rows > 128 or blocks > 2 * p.sms) return false;
        const sh: u32 = if (code == .plain8) pre_4w64_smem_t8 else pre_4w64_smem_pk;
        if (sh > p.smem_optin) return false;
        const ntb: u32 = (rows + 63) / 64;
        const ntiles: u32 = blocks * ntb;
        const kt: u32 = (k_most + 63) / 64;
        var nsplits: u32 = 1;
        var sk_ptr: u64 = 0;
        var sk_cnt: u64 = 0;
        if (p.rfk.sk) |buf| {
            const sp = pre4w64Splits(ntiles, kt, p.sms, 2 * p.rfk.sk_max_slices);
            if (sp > 1 and ntiles <= rf.pre_sk_max_tiles) {
                nsplits = sp;
                sk_ptr = buf.ptr;
                sk_cnt = buf.ptr + p.rfk.sk_cnt_off;
            }
        }
        const grid = ntiles * nsplits;
        var a: launch.Args = .{};
        inline for (.{ try host.SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |v| a.add(v);
        try launch.launch(p.pre_4w64_fns[@backingInt(code)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = sh }, s, &a);
        return true;
    }
};

pub fn on() bool {
    return rules.p5On();
}

test "fitq_p5: pre4w64Splits scales dynamically across 74 / 82 / 108 SMs" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 2), pre4w64Splits(32, 64, 74, 384));
    try t.expectEqual(@as(u32, 2), pre4w64Splits(32, 32, 82, 492));
    try t.expectEqual(@as(u32, 3), pre4w64Splits(32, 64, 108, 648));
    try t.expectEqual(@as(u32, 8), pre4w64Splits(8, 32, 74, 384));
    try t.expectEqual(@as(u32, 16), pre4w64Splits(4, 32, 74, 384));
    try t.expectEqual(@as(u32, 1), pre4w64Splits(96, 32, 74, 384));
    try t.expectEqual(@as(u32, 1), pre4w64Splits(128, 32, 82, 492));
    try t.expectEqual(@as(u32, 1), pre4w64Splits(192, 32, 108, 648));
}
