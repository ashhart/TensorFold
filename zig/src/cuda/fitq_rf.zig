//! Shared FITQ optimized kernels: 1-warp predec, direct-sW dense/MoE prefill, Split-K, small-row Stream-K.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");

const Code = host.Code;
const Seg = host.Seg;
const codes = std.enums.values(Code);
const dec_threads = 32 * host.decode_warps;
pub const pre_sk_max_tiles: u32 = 64;
const pre_sk_max_slices: u32 = 192;

/// Dynamic Split-K slice capacity scaling cleanly across 74 / 82 / 100-108 SM GPUs.
pub fn skMaxSlices(sms: u32) u32 {
    return @max(pre_sk_max_slices, 3 * sms);
}

fn decShared(ntx: u32) u32 {
    return host.decode_warps * 8 * @as(u32, @min(ntx, 4)) * 128 * 4 + 16;
}

/// Dynamic Split-K split count for `ntiles` <= 64 targeting ~2 waves on `sms` SMs (capped at 8 and sk_buf slices).
pub fn preSkSplits(ntiles: u32, sms: u32) u32 {
    if (ntiles == 0 or ntiles > pre_sk_max_tiles or sms == 0) return 1;
    const want = @max(@as(u32, 1), (2 * sms) / ntiles);
    return @min(@as(u32, 8), @min(want, pre_sk_max_slices / ntiles));
}

/// Dense prefill Split-K eligibility: narrow-N / large-K shapes with <= 64 output tiles and kt >= 64 (K >= 4096).
pub fn preSkOk(blocks: u32, k_most: u32, rows: u32) bool {
    if (blocks == 0 or rows == 0 or ((k_most + 63) / 64) < 64) return false;
    return @as(u64, blocks) * ((@as(u64, rows) + 127) / 128) <= pre_sk_max_tiles;
}

/// Dynamic Split-K split count for direct-from-sW dense prefill (K >= 1024, scales across 74 / 82 / 108 SMs).
pub fn preDirectSkSplits(ntiles: u32, kt: u32, sms: u32, max_slices: u32) u32 {
    if (ntiles == 0 or ntiles > pre_sk_max_tiles or sms == 0 or kt < 16) return 1;
    const cap_slices = max_slices / ntiles;
    if (cap_slices <= 1) return 1;
    if (kt >= 64) {
        const want = @max(@as(u32, 1), (2 * sms) / ntiles);
        return @min(@as(u32, 8), @min(want, cap_slices));
    }
    if (ntiles * 3 > sms * 2) return 1;
    const max_sp: u32 = if (ntiles <= 8) 16 else 8;
    const target_ctas: u32 = if (ntiles >= 32) sms else (sms * 3 + 1) / 2;
    const want = @max(@as(u32, 1), (target_ctas + ntiles - 1) / ntiles);
    return @min(max_sp, @min(kt / 2, @min(want, cap_slices)));
}

/// Direct-from-sW Split-K eligibility for narrow-N / medium-or-large-K shapes (K >= 1024).
pub fn preDirectSkOk(blocks: u32, k_most: u32, rows: u32, sms: u32) bool {
    const kt = (k_most + 63) / 64;
    if (blocks == 0 or rows == 0 or kt < 16) return false;
    const ntiles = @as(u64, blocks) * ((@as(u64, rows) + 127) / 128);
    if (ntiles == 0 or ntiles > pre_sk_max_tiles) return false;
    return preDirectSkSplits(@intCast(ntiles), kt, sms, skMaxSlices(sms)) > 1;
}

/// Allocate dense Split-K scratch (`sk_buf` + once-zeroed `sk_cnt` counters, self-zeroed by last arriver).
pub fn initPreSkFor(d: *const Driver, max_slices: u32) !DeviceBuffer {
    const buf_bytes: usize = @as(usize, max_slices) * 16384 * 4;
    var buf = try DeviceBuffer.alloc(d, buf_bytes + pre_sk_max_tiles * 4);
    errdefer buf.free();
    try buf.upload(buf_bytes, std.mem.asBytes(&@as([pre_sk_max_tiles]u32, @splat(0))));
    return buf;
}

pub fn initPreSk(d: *const Driver) !DeviceBuffer {
    return initPreSkFor(d, pre_sk_max_slices);
}

/// Stream-K 1..16-row eligibility: all segments have acc/cnt, min_kt >= min_k_tiles, and wave efficiency < 90%.
pub fn skSmallOk(segs: []const Seg, slots: u32, min_k_tiles: i32) bool {
    if (segs.len == 0 or slots == 0) return false;
    for (segs) |sg| {
        if (sg.acc == 0 or sg.cnt == 0 or sg.kt < min_k_tiles) return false;
    }
    const last = segs[segs.len - 1];
    const units: u64 = @intCast(@max(last.unit0 + last.units, 0));
    if (units == 0) return false;
    const sl: u64 = slots;
    const waves = (units + sl - 1) / sl;
    return units * 10 < waves * sl * 9;
}

fn segBlocks(segs: []const Seg) u32 {
    var b: u32 = 0;
    for (segs) |sg| b += @intCast(sg.n128 >> 7);
    return b;
}

fn skGrid(segs: []const Seg, slots: u32) u32 {
    var tiles: u64 = 0;
    for (segs) |sg| tiles += @as(u64, @intCast(sg.n128 >> 7)) * @as(u64, @intCast(sg.kt));
    const max_ctas: u64 = @max(tiles / 4, 1);
    return @intCast(@min(@as(u64, slots), max_ctas));
}

fn sk16Index(c: Code) ?usize {
    return switch (c) {
        .t3p5 => 0,
        .t4 => 1,
        .t5 => 2,
        .t6 => 3,
        .plain8 => 4,
        .fq2 => 5,
        .fq2p5 => 6,
        .fq3 => 7,
        .fq6 => 8,
        .fq5p5 => 9,
        else => null,
    };
}

fn fq10Index(c: Code) ?usize {
    return switch (c) {
        .t3p5 => 0,
        .t4 => 1,
        .t5 => 2,
        .t6 => 3,
        .fq2 => 4,
        .fq2p5 => 5,
        .fq3 => 6,
        .fq6 => 7,
        .fq5p5 => 8,
        else => null,
    };
}

pub const Kernels = struct {
    predec1w_fns: [codes.len]Function,
    t3p5_4v_mb3_fns: [2]Function,
    t3p5_4v_mb3_grid: [2]u32,
    plain8_hp2_fns: [2]Function,
    plain8_hp2_grid: [2]u32,
    sk4v_fns: [9]Function,
    sk4v_grid: [9]u32,
    sk8_fns: [9]Function,
    sk8_grid: [9]u32,
    sk16_fns: [10]Function,
    sk16_grid: [10]u32,
    plain8_4c_fns: [2]Function,
    plain8_4c_grid: [2]u32,
    plain8_u1_fns: [2]Function,
    plain8_u1_grid: [2]u32,
    plain8_u1_qtr_fn: Function,
    plain8_u1_qtr_grid: u32,
    pdl: bool,
    pre1c_w3_fns: [2]Function,
    pre_plain8_w3_fns: [2]Function,
    pre1c_sk_w3_fn: Function,
    pre_plain8_sk_w3_fn: Function,
    pre_direct_w3_fns: [codes.len][2]Function,
    pre_sk_w3_fns: [codes.len]Function,
    pre4_w3_fns: [3][2]Function,
    pre4_uni_w3_fns: [2][2]Function,
    pre8_w3_fns: [2][2]Function,
    sk: ?DeviceBuffer,
    sk_max_slices: u32,
    sk_cnt_off: usize,
    sms: u32,
    smem_optin: u32,

    fn dependentLaunches(d: *const Driver) bool {
        var dev: abi.Device = 0;
        var major: c_int = 0;
        if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
        return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
    }

    pub fn load(d: *const Driver, dec_mod: Module, pre_mod: Module, sms: u32, smem_optin: u32) !Kernels {
        var r: Kernels = undefined;
        r.sk = null;
        r.sms = sms;
        r.smem_optin = smem_optin;
        r.pdl = dependentLaunches(d);
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const p1w3 = try pre_mod.function("tf_fitq_pre1c_w3" ++ suffix);
            if (host.promptCompactFits(smem_optin)) try p1w3.allowDynamicShared(49152);
            r.pre1c_w3_fns[v] = p1w3;
            const p8w3 = try pre_mod.function("tf_fitq_pre_plain8_direct_w3" ++ suffix);
            if (host.promptCompactFits(smem_optin)) try p8w3.allowDynamicShared(49152);
            r.pre_plain8_w3_fns[v] = p8w3;
            const p84 = try dec_mod.function("tf_fitq_dec_plain8_4c" ++ suffix);
            r.plain8_4c_fns[v] = p84;
            r.plain8_4c_grid[v] = sms * @max(try p84.occupancy(dec_threads, decShared(2)), 1);
            const p8u1 = try dec_mod.function("tf_fitq_dec_plain8_u1" ++ suffix);
            r.plain8_u1_fns[v] = p8u1;
            r.plain8_u1_grid[v] = sms * @max(try p8u1.occupancy(256, 0), 1);
        }
        r.plain8_u1_qtr_fn = try dec_mod.function("tf_fitq_dec_plain8_u1_qtr");
        r.plain8_u1_qtr_grid = sms * @max(try r.plain8_u1_qtr_fn.occupancy(128, 0), 1);
        r.pre1c_sk_w3_fn = try pre_mod.function("tf_fitq_pre1c_sk_w3");
        r.pre_plain8_sk_w3_fn = try pre_mod.function("tf_fitq_pre_plain8_sk_w3");
        if (host.promptCompactFits(smem_optin)) {
            try r.pre1c_sk_w3_fn.allowDynamicShared(49152);
            try r.pre_plain8_sk_w3_fn.allowDynamicShared(49152);
        }
        inline for (codes, 0..) |c, ci| {
            r.predec1w_fns[ci] = try pre_mod.function("tf_fitq_predec1w_" ++ @tagName(c));
            inline for (.{ "", "_sums" }, 0..) |suffix, v| {
                const fd = try pre_mod.function("tf_fitq_pre_w3_direct_" ++ @tagName(c) ++ suffix);
                if (host.promptCompactFits(smem_optin)) try fd.allowDynamicShared(49152);
                r.pre_direct_w3_fns[ci][v] = fd;
            }
            const fsk = try pre_mod.function("tf_fitq_pre_w3_sk_" ++ @tagName(c));
            if (host.promptCompactFits(smem_optin)) try fsk.allowDynamicShared(49152);
            r.pre_sk_w3_fns[ci] = fsk;
        }
        const p4_uni_names = [2][2][:0]const u8{
            .{ "tf_fitq_pre4_uni_t6_w3_rf", "tf_fitq_pre4_uni_t6_w3_out" },
            .{ "tf_fitq_pre4_uni_w3_rf", "tf_fitq_pre4_uni_w3_out" },
        };
        for (0..2) |ui| for (0..2) |sc| {
            r.pre4_uni_w3_fns[ui][sc] = try pre_mod.function(p4_uni_names[ui][sc]);
        };
        const p4_w3_names = [3][2][:0]const u8{
            .{ "tf_fitq_pre4_mix_l3_w3_rf", "tf_fitq_pre4_mix_l3_w3_out" },
            .{ "tf_fitq_pre4_mix_t6_w3_rf", "tf_fitq_pre4_mix_t6_w3_out" },
            .{ "tf_fitq_pre4_mix_w3_rf", "tf_fitq_pre4_mix_w3_out" },
        };
        for (0..3) |t4| for (0..2) |sc| {
            r.pre4_w3_fns[t4][sc] = try pre_mod.function(p4_w3_names[t4][sc]);
        };
        const p8_w3_names = [2][2][:0]const u8{
            .{ "tf_fitq_pre8_mix_t6_w3_rf", "tf_fitq_pre8_mix_t6_w3_out" },
            .{ "tf_fitq_pre8_mix_w3_rf", "tf_fitq_pre8_mix_w3_out" },
        };
        for (0..2) |p8| for (0..2) |sc| {
            const fw = try pre_mod.function(p8_w3_names[p8][sc]);
            if (p8 == 1 and smem_optin >= 50688) try fw.allowDynamicShared(50688);
            r.pre8_w3_fns[p8][sc] = fw;
        };
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try dec_mod.function("tf_fitq_dec_t3p5_4v_mb3" ++ suffix);
            r.t3p5_4v_mb3_fns[v] = f;
            r.t3p5_4v_mb3_grid[v] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
            const hp2 = try dec_mod.function("tf_fitq_dec_plain8_hp_2" ++ suffix);
            r.plain8_hp2_fns[v] = hp2;
            r.plain8_hp2_grid[v] = sms * @max(try hp2.occupancy(dec_threads, decShared(2)), 1);
        }
        inline for (.{ "t3p5", "t4", "t5", "t6", "fq2", "fq2p5", "fq3", "fq6", "fq5p5" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm ++ "_4v");
            r.sk4v_fns[i] = f;
            r.sk4v_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        inline for (.{ "t3p5_p3_1", "t4_p3_1", "t5_p3_1", "t6_p_1", "fq2_p_1", "fq2p5_p_1", "fq3_p_1", "fq6_p_1", "fq5p5_p_1" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm);
            r.sk8_fns[i] = f;
            r.sk8_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        inline for (.{ "t3p5_p_2", "t4_p_2", "t5_p_2", "t6_p_2", "plain8_p3_2", "fq2_p_2", "fq2p5_p_2", "fq3_p_2", "fq6_p_2", "fq5p5_p_2" }, 0..) |nm, i| {
            const f = try dec_mod.function("tf_fitq_dec_sk_" ++ nm);
            r.sk16_fns[i] = f;
            r.sk16_grid[i] = sms * @max(try f.occupancy(dec_threads, decShared(2)), 1);
        }
        r.sk_max_slices = skMaxSlices(sms);
        r.sk_cnt_off = @as(usize, r.sk_max_slices) * 16384 * 4;
        if (host.promptCompactFits(smem_optin)) r.sk = try initPreSkFor(d, r.sk_max_slices);
        return r;
    }

    pub fn unload(r: *Kernels) void {
        if (r.sk) |*b| {
            b.free();
            r.sk = null;
        }
    }

    pub fn skPtr(r: *const Kernels) u64 {
        return if (r.sk) |b| b.ptr else 0;
    }

    pub fn launchPredec1w(r: *const Kernels, s: Stream, code: Code, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.predec1w_fns[@backingInt(code)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, a);
    }

    pub fn tryLaunchU4v(r: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, v: usize, a: *launch.Args) !bool {
        if (rows > 4) return false;
        const fi = fq10Index(code) orelse return false;
        if (v == 0 and skSmallOk(segs, r.sk4v_grid[fi], 64)) {
            const grid = skGrid(segs, r.sk4v_grid[fi]);
            try launch.launch(r.sk4v_fns[fi], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
            return true;
        }
        if (code == .t3p5) {
            try launch.launch(r.t3p5_4v_mb3_fns[v], .{ .grid = .{ .x = r.t3p5_4v_mb3_grid[v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
            return true;
        }
        return false;
    }

    pub fn tryLaunchSkSmall(r: *const Kernels, s: Stream, code: Code, segs: []const Seg, t: usize, v: usize, a: *launch.Args) !bool {
        if (v != 0 or t >= 2) return false;
        const nb = segBlocks(segs);
        if (nb >= r.sms) return false;
        if (t == 0) {
            const fi = fq10Index(code) orelse return false;
            if (!skSmallOk(segs, r.sk8_grid[fi], 128)) return false;
            const grid = skGrid(segs, r.sk8_grid[fi]);
            try launch.launch(r.sk8_fns[fi], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, a);
            return true;
        }
        const idx = sk16Index(code) orelse return false;
        if (!skSmallOk(segs, r.sk16_grid[idx], 128)) return false;
        const grid = skGrid(segs, r.sk16_grid[idx]);
        try launch.launch(r.sk16_fns[idx], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, a);
        return true;
    }

    pub fn launchPlain8Hp2(r: *const Kernels, s: Stream, v: usize, total_units: u32, a: *launch.Args) !void {
        const grid = @min(r.plain8_hp2_grid[v], @max(total_units, 1));
        try launch.launch(r.plain8_hp2_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, a);
    }

    pub fn launchPre4Rf(r: *const Kernels, s: Stream, tier: usize, scatter: bool, grid: u32, a: *launch.Args) !void {
        const f = r.pre4_w3_fns[tier][@intFromBool(scatter)];
        const sh: u32 = if (tier == 2) 37392 else 31248;
        try launch.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = sh }, s, a);
    }

    pub fn launchPre4UniRf(r: *const Kernels, s: Stream, code: Code, scatter: bool, grid: u32, a: *launch.Args) !void {
        const is_p8 = code == .plain8;
        const f = r.pre4_uni_w3_fns[@intFromBool(is_p8)][@intFromBool(scatter)];
        const sh: u32 = if (is_p8) 37392 else 31248;
        try launch.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = sh }, s, a);
    }

    /// Direct-from-sW 8w 2x4 dense prefill taking SegTab by value (100% CUDA-graph capturable, 0 HtoD, 0 predec1w).
    pub fn launchPreDirectW3(r: *const Kernels, s: Stream, code: Code, v: usize, segs: []const Seg, blocks: u32, rows: u32) !void {
        const tab = try host.SegTab.of(segs);
        const grid: u32 = @intCast(@as(u64, blocks) * ((@as(u64, rows) + 127) / 128));
        const sh: u32 = if (code == .plain8) 49152 else 43008;
        var a: launch.Args = .{};
        a.add(tab);
        a.add(@as(i32, @intCast(segs.len)));
        a.add(@as(i32, @intCast(rows)));
        try launch.launch(r.pre_direct_w3_fns[@backingInt(code)][v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = sh }, s, &a);
    }

    /// Direct-from-sW Split-K dense prefill taking SegTab by value (graph-safe, K >= 1024).
    pub fn tryLaunchPreDirectSkW3(r: *const Kernels, s: Stream, code: Code, segs: []const Seg, blocks: u32, k_most: u32, rows: u32) !bool {
        const sk_ptr = r.skPtr();
        const ntb = (rows + 127) / 128;
        const ntiles = @as(u64, blocks) * ntb;
        const kt = (k_most + 63) / 64;
        if (ntiles == 0 or ntiles > pre_sk_max_tiles or sk_ptr == 0 or kt < 16) return false;
        const nsplits = preDirectSkSplits(@intCast(ntiles), kt, r.sms, r.sk_max_slices);
        if (nsplits <= 1) return false;
        const tab = try host.SegTab.of(segs);
        const grid: u32 = @intCast(ntiles * nsplits);
        const sk_cnt = sk_ptr + r.sk_cnt_off;
        const sh: u32 = if (code == .plain8) 49152 else 43008;
        var a: launch.Args = .{};
        a.add(tab);
        a.add(@as(i32, @intCast(segs.len)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(nsplits)));
        a.add(sk_ptr);
        a.add(sk_cnt);
        try launch.launch(r.pre_sk_w3_fns[@backingInt(code)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = sh }, s, &a);
        return true;
    }

    pub fn launchPre8Rf(r: *const Kernels, s: Stream, has_p8: bool, scatter: bool, grid: u32, a: *launch.Args) !void {
        const f = r.pre8_w3_fns[@intFromBool(has_p8)][@intFromBool(scatter)];
        const sh: u32 = if (has_p8) 50688 else 44544;
        try launch.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = sh }, s, a);
    }

    pub fn launchPlain8Direct(r: *const Kernels, s: Stream, v: usize, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.pre_plain8_w3_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, a);
    }

    pub fn launchPre1cW3(r: *const Kernels, s: Stream, v: usize, grid: u32, a: *launch.Args) !void {
        try launch.launch(r.pre1c_w3_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, a);
    }

    pub fn tryLaunchPlain8SkW3(r: *const Kernels, s: Stream, segs: u64, nseg: u32, blocks: u32, rows: u32) !bool {
        const sk_ptr = r.skPtr();
        const ntb = (rows + 127) / 128;
        const ntiles = @as(u64, blocks) * ntb;
        if (ntiles == 0 or ntiles > pre_sk_max_tiles or sk_ptr == 0) return false;
        const nsplits = preSkSplits(@intCast(ntiles), r.sms);
        if (nsplits <= 1) return false;
        const grid: u32 = @intCast(ntiles * nsplits);
        const sk_cnt = sk_ptr + r.sk_cnt_off;
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
        try launch.launch(r.pre_plain8_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
        return true;
    }

    pub fn launchPreSkW3(r: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, tab_len: usize, k_most: u32, sk_in: u64) !bool {
        const sk_ptr = if (sk_in != 0) sk_in else r.skPtr();
        const ntb = (rows + 127) / 128;
        const ntiles = @as(u64, blocks) * ntb;
        if (ntiles == 0 or ntiles > pre_sk_max_tiles or sk_ptr == 0) return false;
        const nsplits = preSkSplits(@intCast(ntiles), r.sms);
        if (nsplits <= 1) return false;
        const grid: u32 = @intCast(ntiles * nsplits);
        const sk_cnt = sk_ptr + r.sk_cnt_off;
        if (code == .plain8) {
            var a: launch.Args = .{};
            inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
            try launch.launch(r.pre_plain8_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
            return true;
        }
        if (tab == 0 or host.onceBytes(blocks, k_most) > tab_len) return false;
        const nch2: u32 = (k_most + 127) / 128;
        var p: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), tab, @as(i32, @intCast(nch2)) }) |x| p.add(x);
        try r.launchPredec1w(s, code, blocks * nch2, &p);
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), tab, @as(i32, @intCast(nch2)), @as(i32, @intCast(nsplits)), sk_ptr, sk_cnt }) |x| a.add(x);
        try launch.launch(r.pre1c_sk_w3_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = 49152 }, s, &a);
        return true;
    }

    pub fn launchPlain8_4c(r: *const Kernels, s: Stream, v: usize, a: *launch.Args) !void {
        try launch.launch(r.plain8_4c_fns[v], .{ .grid = .{ .x = r.plain8_4c_grid[v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, a);
    }

    pub fn launchPlain8U1(r: *const Kernels, s: Stream, v: usize, segs: []const Seg) !void {
        var tab = try host.SegTab.of(segs);
        const total_nb = segBlocks(segs);
        var unit0: i32 = 0;
        var all_bo1: bool = true;
        var all_nks1: bool = true;
        for (0..segs.len) |i| {
            var sg = &tab.s[i];
            const nb: i32 = @intCast(sg.n128 >> 7);
            var nks: i32 = 1;
            if (sg.nks > 1 and total_nb > 0 and total_nb * 3 <= r.sms) {
                const want: i32 = @intCast(@min(@as(u32, @intCast(@divTrunc(sg.kt, 8))), r.sms / total_nb));
                nks = @max(1, @min(sg.nks, want));
            }
            if (sg.bo != 1) all_bo1 = false;
            if (nks != 1) all_nks1 = false;
            sg.nks = nks;
            sg.kts = @divTrunc(sg.kt + nks - 1, nks);
            sg.unit0 = unit0;
            sg.units = nb * nks;
            unit0 += sg.units;
        }
        const total_units: u32 = @intCast(@max(unit0, 1));
        var a: launch.Args = .{};
        a.add(tab);
        a.add(@as(i32, @intCast(segs.len)));
        if (v == 0 and all_bo1 and all_nks1 and total_nb > 0 and total_nb < r.sms) {
            const qtr_grid = @min(r.plain8_u1_qtr_grid, total_units * 4);
            try launch.launch(r.plain8_u1_qtr_fn, .{ .grid = .{ .x = qtr_grid, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .pdl = r.pdl }, s, &a);
            return;
        }
        const grid = @min(r.plain8_u1_grid[v], total_units);
        try launch.launch(r.plain8_u1_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .pdl = r.pdl }, s, &a);
    }
};

test "fitq_rf: skSmallOk matches 74-SM wave efficiency (< 90%) and large-K guard" {
    const t = std.testing;
    var dn = [_]Seg{std.mem.zeroes(Seg)};
    dn[0].n128 = 7168;
    dn[0].kt = 344;
    dn[0].acc = 0x1000;
    dn[0].cnt = 0x2000;
    dn[0].units = 112;
    try t.expect(skSmallOk(&dn, 148, 128));
    try t.expect(skSmallOk(&dn, 222, 128));

    var small_k = dn;
    small_k[0].kt = 36;
    try t.expect(!skSmallOk(&small_k, 148, 64));
    try t.expect(!skSmallOk(&small_k, 148, 128));

    var qkv = dn;
    qkv[0].n128 = 9216;
    qkv[0].kt = 112;
    qkv[0].units = 144;
    try t.expect(!skSmallOk(&qkv, 148, 64));
}

test "fitq_rf: preSkOk and preSkSplits select narrow-N large-K shapes and bounded waves" {
    const t = std.testing;
    try t.expect(preSkOk(3, 10240, 2048));
    try t.expect(preSkOk(3, 10240, 512));
    try t.expect(!preSkOk(3, 10240, 4096));
    try t.expect(!preSkOk(10, 2560, 2048));
    try t.expect(!preSkOk(3, 3072, 2048));
    try t.expectEqual(@as(u32, 3), preSkSplits(48, 74));
    try t.expectEqual(@as(u32, 6), preSkSplits(24, 74));
    try t.expectEqual(@as(u32, 8), preSkSplits(6, 74));
    try t.expectEqual(@as(u32, 2), preSkSplits(64, 74));
    try t.expectEqual(@as(u32, 1), preSkSplits(65, 74));
}

test "fitq_rf: preDirectSkSplits scales dynamically across 74 / 82 / 108 SMs for K=2048 and K=4096" {
    const t = std.testing;
    // Narrow K=2048 (kt=32) projections (e.g. DFlash2 blocks=2,4,16,48): fills idle SMs without hardcoding 74
    try t.expectEqual(@as(u32, 16), preDirectSkSplits(2, 32, 74, skMaxSlices(74)));
    try t.expectEqual(@as(u32, 16), preDirectSkSplits(4, 32, 82, skMaxSlices(82)));
    try t.expectEqual(@as(u32, 7), preDirectSkSplits(16, 32, 74, skMaxSlices(74)));
    try t.expectEqual(@as(u32, 8), preDirectSkSplits(16, 32, 108, skMaxSlices(108)));
    try t.expectEqual(@as(u32, 2), preDirectSkSplits(48, 32, 74, skMaxSlices(74)));
    try t.expectEqual(@as(u32, 3), preDirectSkSplits(48, 32, 108, skMaxSlices(108)));
    // blocks=64 K=2048: direct on 74/82 SMs, Split-K x2 on 108-SM GPUs
    try t.expectEqual(@as(u32, 1), preDirectSkSplits(64, 32, 74, skMaxSlices(74)));
    try t.expectEqual(@as(u32, 1), preDirectSkSplits(64, 32, 82, skMaxSlices(82)));
    try t.expectEqual(@as(u32, 2), preDirectSkSplits(64, 32, 108, skMaxSlices(108)));
    // K=4096 (kt=64): scales with sms across 74, 82, 108 SMs
    try t.expectEqual(@as(u32, 2), preDirectSkSplits(64, 64, 74, skMaxSlices(74)));
    try t.expectEqual(@as(u32, 3), preDirectSkSplits(64, 64, 108, skMaxSlices(108)));
    try t.expect(preDirectSkOk(2, 2048, 128, 74));
    try t.expect(!preDirectSkOk(2, 512, 128, 74));
}
