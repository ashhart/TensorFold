//! FITQ A8 CUDA kernels (fitq_*.cu): repack, produce, decode (1..128 rows), prompt, expandRows, fuse.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
pub const host = @import("fitq_plan.zig");
pub const fuse = @import("fitq_fuse.zig");
pub const moe = @import("fitq_moe.zig");
pub const dense = @import("fitq_dense.zig");
pub const multi = @import("fitq_multi.zig");
pub const p5 = @import("fitq_p5.zig");

pub const Code = host.Code;
pub const Seg = host.Seg;
pub const SegTab = host.SegTab;
pub const Matrix = host.Matrix;
pub const Rows = host.Rows;
pub const Out = host.Out;
pub const Plan = host.Plan;
pub const Error = host.Error;
pub const layout = host.layout;
pub const fileBytes = host.fileBytes;
pub const rowPitch = host.rowPitch;
pub const accBytes = host.accBytes;
pub const countBytes = host.countBytes;
pub const narrowAccBytes = host.narrowAccBytes;
pub const narrowFrom = host.narrowFrom;
pub const segment = host.segment;
pub const plan = host.plan;
pub const scale = host.scale;
pub const decode_rows = host.decode_rows;
/// Maximum rows handled by one decode launch (1..16 standard, 17..32 4-tile, 33..64 _8p/_8, 65..128 _16).
pub const verify_rows = 8 * host.decode_rows;

/// Forced verify route: `rule` uses decodesOnceRead, `halves` forces `_8`, `once` forces `_8p` (<= 64 rows).
pub const Route = enum { rule, halves, once };

const codes = std.enums.values(Code);
pub const rot_blocks = 14; // rot_in 1 .. 8192
pub const dec_threads = 32 * host.decode_warps;
const pre_threads = 256;
pub const prompt_shared = host.prompt_shared;

/// Split-trellis V=4 codes with zero-sum u4v (_4v) and 2-stage PIPE1 (_p_1, _p_2) instances.
const fq10s = [_]Code{ .t3p5, .t4, .t5, .t6 };
/// KS_C=8 split-trellis codes served by the warp-partitioned-N 1..8 row kernel (fitq_dec_wn.cuh).
pub const wn_codes = [_]Code{ .t4, .t5, .t6 };
fn fq10Index(c: Code) ?usize {
    inline for (fq10s, 0..) |n, i| if (c == n) return i;
    return null;
}
fn wnIndex(c: Code) ?usize {
    inline for (wn_codes, 0..) |n, i| if (c == n) return i;
    return null;
}
comptime {
    for (codes) |c| std.debug.assert(c.fq10() == (fq10Index(c) != null));
    for (codes) |c| std.debug.assert(c.hasVsum() == (fq10Index(c) != null));
    for (codes) |c| std.debug.assert(host.wnCode(c) == (wnIndex(c) != null));
}

pub fn decShared(ntx: u32) u32 {
    return host.decode_warps * 8 * @as(u32, @min(ntx, 4)) * 128 * 4 + 16;
}

pub fn narrowShared(ntx: u32) u32 {
    return host.narrow_warps * 8 * ntx * 128 * 4 + 16;
}

/// Dynamic shared bytes for warp-partitioned-N decode: [8*ntx][RSTR=128] int32 + arrival flag (16B aligned).
pub fn wnShared(ntx: u32) u32 {
    return 8 * ntx * 128 * 4 + 16;
}

pub fn rotSlot(e: u32) usize {
    return switch (e) {
        8 => 0,
        16, 32 => 1,
        64 => 2,
        else => 3,
    };
}
const slot = rotSlot;

/// Producer activation bytes for `rows` rows of K values: int8 [rows][rowPitch(k)], f32 absmax, and i32 sum.
pub fn rowsBytes(rows: usize, k: u32) usize {
    return rows * host.rowPitch(k) + 2 * rows * 4;
}

/// Whether the current context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

pub const Kernels = struct {
    load_mod: Module,
    rot_mod: Module,
    dec_mod: Module,
    pre_mod: Module,
    fused: fuse.Fused,
    repack_fn: Function,
    repack_u8_fn: Function,
    rows_fn: Function,
    f32_to_bf16_fn: Function,
    qplane_fns: [codes.len]Function,
    rot_fns: [rot_blocks][4]?Function,
    rot_spread_fns: [2]Function,
    rot_multi_256_fn: Function,
    dec_fns: [codes.len][5][2]Function,
    dec_grid: [codes.len][5][2]u32,
    dec64_fns: [codes.len][2]Function,
    dec64_grid: [codes.len][2]u32,
    sk_fns: [codes.len][2]Function,
    sk_grid: [codes.len][2]u32,
    dec4_fns: [fq10s.len][2]Function,
    dec4_grid: [fq10s.len][2]u32,
    dec8_fns: [2][2]Function,
    dec8_grid: [2][2]u32,
    fq10p_fns: [fq10s.len][2][2]Function,
    fq10p_grid: [fq10s.len][2][2]u32,
    dec_p3_fns: [3][2]Function,
    dec_p3_grid: [3][2]u32,
    plain8_p3_fns: [2]Function,
    plain8_p3_grid: [2]u32,
    table_fns: [codes.len]Function,
    table_grid: [codes.len]u32,
    pre_fns: [codes.len][2]Function,
    once_fns: [codes.len][2]Function,
    narrow_fns: [codes.len][2][2]Function,
    wn_fns: [wn_codes.len]Function,
    wn_grid: [wn_codes.len]u32,
    item_fns: [codes.len]Function,
    quarter_fns: [codes.len]Function,
    compact_fns: [codes.len][2]Function,
    pre_mix2_fn: Function,
    sms: u32,
    smem_optin: u32,
    rot_static_max: u32,
    pdl: bool = false,
    p5k: p5.Kernels,

    /// Loads the five embedded FITQ images (owned: call unload), resolves all kernels, and configures opt-in smem.
    pub fn load(d: *const Driver) !Kernels {
        return @import("fitq_load.zig").load(d);
    }

    pub fn promptFits(k: *const Kernels) bool {
        return host.promptFits(k.smem_optin);
    }
    pub fn promptCompactFits(k: *const Kernels) bool {
        return host.promptCompactFits(k.smem_optin);
    }

    pub fn unload(k: *Kernels) void {
        k.p5k.unload();
        k.fused.unload();
        k.pre_mod.unload();
        k.dec_mod.unload();
        k.rot_mod.unload();
        k.load_mod.unload();
    }

    /// Repack a record's file bytes (`streams` or plain8 `u8`) at `src` into kernel layout at `dst`.
    pub fn repack(k: *const Kernels, s: Stream, code: Code, src: u64, n: u32, kk: u32, dst: u64) !void {
        const bytes = try host.layout(code, n, kk);
        if (src % 16 != 0 or dst % 16 != 0) return error.FitqShape;
        const grid: u32 = @intCast(@min((bytes / 16 + 255) / 256, 4096));
        var a: launch.Args = .{};
        inline for (.{ src, @as(i32, @intCast(n)), @as(i32, @intCast(kk)) }) |v| a.add(v);
        if (code == .plain8) {
            a.add(dst);
            return launch.launch(k.repack_u8_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
        }
        inline for (.{ @as(i32, @intCast(code.words())), dst }) |v| a.add(v);
        try launch.launch(k.repack_fn, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Produce int8 activation rows `x` from bf16 `in[rows][ldi]` with optional Hadamard sign rotation.
    pub fn produce(k: *const Kernels, s: Stream, in: u64, ldi: u32, d: u32, rot_in: u32, signs: u64, sidx: u64, sstride: u32, x: Rows, rows: u32, spread: u64) !void {
        if (rows == 0) return;
        const e = try host.rotValues(rot_in, d);
        if ((rot_in > 1) != (signs != 0) or in % 16 != 0 or ldi % 8 != 0 or ldi < d or signs % 4 != 0) return error.FitqShape;
        if (x.xq % 16 != 0 or x.ldx % 16 != 0 or x.ldx < host.rowPitch(d) or x.amax % 4 != 0 or x.sum % 4 != 0) return error.FitqShape;
        if (host.rotShared(d, rot_in, e) + k.rot_static_max > k.smem_optin) return error.FitqShape;
        const b = std.math.log2_int(u32, rot_in);
        const spread_e = if (spread != 0 and sidx == 0) host.rotSpread(rot_in, d, rows) else null;
        if (spread_e) |se| {
            if (spread % 4 != 0) return error.FitqShape;
            const nb = d / rot_in;
            var a: launch.Args = .{};
            inline for (.{ in, @as(i32, @intCast(ldi)), @as(i32, @intCast(nb)), signs, x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum, spread }) |v| a.add(v);
            const cfg: launch.Config = .{ .grid = .{ .x = rows * nb, .y = 1, .z = 1 }, .block = .{ .x = rot_in / se }, .shared = host.rotSpreadShared(rot_in, se), .pdl = k.pdl };
            return launch.launch(k.rot_spread_fns[@intFromBool(rot_in == 2048)], cfg, s, &a);
        }
        const f = k.rot_fns[b][slot(e)] orelse return error.FitqShape;
        var a: launch.Args = .{};
        inline for (.{ in, @as(i32, @intCast(ldi)), @as(i32, @intCast(d)), signs, sidx, @as(i32, @intCast(sstride)), x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum }) |v| a.add(v);
        const cfg: launch.Config = .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = host.rotThreads(d, e) }, .shared = host.rotShared(d, rot_in, e), .pdl = k.pdl };
        try launch.launch(f, cfg, s, &a);
    }

    /// Produce 1..4 rot_256_8 activation groups in a single multi-sign/multi-input kernel launch.
    pub fn produceMulti256(k: *const Kernels, s: Stream, m: host.RotMulti256, rows: u32) !void {
        if (rows == 0 or m.n <= 0 or m.n > 4) return;
        const d: u32 = @intCast(m.d);
        if (d % 256 != 0 or m.ldi < m.d or m.ldq < @as(i32, @intCast(host.rowPitch(d)))) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(m);
        try launch.launch(k.rot_multi_256_fn, .{ .grid = .{ .x = rows, .y = @intCast(m.n), .z = 1 }, .block = .{ .x = host.rotThreads(d, 8) }, .pdl = k.pdl }, s, &a);
    }

    pub fn splitShape(k: *const Kernels, code: Code, ntx: u32) struct { slots: u32, min_kts: u32 } {
        return .{ .slots = k.dec_grid[@backingInt(code)][std.math.log2_int(u32, ntx)][0], .min_kts = 2 * host.decode_warps };
    }

    pub fn decode(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32) !void {
        return k.decodeVar(s, code, segs, rows, 0, .rule, .rule);
    }
    pub fn decodeSums(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32) !void {
        return k.decodeVar(s, code, segs, rows, 1, .rule, .rule);
    }

    /// Decode rows over a device-built table of `nseg` segments (routed experts, <= 16 rows/segment).
    pub fn decodeTable(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32) !void {
        if (nseg == 0) return;
        if (segs % 8 != 0) return error.FitqShape;
        const ci = @backingInt(code);
        var a: launch.Args = .{};
        a.add(segs);
        a.add(@as(i32, @intCast(nseg)));
        a.add(@as(i32, 0));
        try launch.launch(k.table_fns[ci], .{ .grid = .{ .x = k.table_grid[ci], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, &a);
    }

    pub const Verify = enum { rule, halves, once, one };

    pub fn decodesOnceRead(k: *const Kernels, segs: []const Seg) bool {
        return host.decodesOnceRead(segs, k.sms);
    }
    pub fn decodeRoute(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, route: Verify, sums: bool) !void {
        return k.decodeVar(s, code, segs, rows, @intFromBool(sums), route, .rule);
    }
    pub fn decodeForced(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, route: Route) !void {
        return k.decodeForcedVar(s, code, segs, rows, route, 0);
    }
    pub fn decodeForcedSums(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, route: Route) !void {
        return k.decodeForcedVar(s, code, segs, rows, route, 1);
    }

    fn decodeForcedVar(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, route: Route, v: usize) !void {
        switch (route) {
            .rule => return k.decodeVar(s, code, segs, rows, v, .rule, .rule),
            .halves => return k.decodeVar(s, code, segs, rows, v, .rule, .halves),
            .once => {
                if (rows > 4 * host.decode_rows) return error.FitqShape;
                return k.decodeVar(s, code, segs, rows, v, .once, .rule);
            },
        }
    }

    pub fn decodeSk(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32) !void {
        return k.decodeSkVar(s, code, segs, rows, 0);
    }
    pub fn decodeSkSums(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32) !void {
        return k.decodeSkVar(s, code, segs, rows, 1);
    }

    fn decodeSkVar(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, v: usize) !void {
        if (segs.len == 0) return;
        if (rows == 0 or rows > verify_rows) return error.FitqShape;
        const ci = @backingInt(code);
        var a: launch.Args = .{};
        inline for (.{ try SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)) }) |x| a.add(x);
        try launch.launch(k.sk_fns[ci][v], .{ .grid = .{ .x = k.sk_grid[ci][v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(16) }, s, &a);
    }

    fn decodeVar(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, v: usize, route: Verify, froute: Route) !void {
        if (segs.len == 0) return;
        if (rows == 0 or rows > verify_rows) return error.FitqShape;
        const ci = @backingInt(code);
        var a: launch.Args = .{};
        inline for (.{ try SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)) }) |x| a.add(x);
        if (rows > 4 * host.decode_rows) {
            return launch.launch(k.dec_fns[ci][4][v], .{ .grid = .{ .x = k.dec_grid[ci][4][v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(16) }, s, &a);
        }
        const t: usize = if (rows > 2 * host.decode_rows) 3 else if (rows > host.decode_rows) 2 else if (rows > 8) 1 else 0;
        if (route == .once or (route == .rule and froute != .halves and t == 3 and k.decodesOnceRead(segs))) {
            return launch.launch(k.dec64_fns[ci][v], .{ .grid = .{ .x = k.dec64_grid[ci][v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = host.onceReadShared(code) }, s, &a);
        }
        const ntx: u32 = @as(u32, 1) << @intCast(t);
        const total_units: u32 = @intCast(segs[segs.len - 1].unit0 + segs[segs.len - 1].units);
        if (t < 2 and route != .one) {
            if (try k.p5k.rfk.tryLaunchSkSmall(s, code, segs, t, v, &a)) return;
            if (rows == 1 and code == .plain8) return k.p5k.rfk.launchPlain8U1(s, v, segs);
            if (p5.on() and t == 0 and code == .plain8) return k.p5k.launchPlain8Hp(s, v, total_units, &a);
            if (dense.p4On() and total_units > k.sms) {
                if (t == 0) if (fq10Index(code)) |fi| if (fi < 3) {
                    return launch.launch(k.dec_p3_fns[fi][v], .{ .grid = .{ .x = @min(k.dec_p3_grid[fi][v], total_units), .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, &a);
                };
                if (t == 1 and code == .plain8) {
                    return launch.launch(k.plain8_p3_fns[v], .{ .grid = .{ .x = @min(k.plain8_p3_grid[v], total_units), .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(2) }, s, &a);
                }
            }
            if (t == 1 and code == .plain8) return k.p5k.rfk.launchPlain8Hp2(s, v, total_units, &a);
            if (fq10Index(code)) |fi| return launch.launch(k.fq10p_fns[fi][t][v], .{ .grid = .{ .x = k.fq10p_grid[fi][t][v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(ntx) }, s, &a);
        }
        if (t == 2 and code == .plain8 and route != .one) return k.p5k.rfk.launchPlain8_4c(s, v, &a);
        try launch.launch(k.dec_fns[ci][t][v], .{ .grid = .{ .x = k.dec_grid[ci][t][v], .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(ntx) }, s, &a);
    }

    /// Zero-sum u4v decode for t3p5..t6 at 1..4 rows (and t3p5/t4 at 5..8 rows via _8v); falls back cleanly otherwise.
    pub fn decode4(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, vs: []const u64) !void {
        return k.decode4Var(s, code, segs, rows, vs, 0);
    }
    pub fn decode4Sums(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, vs: []const u64) !void {
        return k.decode4Var(s, code, segs, rows, vs, 1);
    }

    fn decode4Var(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32, vs: []const u64, v: usize) !void {
        if (segs.len == 0) return;
        const fi = fq10Index(code) orelse return error.FitqShape;
        if (rows == 0 or rows > 8 or vs.len != segs.len) return error.FitqShape;
        if (rows > 4 and code != .t3p5 and code != .t4) return k.decodeVar(s, code, segs, rows, v, .rule, .rule);
        var a: launch.Args = .{};
        inline for (.{ try SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)), try host.VsTab.of(vs) }) |x| a.add(x);
        if (try k.p5k.rfk.tryLaunchU4v(s, code, segs, rows, v, &a)) return;
        const fn_ = if (rows <= 4) k.dec4_fns[fi][v] else k.dec8_fns[fi][v];
        const grid = if (rows <= 4) k.dec4_grid[fi][v] else k.dec8_grid[fi][v];
        try launch.launch(fn_, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1) }, s, &a);
    }

    pub fn narrowFits(k: *const Kernels, blocks: u32, nseg: usize) bool {
        return host.narrowFits(blocks, nseg, k.sms);
    }
    pub fn planNarrow(k: *const Kernels, segs: []Seg, code: Code) Plan {
        return host.planNarrow(segs, code, k.sms);
    }
    pub fn decodeNarrow(k: *const Kernels, s: Stream, code: Code, seg: Seg, rows: u32) !void {
        return k.narrowVar(s, code, seg, rows, 0);
    }
    pub fn decodeNarrowSums(k: *const Kernels, s: Stream, code: Code, seg: Seg, rows: u32) !void {
        return k.narrowVar(s, code, seg, rows, 1);
    }

    /// Warp-partitioned-N non-atomic split-K decode for t4/t5/t6 at 1..8 rows (fitq_dec_wn.cuh).
    pub fn decodeNarrowWn(k: *const Kernels, s: Stream, code: Code, segs: []const Seg, rows: u32) !void {
        if (segs.len == 0) return;
        const wi = wnIndex(code) orelse return error.FitqShape;
        if (rows == 0 or rows > 8) return error.FitqShape;
        for (segs) |sg| {
            if (sg.nks <= 0 or sg.units < 0) return error.FitqShape;
            if (sg.nks > 1 and (sg.acc == 0 or sg.cnt == 0)) return error.FitqShape;
        }
        const total_i = segs[segs.len - 1].unit0 + segs[segs.len - 1].units;
        if (total_i <= 0) return;
        const total: u32 = @intCast(total_i);
        const grid = @max(@min(k.wn_grid[wi], total), 1);
        var a: launch.Args = .{};
        inline for (.{ try SegTab.of(segs), @as(i32, @intCast(segs.len)), @as(i32, @intCast(rows)) }) |x| a.add(x);
        const cfg: launch.Config = .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = wnShared(1) };
        try launch.launch(k.wn_fns[wi], cfg, s, &a);
    }

    fn narrowVar(k: *const Kernels, s: Stream, code: Code, seg: Seg, rows: u32, v: usize) !void {
        if (rows == 0 or rows > host.decode_rows) return error.FitqShape;
        const t: usize = if (rows > 8) 1 else 0;
        var a: launch.Args = .{};
        a.add(seg);
        a.add(@as(i32, @intCast(rows)));
        const cfg: launch.Config = .{ .grid = .{ .x = k.sms, .y = 1, .z = 1 }, .block = .{ .x = 32 * host.narrow_warps }, .shared = narrowShared(@intCast(t + 1)) };
        try launch.launch(k.narrow_fns[@backingInt(code)][t][v], cfg, s, &a);
    }

    pub fn prompt(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32) !void {
        return k.promptVar(s, code, segs, nseg, blocks, rows, 0, false);
    }
    pub fn promptSums(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32) !void {
        return k.promptVar(s, code, segs, nseg, blocks, rows, 1, false);
    }
    pub fn promptCompact(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32) !void {
        return k.promptVar(s, code, segs, nseg, blocks, rows, 0, true);
    }
    pub fn promptCompactSums(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32) !void {
        return k.promptVar(s, code, segs, nseg, blocks, rows, 1, true);
    }

    fn promptVar(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, v: usize, compact: bool) !void {
        if (nseg == 0 or rows == 0) return;
        if (blocks == 0 or segs % 8 != 0) return error.FitqShape;
        if (compact and !k.promptCompactFits() or !compact and !k.promptFits()) return error.FitqPromptNeedsSm80;
        const grid = @as(u64, (rows + 127) / 128) * blocks;
        if (grid > std.math.maxInt(i32)) return error.FitqShape;
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)) }) |x| a.add(x);
        if (code == .plain8 and k.promptCompactFits()) {
            if (v == 0) if (try k.p5k.rfk.tryLaunchPlain8SkW3(s, segs, nseg, blocks, rows)) return;
            return k.p5k.rfk.launchPlain8Direct(s, v, @intCast(grid), &a);
        }
        const fn_ = if (compact) k.compact_fns[@backingInt(code)][v] else k.pre_fns[@backingInt(code)][v];
        const cfg: launch.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (compact) 128 else pre_threads }, .shared = if (compact) host.prompt_compact_shared else prompt_shared };
        try launch.launch(fn_, cfg, s, &a);
    }

    pub fn promptOnce(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, k_most: u32) !void {
        return k.promptOnceVar(s, code, segs, nseg, blocks, rows, tab, k_most, 0, dense.p4On());
    }
    pub fn promptOnceSums(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, k_most: u32) !void {
        return k.promptOnceVar(s, code, segs, nseg, blocks, rows, tab, k_most, 1, dense.p4On());
    }
    pub fn promptOnceCompact(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, k_most: u32) !void {
        return k.promptOnceVar(s, code, segs, nseg, blocks, rows, tab, k_most, 0, true);
    }

    fn promptOnceVar(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, blocks: u32, rows: u32, tab: u64, k_most: u32, v: usize, compact: bool) !void {
        if (nseg == 0 or rows == 0) return;
        if (blocks == 0 or segs % 8 != 0 or tab == 0 or tab % 16 != 0 or k_most == 0) return error.FitqShape;
        const use_c = compact and k.promptCompactFits();
        if (!use_c and !k.promptFits()) return error.FitqPromptNeedsSm80;
        const nch2 = host.onceChunks(k_most);
        const pre_grid = @as(u64, blocks) * (nch2 / 2);
        const grid = @as(u64, if (use_c) (rows + 127) / 128 else (rows + 255) / 256) * blocks;
        if (grid > std.math.maxInt(i32) or pre_grid > std.math.maxInt(i32)) return error.FitqShape;
        if (use_c and code == .plain8) {
            if (v == 0) if (try k.p5k.rfk.tryLaunchPlain8SkW3(s, segs, nseg, blocks, rows)) return;
            var da: launch.Args = .{};
            inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)) }) |x| da.add(x);
            return k.p5k.rfk.launchPlain8Direct(s, v, @intCast(grid), &da);
        }
        var p: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), tab, @as(i32, @intCast(nch2)) }) |x| p.add(x);
        try k.p5k.rfk.launchPredec1w(s, code, @intCast(pre_grid), &p);
        var a: launch.Args = .{};
        inline for (.{ segs, @as(i32, @intCast(nseg)), @as(i32, @intCast(rows)), tab, @as(i32, @intCast(nch2)) }) |x| a.add(x);
        if (use_c) return k.p5k.rfk.launchPre1cW3(s, v, @intCast(grid), &a);
        const cfg: launch.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = pre_threads }, .shared = host.prompt_once_shared };
        try launch.launch(k.once_fns[@backingInt(code)][v], cfg, s, &a);
    }

    pub fn promptTable(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, units: u32) !void {
        return k.promptTableVar(s, code, segs, nseg, units, false);
    }
    pub fn promptCompactTable(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, units: u32) !void {
        return k.promptTableVar(s, code, segs, nseg, units, true);
    }

    fn promptTableVar(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, units: u32, compact: bool) !void {
        if (nseg == 0) return;
        if (units == 0 or segs % 8 != 0) return error.FitqShape;
        if (compact and !k.promptCompactFits() or !compact and !k.promptFits()) return error.FitqPromptNeedsSm80;
        var a: launch.Args = .{};
        a.add(segs);
        a.add(@as(i32, @intCast(nseg)));
        a.add(@as(i32, 0));
        const fn_ = if (compact) k.compact_fns[@backingInt(code)][0] else k.pre_fns[@backingInt(code)][0];
        try launch.launch(fn_, .{ .grid = .{ .x = units, .y = 1, .z = 1 }, .block = .{ .x = if (compact) 128 else pre_threads }, .shared = if (compact) host.prompt_compact_shared else prompt_shared }, s, &a);
    }

    pub fn promptItems(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, units: u32) !void {
        if (nseg == 0) return;
        if (units == 0 or segs % 8 != 0) return error.FitqShape;
        if (!host.itemFits(k.smem_optin)) return error.FitqPromptNeedsSm80;
        var a: launch.Args = .{};
        a.add(segs);
        a.add(@as(i32, @intCast(nseg)));
        try launch.launch(k.item_fns[@backingInt(code)], .{ .grid = .{ .x = units, .y = 1, .z = 1 }, .block = .{ .x = pre_threads }, .shared = host.prompt_item_shared }, s, &a);
    }

    pub fn promptQuarter(k: *const Kernels, s: Stream, code: Code, segs: u64, nseg: u32, units: u32) !void {
        if (nseg == 0) return;
        if (units == 0 or segs % 8 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(segs);
        a.add(@as(i32, @intCast(nseg)));
        try launch.launch(k.quarter_fns[@backingInt(code)], .{ .grid = .{ .x = units, .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = host.prompt_quarter_shared }, s, &a);
    }

    /// Round `count` fp32 values at `src` into bf16 at `dst` (RNE).
    pub fn f32ToBf16(k: *const Kernels, s: Stream, src: u64, dst: u64, count: u32) !void {
        if (count == 0) return;
        if (src % 4 != 0 or dst % 2 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(i32, @intCast(count)));
        try launch.launch(k.f32_to_bf16_fn, .{ .grid = .{ .x = (count + 255) / 256, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Lookup int8row rows to bf16 (SPEC §5.3).
    pub fn expandRows(k: *const Kernels, s: Stream, u: u64, row_scale: u64, ids: u64, out: u64, d: u32, rows: u32) !void {
        if (rows == 0) return;
        if (d == 0 or d > std.math.maxInt(i32) or row_scale % 2 != 0 or out % 2 != 0 or ids % 4 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        for ([_]u64{ u, row_scale, ids, out }) |p| a.add(p);
        a.add(@as(i32, @intCast(d)));
        try launch.launch(k.rows_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Decode check: expand kernel-order tiles `w` back to row-major u8 plane `q[n][k]`.
    pub fn qplane(k: *const Kernels, s: Stream, code: Code, w: u64, n: u32, kk: u32, q: u64) !void {
        _ = try host.layout(code, n, kk);
        if (w % 16 != 0 or q % 4 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(w);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(kk)));
        a.add(q);
        try launch.launch(k.qplane_fns[@backingInt(code)], .{ .grid = .{ .x = 512, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }
};

test "fitq: every wrapper entry point compiles against the launch API" {
    _ = host;
    _ = fuse;
    _ = moe;
    _ = dense;
    _ = p5;
    _ = p5.rf;
    std.testing.refAllDecls(Kernels);
}

test "fitq: producer launches emit PDL only when enabled on sm_90+" {
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 12;
        var plain: usize = 0;
        var pdl: usize = 0;
        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg.attrs) |attrs| for (attrs[0..cfg.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl += 1;
            };
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    try std.testing.expect(dependentLaunches(&d));
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: Stream = .{ .d = &d, .handle = null };
    var k: Kernels = undefined;
    k.rot_fns = @splat(@splat(null));
    k.sms = 48;
    k.smem_optin = 98304;
    k.rot_static_max = 0;
    k.pdl = false;
    k.rot_fns[std.math.log2_int(u32, 2048)][slot(16)] = f;
    k.rot_spread_fns = .{ f, f };
    k.rot_multi_256_fn = f;
    const x: Rows = .{ .xq = 64, .ldx = 2048, .amax = 128, .sum = 192 };
    const x6: Rows = .{ .xq = 64, .ldx = 6144, .amax = 128, .sum = 192 };
    const rm: host.RotMulti256 = .{ .in = .{ 16, 0, 0, 0 }, .isign = .{ 32, 0, 0, 0 }, .xq = .{ 64, 0, 0, 0 }, .xamax = .{ 128, 0, 0, 0 }, .xsum = .{ 192, 0, 0, 0 }, .n = 1, .ldi = 256, .d = 256, .ldq = 256 };

    Mock.plain = 0;
    Mock.pdl = 0;
    k.pdl = true;
    try k.produce(s, 16, 2048, 2048, 2048, 32, 0, 0, x, 1, 0);
    try k.produce(s, 16, 6144, 6144, 2048, 32, 0, 0, x6, 1, 256);
    try k.produceMulti256(s, rm, 1);
    try std.testing.expectEqual(@as(usize, 3), Mock.pdl);
    try std.testing.expectEqual(@as(usize, 0), Mock.plain);

    k.pdl = false;
    try k.produce(s, 16, 2048, 2048, 2048, 32, 0, 0, x, 1, 0);
    try k.produce(s, 16, 6144, 6144, 2048, 32, 0, 0, x6, 1, 256);
    try k.produceMulti256(s, rm, 1);
    try std.testing.expectEqual(@as(usize, 3), Mock.plain);
    try std.testing.expectEqual(@as(usize, 3), Mock.pdl);
}
