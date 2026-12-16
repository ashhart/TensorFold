//! The lane matmul (qmmf.cu) for FP4, FP8, MXFP8, FP8G and BF16 weights, with its kernel, tile and slices.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const abi = @import("abi.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const group = 64; // inputs a kernel stage reads
pub const fused_rows = 256; // rows from which a projection's K slices meet in one block (linear.py FUSED_ROWS)
const bn = 64;
const threads = 128; // WM 1 x WN 4 warps

/// The packed formats (qmmf.cu Mode): FP4, FP8, MXFP8, FP8G, BF16, and opt-in RHT-NVFP4 (qmmf_rht4.cuh).
pub const Mode = enum(u3) { fp4 = 0, fp8 = 1, mxfp8 = 2, fp8g = 3, bf16 = 4, rht4 = 5 };

const modes = [_]Mode{ .fp4, .fp8, .mxfp8, .fp8g, .bf16 };

fn modeIndex(mode: Mode) usize {
    return std.mem.indexOfScalar(Mode, &modes, mode).?;
}

/// The dynamic shared bytes of a BM-row tile (qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM).
pub fn sharedBytes(mode: Mode, bm: u32) u32 {
    const w: u32 = switch (mode) {
        .fp4, .rht4 => bn * group / 2,
        .fp8, .mxfp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g or mode == .rht4) bn * 4 else if (mode == .mxfp8) bn * 2 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const partials = (bm / 16) * 2 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// K slices for an (n, k) weight, from the shape alone so a row's bits never depend on the row count (qmm.split_k).
pub fn splitK(n: usize, k: usize) u32 {
    const tiles = (n + bn - 1) / bn;
    const groups = k / group;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 8) sk *= 2;
    return @intCast(sk);
}

/// The row tile: 16 or 32 rows, else 64-row tiles side by side (qmm.bucket).
pub fn bucket(m: usize) u32 {
    return if (m <= 16) 16 else if (m <= 32) 32 else 64;
}

/// A packed projection on the device: codes or words, scale tiles, optional per-row fp32 scales, tensor scale, shape.
pub const Weight = struct { mode: Mode, codes: u64, scales: u64, row_scales: u64 = 0, scale: f32 = 1.0, n: u32, k: u32, npad: u32, act: f32 = 0, sk: u32 = 0 };

pub const Many = @import("qmmf_many.zig").Many;
/// Whether matmulMany takes `parts` in one grouped launch rather than one matmulOut each.
pub const manyEligible = @import("qmmf_many.zig").eligible;
/// `w` with its K slices pinned to `sk`: 1, 2, 4 or 8, dividing its groups and leaving at least 8 a slice.
pub fn pinned(w: Weight, sk: u32) error{BadSplit}!Weight {
    const groups = w.k / group;
    if (sk == 0 or sk > 8 or sk & (sk - 1) != 0 or groups % sk != 0 or (sk != 1 and groups / sk < 8)) return error.BadSplit;
    var out = w;
    out.sk = sk;
    return out;
}

/// The base tile and slice meeting from shapes alone; Lane may enlarge a BF16 prompt tile on sm_12x.
pub const Plan = struct { bm: u32, sk: u32, fused: bool, cluster: bool, reduce: bool };

pub fn plan(m: usize, n: usize, k: usize, clusters: bool) Plan {
    return planSlices(m, splitK(n, k), clusters);
}

/// A packed weight's K slices: its pinned ones if any, else its shape's. Every kernel that slices `w` takes these.
pub fn slices(w: Weight) u32 {
    return if (w.sk != 0) w.sk else splitK(w.n, w.k);
}

/// plan() for a packed weight, on slices(w).
pub fn planFor(m: usize, w: Weight, clusters: bool) Plan {
    return planSlices(m, slices(w), clusters);
}

fn planSlices(m: usize, sk: u32, clusters: bool) Plan {
    const fused = sk > 1 and m >= fused_rows;
    const cluster = !fused and sk > 1 and sk <= 8 and clusters;
    return .{ .bm = if (fused) 64 else bucket(m), .sk = sk, .fused = fused, .cluster = cluster, .reduce = !fused and sk > 1 and !cluster };
}

/// V16.4 opt-in BM=128 weight-reuse tile (WM=2, WN=4, 256 threads): halves weight LPDDR5X reads (alpha: 2.0x -> 1.0x)
/// for 65 <= M <= 128 across qmmf and qmmf_rht4 with 100% bit-exact W4A16/W8A16/BF16 output (default OFF).
pub const v164_bm128_env = "TF_THOR_V164_QMMF_BM128";
/// V16.5 opt-in 2-CTA/SM BM=128, BN=32 tile (`__launch_bounds__(256, 2)`, MT=4, NT=1): drops registers from 152-165
/// (1 CTA/SM) -> <= 128 (2 CTAs/SM, 0 B spills) and doubles grid CTAs to kill the M in [65, 127] drain cliff (default OFF).
pub const v165_qmmf_2cta_env = "TF_THOR_V165_QMMF_2CTA";

pub fn bm128EnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn bm128Enabled() bool {
    return bm128EnabledFor(if (std.c.getenv(v164_bm128_env)) |p| std.mem.span(p) else null);
}

pub fn qmmf2CtaEnabledFor(v: ?[]const u8) bool {
    return bm128EnabledFor(v);
}

pub fn qmmf2CtaEnabled() bool {
    return qmmf2CtaEnabledFor(if (std.c.getenv(v165_qmmf_2cta_env)) |p| std.mem.span(p) else null);
}

/// Dynamic shared bytes of the V16.5 2-CTA/SM 128x32 tile (qmmf.cu Tile<MODE, 128, 32, 2, 4, 4>::SMEM).
pub fn sharedBytes2Cta(mode: Mode) u32 {
    const bn_half: u32 = 32;
    const w: u32 = switch (mode) {
        .fp4, .rht4 => bn_half * group / 2,
        .fp8, .mxfp8, .fp8g => bn_half * group,
        .bf16 => bn_half * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g or mode == .rht4) bn_half * 4 else if (mode == .mxfp8) bn_half * 2 else 0;
    const stage = (128 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 4 * 1 * 4 * 256 * 4;
    return @max(4 * stage, partials);
}

/// qmmf.cu's V16.5 2-CTA/SM BM=128, BN=32 extern "C" symbol name.
pub fn bm128x32Symbol(
    comptime mode: Mode,
    comptime cluster: bool,
    comptime fused: bool,
    comptime wide: bool,
) [:0]const u8 {
    const m_str = switch (mode) {
        .fp4 => "fp4",
        .fp8 => "fp8",
        .mxfp8 => "mxfp8",
        .fp8g => "fp8g",
        .bf16 => "bf16",
        .rht4 => @compileError("use qmmf_rht4.bm128x32EntrySymbol for rht4"),
    };
    const c_str = if (fused) "f" else if (cluster) "c" else "p";
    const o_str = if (wide) "f32" else "bf16";
    return "tf_qmmf_128x32_" ++ m_str ++ "_" ++ c_str ++ "_" ++ o_str;
}

fn loadBm128x32(mod: Module) ?Bm128Set {
    if (!qmmf2CtaEnabled()) return null;
    var set: Bm128Set = undefined;
    inline for (modes, 0..) |mode, mi| {
        const sm = sharedBytes2Cta(mode);
        inline for (.{ false, true }, 0..) |wide, oi| {
            inline for (.{ .{ false, false }, .{ true, false }, .{ false, true } }, 0..) |cf, ci| {
                const f = mod.function(bm128x32Symbol(mode, cf[0], cf[1], wide)) catch return null;
                f.allowDynamicShared(sm) catch return null;
                set[mi][oi][ci] = f;
            }
        }
    }
    return set;
}

/// qmmf.cu's BM=128 weight-reuse instance name (WM=2, WN=4, STAGES=4, 256 threads).
pub fn bm128Symbol(
    comptime mode: Mode,
    comptime cluster: bool,
    comptime fused: bool,
    comptime wide: bool,
) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi128ELi64ELi2ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    const flags = .{ @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) };
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), flags[0], flags[1], flags[2] });
}

/// Per mode, Out (bf16 / f32), then plain / cluster / fused BM=128 weight-reuse kernels.
pub const Bm128Set = [modes.len][2][3]Function;

fn loadBm128(mod: Module) ?Bm128Set {
    if (!bm128Enabled()) return null;
    var set: Bm128Set = undefined;
    inline for (modes, 0..) |mode, mi| {
        const sm = sharedBytes(mode, 128);
        inline for (.{ false, true }, 0..) |wide, oi| {
            inline for (.{ .{ false, false }, .{ true, false }, .{ false, true } }, 0..) |cf, ci| {
                const f = mod.function(bm128Symbol(mode, cf[0], cf[1], wide)) catch return null;
                f.allowDynamicShared(sm) catch return null;
                set[mi][oi][ci] = f;
            }
        }
    }
    return set;
}

/// qmmf.cu's instance names, per mode: row tiles 16, 32, 64 (each plain, then with a cluster), then the fused kernel.
fn symbol(
    comptime mode: Mode,
    comptime bm: u32,
    comptime cluster: bool,
    comptime fused: bool,
    comptime wide: bool,
) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi{d}ELi64ELi1ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    const flags = .{ @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) };
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), bm, flags[0], flags[1], flags[2] });
}

/// The 16-row tile at 32 columns a block (MXFP8 and BF16): plain, then with a cluster.
pub fn halfSymbol(comptime mode: Mode, comptime cluster: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi16ELi32ELi1ELi4ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide), @intFromBool(cluster) });
}

/// Dynamic shared bytes of the half tile: a stage holds half the weights (and scales) of the 64-column tile's.
pub fn halfShared(mode: Mode) u32 {
    const w: u32 = if (mode == .bf16) 32 * group * 2 else if (mode == .fp4 or mode == .rht4) 32 * group / 2 else 32 * group;
    const s: u32 = if (mode == .mxfp8) 32 * 2 else if (mode == .fp4 or mode == .fp8g or mode == .rht4) 32 * 4 else 0;
    const stage = (16 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 1 * 1 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// MXFP8/BF16 decode calls take half tiles below this many 64-column blocks (TF_QMMF_HALF_BELOW; 0 never): same sums.
pub const half_below_default: usize = 96;

fn halfBelow() !usize {
    return @import("sys").environment.read(usize, "TF_QMMF_HALF_BELOW", half_below_default);
}

pub fn halfModeIndex(mode: Mode) ?usize {
    return switch (mode) {
        .mxfp8 => 0,
        .bf16 => 1,
        else => null,
    };
}

pub const reduce_symbols = [2][:0]const u8{
    "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
    "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
};
const row_tiles = [_]u32{ 16, 32, 64 };

/// What a call writes: bf16 rows, or the fp32 sums unrounded (a tensor-parallel rank's partial rows).
pub const Out = enum { bf16, f32 };

fn loadTiles(mod: Module, comptime mode: Mode, comptime wide: bool) ![7]Function {
    var set: [7]Function = undefined;
    inline for (row_tiles, 0..) |bm, ti| inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(symbol(mode, bm, cl, false, wide));
        try f.allowDynamicShared(sharedBytes(mode, bm));
        set[ti * 2 + ci] = f;
    };
    set[6] = try mod.function(symbol(mode, 64, false, true, wide));
    try set[6].allowDynamicShared(sharedBytes(mode, 64));
    return set;
}

/// BF16 prompt tile: 128x128, eight warps, three 32 KiB stages and one barrier per stage.
pub const prompt_shared: u32 = 3 * (128 + 128) * group * 2 + 128;
pub const prompt_rows: usize = 512;
pub const prompt_k32_shared: u32 = 3 * (128 + 128) * 32 * 2;

pub fn promptK32Symbol(comptime out: Out) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{@intFromBool(out == .f32)});
}

/// The prompt tile's blocks: its K slices meet inside a block, so one block per 128 x 128 output tile.
pub fn promptBlocks(m: usize, n: usize) usize {
    return (m + 127) / 128 * ((n + 127) / 128);
}

pub fn promptSymbol(comptime out: Out, comptime fused: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb{d}ELb0ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(out == .f32), @intFromBool(fused) });
}

/// Only large BF16 grids use the prompt tile; the packed allocation contains complete 128-column tiles.
pub fn promptEligible(m: usize, w: Weight) bool {
    return m >= prompt_rows and w.mode == .bf16 and w.n >= 128 and
        (w.k >= 512 or (w.n == 10240 and w.k == 320)) and w.npad % 128 == 0;
}

pub const Lane = struct {
    mod: Module,
    fns: [modes.len][7]Function, // per mode: lane16, lane16c, lane32, lane32c, lane64, lane64c, fused
    f32_fns: [modes.len][7]Function,
    reduce: [2]Function, // by Out
    half: [2][2][2]Function, // by halfModeIndex, Out, then plain / cluster
    half_n: ?@import("qmmf_half.zig").Set = null, // TF_QMMF_HALF_BN: FP4, FP8 and FP8G half tiles too
    bm48: ?@import("qmmf_bm48.zig").Set = null, // TF_THOR_QMMF_BM48: 48-row MXFP8/BF16 decode tile (M in 33..48)
    bm128: ?Bm128Set = null, // TF_THOR_V164_QMMF_BM128=1: 128-row weight-reuse tiles (M > 64, 256 threads)
    bm128x32: ?Bm128Set = null, // TF_THOR_V165_QMMF_2CTA=1: 2-CTA/SM 128x32 tiles (M > 64, 256 threads, <=128 regs)
    rht4: ?@import("qmmf_rht4.zig").Set = null, // TF_THOR_{DENSE,HC}_RHT4: fused B=64 RHT + NVFP4 decode kernels
    half_below: usize = half_below_default,
    shared_down: [4]Function = undefined,
    /// Output columns from which this lane fuses a split-K cluster call; 0 keeps its original schedule.
    fuse_split_n: usize = 0,
    fuse_s: [2][2][2]Function = undefined, // by halfModeIndex, Out, row tile 16 then 32: the fused form at decode rows
    many: [6]Function = undefined,
    prompt: ?[2][2]Function = null, // Out, then plain / fused; loadPrompt() fills it on sm_12x
    prompt_k32: ?[2]Function = null, // Out; unsplit BF16 prompt calls, loadPrompt() fills it on sm_12x
    prompt_sms: usize = 0, // the device's SMs: the tile runs when its blocks fill more than half of them
    clusters: bool, // sm_90 on: slices meet in a cluster's shared memory
    pdl: bool = false, // decode launches dependent (qmmf_kernel waits after its weight loads); weights fixed after load
    thor: ?*@import("thor_lane.zig").Thor = null, // cc 11.0 prompt GEMMs on cuBLASLt (TF_THOR_LANE=0 off)

    pub fn load(d: *const Driver, capability_major: u32) !Lane {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.qmmf);
        errdefer mod.unload();
        var l: Lane = .{
            .mod = mod,
            .fns = undefined,
            .f32_fns = undefined,
            .reduce = undefined,
            .half = undefined,
            .clusters = capability_major >= 9,
        };
        inline for (modes, 0..) |mode, mi| {
            l.fns[mi] = try loadTiles(mod, mode, false);
            l.f32_fns[mi] = try loadTiles(mod, mode, true);
        }
        for (&l.reduce, reduce_symbols) |*f, name| f.* = try mod.function(name);
        inline for (.{ Mode.mxfp8, Mode.bf16 }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ false, true }, 0..) |cl, ci| {
            const f = try mod.function(halfSymbol(mode, cl, wide));
            try f.allowDynamicShared(halfShared(mode));
            l.half[mi][oi][ci] = f;
        };
        for (@import("qmmf_shared.zig").symbols, &l.shared_down) |name, *f| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(sharedBytes(.bf16, 64));
        }
        inline for (.{ Mode.mxfp8, Mode.bf16 }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ 16, 32 }, 0..) |bm, bi| {
            const f = try mod.function(symbol(mode, bm, false, true, wide));
            try f.allowDynamicShared(sharedBytes(mode, bm));
            l.fuse_s[mi][oi][bi] = f;
        };
        inline for (@import("qmmf_many.zig").symbols, 0..) |name, i| {
            l.many[i] = try mod.function(name);
            try l.many[i].allowDynamicShared(sharedBytes(.fp4, row_tiles[i / 2]));
        }
        l.half_below = try halfBelow();
        try @import("qmmf_half.zig").apply(&l, d);
        @import("qmmf_bm48.zig").apply(&l, d);
        l.bm128 = loadBm128(mod);
        l.bm128x32 = loadBm128x32(mod);
        @import("qmmf_rht4.zig").apply(&l, d);
        return l;
    }

    /// The BF16 prompt tile on the current device if it is sm_12x; only families that timed their shapes call this.
    pub fn loadPrompt(l: *Lane, d: *const Driver) !void {
        if ((try d.currentCapability()) / 10 != 12) return;
        var prompt: [2][2]Function = undefined;
        inline for (.{ Out.bf16, Out.f32 }, 0..) |out, oi| inline for (.{ false, true }, 0..) |fused, fi| {
            const f = try l.mod.function(promptSymbol(out, fused));
            try f.allowDynamicShared(prompt_shared);
            prompt[oi][fi] = f;
        };
        var k32: [2]Function = undefined;
        inline for (.{ Out.bf16, Out.f32 }, 0..) |out, oi| {
            const f = try l.mod.function(promptK32Symbol(out));
            try f.allowDynamicShared(prompt_k32_shared);
            k32[oi] = f;
        }
        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        l.prompt = prompt; l.prompt_k32 = k32; l.prompt_sms = @intCast(@max(sms, 1));
    }

    pub fn unload(l: *Lane) void {
        if (l.thor) |t| t.unload();
        if (l.rht4) |*r| r.deinit();
        l.mod.unload();
    }
    /// Slice partials a call needs (fp32 [sk][m][n]) when it reduces them, else 0.
    pub fn partBytes(l: Lane, m: usize, w: Weight) usize {
        const p = planFor(m, w, l.clusters);
        return @import("qmmf_part_bytes.zig").required(m, w.n, p.sk, p.reduce);
    }
    /// y [m, n] bf16 = x [m, k] bf16 (rows `ldx` apart) times the weight, fp32 sums; `part` holds partBytes.
    pub fn matmul(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !void {
        return l.matmulOut(s, x, ldx, m, w, y, .bf16, part);
    }
    /// Preserve FP32 outputs for a later residual or tensor-rank sum.
    pub fn matmulF32(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !void {
        return l.matmulOut(s, x, ldx, m, w, y, .f32, part);
    }
    pub const matmulMany = @import("qmmf_many.zig").matmulMany;
    pub const matmulF32Strided = @import("qmmf_shared.zig").matmulF32Strided;
    /// The actual prompt selection: loaded tiles, the pinned slice plan, and blocks over half the SMs.
    pub fn usesPrompt(l: Lane, m: usize, w: Weight) bool {
        const p = planFor(m, w, l.clusters);
        return promptEligible(m, w) and !p.cluster and !p.reduce and l.prompt != null and
            2 * promptBlocks(m, w.n) > l.prompt_sms;
    }
    /// matmul() writing y as `out` says: bf16, or fp32.
    pub fn matmulOut(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64) !void {
        if (m >= 64 and (w.mode == .fp4 or w.mode == .mxfp8 or w.mode == .bf16 or w.mode == .rht4)) if (l.thor) |t| if (t.takesOut(s, m, w, if (m == 1) w.k else ldx, out)) return t.run(s, x, if (m == 1) w.k else ldx, m, w, y, out);
        if (w.mode == .rht4) return @import("qmmf_rht4.zig").matmulOut(l, s, x, ldx, m, w, y, out, part);
        const p = planFor(m, w, l.clusters);
        if (p.reduce and part == 0) return error.MissingLanePart;
        const set = (if (out == .f32) l.f32_fns else l.fns)[modeIndex(w.mode)];
        const ti: usize = if (p.bm == 16) 0 else if (p.bm == 32) 1 else 2;
        const prompt = l.usesPrompt(m, w);
        const k32 = prompt and p.sk == 1 and l.prompt_k32 != null;
        const hm = halfModeIndex(w.mode);
        const use48 = m > 32 and m <= 48 and !p.fused and !prompt and hm != null and @import("qmmf_bm48.zig").hasBm48(l.bm48);
        const use128x32 = m > 64 and !prompt and l.bm128x32 != null;
        const use128 = !use128x32 and m > 64 and !prompt and l.bm128 != null;
        const bm: usize = if (prompt) 128 else if (use128x32 or use128) 128 else if (use48) 48 else p.bm;
        const rows_t = (m + bm - 1) / bm;
        const fs = l.fuse_split_n != 0 and p.cluster and w.n >= l.fuse_split_n and hm != null;
        const hn = if (l.half_n != null) @import("qmmf_half.zig").index(w.mode) else null;
        const fhalf = fs and p.bm == 16 and rows_t * ((w.n + bn - 1) / bn) < l.half_below and @import("qmmf_bm48.zig").hasFuseHalf(l.bm48);
        const half = fhalf or ((hm != null or hn != null) and p.bm == 16 and !p.fused and !fs and rows_t * ((w.n + bn - 1) / bn) * p.sk < l.half_below);
        const f = if (k32) l.prompt_k32.?[@backingInt(out)] else if (prompt) l.prompt.?[@backingInt(out)][@intFromBool(p.fused)] else if (use128x32) l.bm128x32.?[modeIndex(w.mode)][@backingInt(out)][if (p.fused or fs) @as(usize, 2) else @intFromBool(p.cluster)] else if (use128) l.bm128.?[modeIndex(w.mode)][@backingInt(out)][if (p.fused or fs) @as(usize, 2) else @intFromBool(p.cluster)] else if (use48) @import("qmmf_bm48.zig").pick(l.bm48.?, hm.?, out, p.cluster, fs) else if (fhalf) @import("qmmf_bm48.zig").pickFuseHalf(l.bm48.?, hm.?, out) else if (half) (if (hm) |i| l.half[i] else l.half_n.?[hn.?])[@backingInt(out)][@intFromBool(p.cluster)] else if (fs) (if (p.bm == 64) set[6] else l.fuse_s[hm.?][@backingInt(out)][@intFromBool(p.bm == 32)]) else if (p.fused) set[6] else set[ti * 2 + @intFromBool(p.cluster)];
        const cols: usize = if (prompt) 128 else if (use128x32 or half) 32 else bn;
        const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(y);
        args.add(if (p.reduce) part else @as(u64, 0));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = if (p.fused or fs) 1 else p.sk },
            .block = .{ .x = if (prompt or use128x32 or use128) 256 else threads, .y = 1, .z = 1 },
            .shared = if (k32) prompt_k32_shared else if (prompt) prompt_shared else if (use128x32) sharedBytes2Cta(w.mode) else if (half) halfShared(w.mode) else sharedBytes(w.mode, @intCast(bm)),
            .cluster = if (p.cluster and !fs) .{ .x = 1, .y = 1, .z = p.sk } else null,
            .pdl = l.pdl and !prompt, // the prompt entries do not wait
        }, s, &args);
        if (p.reduce) {
            const total: usize = m * w.n;
            var r: launch_.Args = .{};
            r.add(part);
            r.add(y);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(p.sk)));
            r.add(w.scale);
            try launch_.launch(l.reduce[@backingInt(out)], .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = l.pdl,
            }, s, &r);
        }
    }
};

/// bf16 [n, k] in the BF16 mode's order [npad/64][k/64][8][4][32][4]: n8 tile, k16 step, lane, b0 then b1 halves.
pub fn packBf16(out: []u16, w: []const u16, n: usize, k: usize) void {
    const npad = (n + 127) / 128 * 128;
    std.debug.assert(out.len == npad * k and w.len == n * k and k % group == 0);
    for (out, 0..) |*o, i| {
        const e = i % 4;
        const lane = (i / 4) % 32;
        const kt = (i / 128) % 4;
        const jj = (i / 512) % 8;
        const tg = i / 4096;
        const row = (tg / (k / group)) * 64 + jj * 8 + lane / 4;
        const col = (tg % (k / group)) * group + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        o.* = if (row < n) w[row * k + col] else 0;
    }
}

test "bf16 packing puts each lane's b0 and b1 pairs where the m16n8k16 B fragment reads them" {
    const gpa = std.testing.allocator;
    const n = 70;
    const k = 128;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(i * 7 + 3);
    const out = try gpa.alloc(u16, 128 * k);
    defer gpa.free(out);
    packBf16(out, w, n, k);
    // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
    const at = (((1 * 8 + 5) * 4 + 2) * 32 + 13) * 4;
    try std.testing.expectEqualSlices(u16, &.{ w[43 * k + 98], w[43 * k + 99], w[43 * k + 106], w[43 * k + 107] }, out[at..][0..4]);
    try std.testing.expectEqual(w[63 * k + 6], out[(((0 * 8 + 7) * 4 + 0) * 32 + 31) * 4]); // row 56 + 7 = 63
    try std.testing.expectEqual(@as(u16, 0), out[(((2 * 8 + 1) * 4 + 0) * 32 + 31) * 4]); // row 64 + 8 + 7: padding
}

test "tile shared bytes, slices and row tiles as the Python host picks them" {
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp8g, 16));
    try std.testing.expectEqual(@as(u32, 33792), sharedBytes(.fp8g, 32));
    try std.testing.expectEqual(@as(u32, 50176), sharedBytes(.fp8g, 64));
    try std.testing.expectEqual(@as(u32, 25088), sharedBytes(.mxfp8, 16));
    try std.testing.expectEqual(@as(u32, 33280), sharedBytes(.mxfp8, 32));
    try std.testing.expectEqual(@as(u32, 49664), sharedBytes(.mxfp8, 64));
    try std.testing.expectEqual(@as(u32, 17408), sharedBytes(.fp4, 16));
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp4, 32));
    try std.testing.expectEqual(@as(u32, 41984), sharedBytes(.fp4, 64));
    try std.testing.expectEqual(@as(u32, 24576), sharedBytes(.fp8, 16)); // no scale tile: 4 x (2048 + 4096)
    try std.testing.expectEqual(@as(u32, 40960), sharedBytes(.bf16, 16)); // 4 x (2048 + 8192)
    try std.testing.expectEqual(@as(u32, 65536), sharedBytes(.bf16, 64));
    try std.testing.expectEqual(@as(u32, 2), splitK(7168, 2560)); // values from qmm.split_k itself
    try std.testing.expectEqual(@as(u32, 8), splitK(2560, 6144));
    try std.testing.expectEqual(@as(u32, 4), splitK(512, 2560));
    try std.testing.expectEqual(@as(u32, 1), splitK(2560, 512));
    try std.testing.expectEqual(@as(u32, 1), splitK(32768, 2560));
    try std.testing.expectEqual(@as(u32, 16), bucket(1));
    try std.testing.expectEqual(@as(u32, 32), bucket(17));
    try std.testing.expectEqual(@as(u32, 64), bucket(300));
    const p = plan(300, 2560, 6144, true);
    try std.testing.expect(p.fused and p.bm == 64 and !p.cluster and !p.reduce);
    const q = plan(3, 2560, 6144, true);
    try std.testing.expect(!q.fused and q.cluster and q.bm == 16 and q.sk == 8);
    const r = plan(3, 2560, 6144, false);
    try std.testing.expect(r.reduce and !r.cluster);
}

test "instance names are qmmf.cu's" {
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.bf16, 64, false, true, true));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp8g, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 64, false, true, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 32, true, false, true));
}

test "large BF16 tiles preserve pinned slices and leave decode and other formats unchanged" {
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 16, 64, 65, 511, 512, 1536, 4218 }) |m| {
        try std.testing.expectEqual(m >= prompt_rows, promptEligible(m, w));
        try std.testing.expectEqual(@as(u32, 1), planFor(m, w, true).sk);
    }
    var other = w;
    other.mode = .fp8;
    try std.testing.expect(!promptEligible(4218, other));
    try std.testing.expectEqual(@as(u32, 98432), prompt_shared);
    const hc_up: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 10240, .k = 320, .npad = 10240 };
    try std.testing.expect(promptEligible(512, hc_up));
    try std.testing.expect(!promptEligible(511, hc_up));
    var narrow_up = hc_up;
    narrow_up.n = 5120;
    narrow_up.npad = 5120;
    try std.testing.expect(!promptEligible(512, narrow_up));
    const out = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    const p = planFor(4218, out, true);
    try std.testing.expect(promptEligible(4218, out) and p.fused and p.sk == 4 and !p.reduce and !p.cluster);
}

test "the prompt tile runs only where its blocks fill more than half the SMs" {
    const f: Function = .{ .d = undefined, .handle = @ptrFromInt(1) };
    var lane: Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = undefined, .half = undefined, .prompt = @splat(@splat(f)), .prompt_sms = 48, .clusters = false };
    const hc_down = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 324, .k = 10240, .npad = 384 }, 8);
    const gate_up = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 640, .k = 2560, .npad = 640 }, 4);
    const gdn = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 }, 1);
    // a GB10's 48 SMs: HC down's 3 columns of blocks from 1,025 rows, shared gate/up's 5 from 513, wide ones from 512
    for ([_]struct { w: Weight, m: usize, want: bool }{
        .{ .w = hc_down, .m = 1024, .want = false }, .{ .w = hc_down, .m = 1025, .want = true },
        .{ .w = gate_up, .m = 512, .want = false },  .{ .w = gate_up, .m = 513, .want = true },
        .{ .w = gdn, .m = 512, .want = true },
    }) |c| try std.testing.expectEqual(c.want, lane.usesPrompt(c.m, c.w));
    lane.prompt_sms = 0; // a mocked lane without a device: no floor
    try std.testing.expect(lane.usesPrompt(512, hc_down));
}

test "prompt dispatch changes CTA geometry and output instance without changing slices" {
    const Trace = struct {
        var calls: usize = 0;
        var grid: u32 = 0;
        var block: u32 = 0;
        var shared: u32 = 0;
        var id: usize = 0;
        var sk: i32 = 0;
        fn run(f: abi.Function, gx: c_uint, _: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            grid = gx;
            block = bx;
            shared = sm;
            id = @intFromPtr(f);
            sk = @as(*const i32, @ptrCast(@alignCast(args.?[9].?))).*;
            return if (gz == 1) abi.success else 1;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.run;
    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const fast: Function = .{ .d = &d, .handle = @ptrFromInt(20) };
    const fused: Function = .{ .d = &d, .handle = @ptrFromInt(21) };
    const wide: Function = .{ .d = &d, .handle = @ptrFromInt(23) };
    const k32: Function = .{ .d = &d, .handle = @ptrFromInt(30) };
    const k32_wide: Function = .{ .d = &d, .handle = @ptrFromInt(31) };
    var lane: Lane = .{
        .mod = undefined,
        .fns = @splat(@splat(base)),
        .f32_fns = @splat(@splat(base)),
        .reduce = @splat(base),
        .half = @splat(@splat(@splat(base))),
        .half_below = 0,
        .prompt = .{ .{ fast, fused }, .{ fast, wide } },
        .prompt_k32 = .{ k32, k32_wide },
        .clusters = false,
    };
    const s: Stream = .{ .d = &d, .handle = null };
    var w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 65, 511, 512, 4218 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0, w.k, m, w, 0, 0);
        const fast_path = m >= prompt_rows;
        const bm: usize = if (fast_path) 128 else bucket(m);
        const cols: usize = if (fast_path) 128 else 64;
        try std.testing.expectEqual(@as(usize, 1), Trace.calls);
        try std.testing.expectEqual(@as(usize, if (fast_path) 30 else 10), Trace.id);
        try std.testing.expectEqual(@as(u32, if (fast_path) 256 else 128), Trace.block);
        try std.testing.expectEqual(if (fast_path) prompt_k32_shared else sharedBytes(.bf16, @intCast(bm)), Trace.shared);
        try std.testing.expectEqual((m + bm - 1) / bm * ((w.n + cols - 1) / cols), Trace.grid);
        try std.testing.expectEqual(@as(i32, 1), Trace.sk);
    }
    w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 23), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    for ([_]u32{ 2, 4, 8 }) |sk| {
        w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, sk);
        for ([_]bool{ false, true }) |clusters| for ([_]Out{ .bf16, .f32 }) |out| for ([_]usize{ 512, 1536, 4218 }) |m| {
            lane.clusters = clusters;
            Trace.calls = 0;
            try lane.matmulOut(s, 0, w.k, m, w, 0, out, 0);
            try std.testing.expectEqual(@as(usize, 1), Trace.calls);
            try std.testing.expectEqual(@as(usize, if (out == .f32) 23 else 21), Trace.id);
            try std.testing.expectEqual(prompt_shared, Trace.shared);
            try std.testing.expectEqual((m + 127) / 128 * 20, Trace.grid);
            try std.testing.expectEqual(@as(i32, @intCast(sk)), Trace.sk);
        };
    }
    w = try pinned(w, 1);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 31), Trace.id);
    try std.testing.expectEqual(prompt_k32_shared, Trace.shared);
    lane.prompt_k32 = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 20), Trace.id);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    w = try pinned(w, 4);
    lane.prompt = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 10), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
}

test "a dependent lane launches its decode tile and reduce dependent, its prompt tile plain" {
    const Seen = struct {
        var plain: usize = 0;
        var dependent: usize = 0;
        fn run(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn ex(c: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| if (at.id == .programmatic_stream_serialization and at.value.int == 1) {
                dependent += 1;
                return abi.success;
            };
            plain += 1;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Seen.run;
    d.api.cuLaunchKernelEx = Seen.ex;
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    var lane: Lane = .{ .mod = undefined, .fns = @splat(@splat(f)), .f32_fns = @splat(@splat(f)), .reduce = @splat(f), .half = @splat(@splat(@splat(f))), .half_below = 0, .prompt = .{ .{ f, f }, .{ f, f } }, .prompt_k32 = .{ f, f }, .clusters = false, .pdl = true };
    const s: Stream = .{ .d = &d, .handle = null };
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, 4);
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000); // a decode row: the 16-row tile's 4 slices, then their reduce
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 0), Seen.plain);
    try lane.matmulOut(s, 0, w.k, 4218, w, 0, .bf16, 0x1000); // the prompt tile does not wait: plain
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 1), Seen.plain);
    lane.pdl = false;
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000);
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 3), Seen.plain);
}

test "a cut weight pinned to the whole weight's K slices plans as the whole one at every row count" {
    const whole: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 };
    var cut = whole;
    cut.n = 8240;
    cut.npad = 8320;
    try std.testing.expectEqual(@as(u32, 1), splitK(whole.n, whole.k));
    try std.testing.expectEqual(@as(u32, 2), splitK(cut.n, cut.k)); // unpinned, the half would sum two slices
    const kept = try pinned(cut, splitK(whole.n, whole.k));
    for ([_]usize{ 1, 16, 64, 1536 }) |m| for ([_]bool{ false, true }) |cl| {
        try std.testing.expectEqual(plan(m, whole.n, whole.k, cl), planFor(m, kept, cl));
        try std.testing.expectEqual(plan(m, cut.n, cut.k, cl), planFor(m, cut, cl));
    };
    try std.testing.expect(planFor(1536, cut, false).sk != planFor(1536, kept, false).sk);
    try std.testing.expectEqual(splitK(whole.n, whole.k), slices(kept)); // what the BF16 prompt tile folds, too
    try std.testing.expectEqual(splitK(cut.n, cut.k), slices(cut));
    try std.testing.expectEqual(@as(u32, 4), (try pinned(cut, 4)).sk); // 40 groups: 10 a slice
    for ([_]u32{ 0, 3, 8, 16 }) |bad| try std.testing.expectError(error.BadSplit, pinned(cut, bad)); // 8: 5 a slice
}

test "plain .fp4 decode uses direct qmmf FP4 cluster+PDL kernel with zero rht4 overhead" {
    const Seen = struct {
        var id: usize = 0;
        var cluster_z: u32 = 0;
        var pdl: bool = false;
        var smem: u32 = 0;
        var calls: usize = 0;
        fn ex(c: *const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            id = @intFromPtr(f.?);
            smem = c.shared_bytes;
            cluster_z = 0;
            pdl = false;
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| {
                if (at.id == .cluster_dimension) cluster_z = at.value.cluster_dim.z;
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl = true;
            };
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernelEx = Seen.ex;
    var l: Lane = .{
        .mod = undefined,
        .fns = undefined,
        .f32_fns = undefined,
        .reduce = undefined,
        .half = undefined,
        .half_below = 0,
        .clusters = true,
        .pdl = true,
    };
    for (&l.fns, 0..) |*set, mi| for (set, 0..) |*f, i| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(100 + mi * 10 + i) };
    };
    for (&l.f32_fns, 0..) |*set, mi| for (set, 0..) |*f, i| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(200 + mi * 10 + i) };
    };
    const s: Stream = .{ .d = &d, .handle = null };
    // out_proj (2048x4096): splitK = 8 -> B=1 decode takes fp4 BM=16 cluster kernel (index 1) + PDL, 1 launch total.
    const w: Weight = .{ .mode = .fp4, .codes = 0x1000, .scales = 0x2000, .scale = 0.002, .n = 2048, .k = 4096, .npad = 2048 };
    try l.matmul(s, 0x3000, 4096, 1, w, 0x4000, 0);
    try std.testing.expectEqual(@as(usize, 1), Seen.calls);
    try std.testing.expectEqual(@as(usize, 101), Seen.id); // modeIndex(.fp4)=0, ti=0 (bm=16), cluster=1
    try std.testing.expectEqual(splitK(w.n, w.k), Seen.cluster_z);
    try std.testing.expectEqual(@as(u32, 8), Seen.cluster_z);
    try std.testing.expect(Seen.pdl);
    try std.testing.expectEqual(sharedBytes(.fp4, 16), Seen.smem);
}

test "V16.4 BM=128 symbols, SMEM, default-OFF invariance, and 65..128 weight-reuse dispatch" {
    const t = std.testing;
    try t.expect(!bm128EnabledFor(null));
    try t.expect(!bm128EnabledFor("0"));
    try t.expect(!bm128EnabledFor("false"));
    try t.expect(bm128EnabledFor("1"));
    try t.expect(bm128EnabledFor("true"));
    try t.expect(bm128EnabledFor("ON"));

    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi128ELi64ELi2ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", bm128Symbol(.mxfp8, false, false, false));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi128ELi64ELi2ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", bm128Symbol(.mxfp8, true, false, true));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi128ELi64ELi2ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", bm128Symbol(.mxfp8, false, true, false));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi64ELi2ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", bm128Symbol(.bf16, false, true, true));
    try t.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi128ELi64ELi2ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", bm128Symbol(.fp4, true, false, false));

    // Tile<MODE, 128, 64, 2, 4, 4>::SMEM = 4 * align128(16384 + W + S)
    try t.expectEqual(@as(u32, 74752), sharedBytes(.fp4, 128));
    try t.expectEqual(@as(u32, 81920), sharedBytes(.fp8, 128));
    try t.expectEqual(@as(u32, 82432), sharedBytes(.mxfp8, 128));
    try t.expectEqual(@as(u32, 82944), sharedBytes(.fp8g, 128));
    try t.expectEqual(@as(u32, 98304), sharedBytes(.bf16, 128));

    const Trace = struct {
        var calls: usize = 0;
        var id: usize = 0;
        var gx: u32 = 0;
        var gz: u32 = 0;
        var bx: u32 = 0;
        var smem: u32 = 0;
        var cluster_z: u32 = 0;
        fn plain(f: abi.Function, grid_x: c_uint, _: c_uint, grid_z: c_uint, blk_x: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            id = @intFromPtr(f.?);
            gx = grid_x;
            gz = grid_z;
            bx = blk_x;
            smem = sm;
            cluster_z = 0;
            return abi.success;
        }
        fn ex(c: *const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            id = @intFromPtr(f.?);
            gx = c.grid_x;
            gz = c.grid_z;
            bx = c.block_x;
            smem = c.shared_bytes;
            cluster_z = 0;
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| {
                if (at.id == .cluster_dimension) cluster_z = at.value.cluster_dim.z;
            };
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.plain;
    d.api.cuLaunchKernelEx = Trace.ex;
    var lane: Lane = .{
        .mod = undefined,
        .fns = undefined,
        .f32_fns = undefined,
        .reduce = @splat(.{ .d = &d, .handle = @ptrFromInt(900) }),
        .half = @splat(@splat(@splat(.{ .d = &d, .handle = @ptrFromInt(800) }))),
        .half_below = 0,
        .clusters = true,
        .pdl = true,
    };
    for (&lane.fns, 0..) |*set, mi| for (set, 0..) |*f, i| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(100 + mi * 10 + i) };
    };
    for (&lane.f32_fns, 0..) |*set, mi| for (set, 0..) |*f, i| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(200 + mi * 10 + i) };
    };
    var bm128_set: Bm128Set = undefined;
    for (&bm128_set, 0..) |*mset, mi| for (mset, 0..) |*oset, oi| for (oset, 0..) |*f, ci| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(5000 + mi * 100 + oi * 10 + ci) };
    };
    const s: Stream = .{ .d = &d, .handle = null };
    // MXFP8 hc_up (8192x256, SK=1) and MXFP8 out_proj (2048x4096, SK=8)
    const hc_up: Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 8192, .k = 256, .npad = 8192 };
    const out_proj: Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 2048, .k = 4096, .npad = 2048 };

    // Default OFF (bm128 == null): M=86 stays on BM=64 (rows_t=2, block=128).
    Trace.calls = 0;
    try lane.matmul(s, 0x1000, hc_up.k, 86, hc_up, 0x2000, 0);
    try t.expectEqual(@as(usize, 1), Trace.calls);
    try t.expectEqual(@as(usize, 124), Trace.id); // modeIndex(.mxfp8)=2, ti=2 (bm=64), plain=0
    try t.expectEqual(@as(u32, 2 * 128), Trace.gx);
    try t.expectEqual(@as(u32, 128), Trace.bx);
    try t.expectEqual(sharedBytes(.mxfp8, 64), Trace.smem);

    // Opt-in ON (bm128 != null): M <= 64 stays strictly on BM=16/32/64 (block=128, zero C1/C4/C8 change).
    lane.bm128 = bm128_set;
    for ([_]usize{ 1, 16, 32, 64 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0x1000, hc_up.k, m, hc_up, 0x2000, 0);
        try t.expectEqual(@as(u32, 128), Trace.bx);
        try t.expect(Trace.id < 5000);
    }

    // M in [65, 128]: single row tile (rows_t=1 -> 2x weight reuse), block=256, SMEM=82432.
    for ([_]usize{ 65, 86, 91, 127, 128 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0x1000, hc_up.k, m, hc_up, 0x2000, 0);
        try t.expectEqual(@as(usize, 1), Trace.calls);
        try t.expectEqual(@as(usize, 5200), Trace.id); // mode=2 (mxfp8), out=0 (bf16), ci=0 (plain)
        try t.expectEqual(@as(u32, 128), Trace.gx); // 1 * (8192 / 64)
        try t.expectEqual(@as(u32, 256), Trace.bx);
        try t.expectEqual(sharedBytes(.mxfp8, 128), Trace.smem);
    }

    // Clustered SK>1 (out_proj, M=91, F32): routes to ci=1 (cluster), cluster_z=8, block=256.
    Trace.calls = 0;
    try lane.matmulF32(s, 0x1000, out_proj.k, 91, out_proj, 0x2000, 0);
    try t.expectEqual(@as(usize, 1), Trace.calls);
    try t.expectEqual(@as(usize, 5211), Trace.id); // mode=2, out=1 (f32), ci=1 (cluster)
    try t.expectEqual(@as(u32, 32), Trace.gx); // 1 * (2048 / 64)
    try t.expectEqual(@as(u32, 8), Trace.gz);
    try t.expectEqual(@as(u32, 8), Trace.cluster_z);
    try t.expectEqual(@as(u32, 256), Trace.bx);

    // Fused (m >= 256 or fuse_split_n): routes to ci=2 (fused), gz=1, cluster_z=0, block=256.
    lane.fuse_split_n = 1;
    Trace.calls = 0;
    try lane.matmul(s, 0x1000, out_proj.k, 91, out_proj, 0x2000, 0);
    try t.expectEqual(@as(usize, 5202), Trace.id); // mode=2, out=0 (bf16), ci=2 (fused)
    try t.expectEqual(@as(u32, 32), Trace.gx);
    try t.expectEqual(@as(u32, 1), Trace.gz);
    try t.expectEqual(@as(u32, 0), Trace.cluster_z);
    try t.expectEqual(@as(u32, 256), Trace.bx);

    // V16.5 QMMF_2CTA (128x32, 2 CTAs/SM): default-OFF invariant, exact SMEM & symbols, 2x grid CTAs for M > 64.
    try t.expect(!qmmf2CtaEnabledFor(null));
    try t.expect(!qmmf2CtaEnabledFor("0"));
    try t.expect(qmmf2CtaEnabledFor("1"));
    try t.expect(qmmf2CtaEnabledFor("true"));
    try t.expectEqual(@as(u32, 70144), sharedBytes2Cta(.fp4));
    try t.expectEqual(@as(u32, 70144), sharedBytes2Cta(.rht4));
    try t.expectEqual(@as(u32, 73728), sharedBytes2Cta(.fp8));
    try t.expectEqual(@as(u32, 74240), sharedBytes2Cta(.mxfp8));
    try t.expectEqual(@as(u32, 74240), sharedBytes2Cta(.fp8g));
    try t.expectEqual(@as(u32, 81920), sharedBytes2Cta(.bf16));
    try t.expectEqualStrings("tf_qmmf_128x32_mxfp8_f_bf16", bm128x32Symbol(.mxfp8, false, true, false));
    try t.expectEqualStrings("tf_qmmf_128x32_bf16_p_f32", bm128x32Symbol(.bf16, false, false, true));

    var bm128x32_set: Bm128Set = undefined;
    for (&bm128x32_set, 0..) |*mset, mi| for (mset, 0..) |*oset, oi| for (oset, 0..) |*f, ci| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(7000 + mi * 100 + oi * 10 + ci) };
    };
    lane.bm128x32 = bm128x32_set;
    // M <= 64 stays strictly off 128x32 (zero C1/C4/C8 impact).
    for ([_]usize{ 1, 16, 32, 64 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0x1000, hc_up.k, m, hc_up, 0x2000, 0);
        try t.expectEqual(@as(u32, 128), Trace.bx);
        try t.expect(Trace.id < 5000);
    }
    // M in [65, 128]: takes 128x32 with 2x grid CTAs (2048/32 = 64 vs 32) and 74240 B SMEM.
    Trace.calls = 0;
    try lane.matmul(s, 0x1000, out_proj.k, 105, out_proj, 0x2000, 0);
    try t.expectEqual(@as(usize, 7202), Trace.id); // mode=2 (mxfp8), out=0 (bf16), ci=2 (fused)
    try t.expectEqual(@as(u32, 64), Trace.gx); // 1 * (2048 / 32) -> eliminates 40% SM wave-2 tail waste
    try t.expectEqual(@as(u32, 1), Trace.gz);
    try t.expectEqual(@as(u32, 256), Trace.bx);
    try t.expectEqual(sharedBytes2Cta(.mxfp8), Trace.smem);
}
test { _ = @import("qmmf_many.zig"); _ = @import("qmmf_rht4.zig"); }
