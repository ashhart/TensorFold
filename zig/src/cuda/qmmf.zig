//! The lane matmul (qmmf.cu) for FP4, FP8, MXFP8, FP8G and BF16 weights, with its kernel, tile and slices.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const abi = @import("abi.zig");
pub const exact_tile = @import("qmmf_wide.zig");
pub const sk1 = @import("qmmf_sk1.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
pub const group = 64; // inputs a kernel stage reads
pub const fused_rows = 256; // rows from which a projection's K slices meet in one block (linear.py FUSED_ROWS)
const bn = 64;
const threads = 128; // WM 1 x WN 4 warps

/// The packed formats (qmmf.cu Mode): FP4 with e4m3 scales a 16, e4m3 with one scale or fp32 a 64, and bf16.
pub const Mode = enum(u3) { fp4 = 0, fp8 = 1, mxfp8 = 2, fp8g = 3, bf16 = 4 };

const modes = [_]Mode{ .fp4, .fp8, .mxfp8, .fp8g, .bf16 };

fn modeIndex(mode: Mode) usize {
    return std.mem.indexOfScalar(Mode, &modes, mode).?;
}

/// The dynamic shared bytes of a BM-row tile (qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM).
pub fn sharedBytes(mode: Mode, bm: u32) u32 {
    const w: u32 = switch (mode) {
        .fp4 => bn * group / 2,
        .fp8, .mxfp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g) bn * 4 else if (mode == .mxfp8) bn * 2 else 0;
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

/// A packed projection on the device: codes or words, scale tiles, the tensor scale, its shape, its input scale (act).
pub const Weight = struct { mode: Mode, codes: u64, scales: u64, scale: f32 = 1.0, n: u32, k: u32, npad: u32, act: f32 = 0, sk: u32 = 0 };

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

/// qmmf.cu's instance names, per mode: row tiles 16, 32, 64 (each plain, then with a cluster), then the fused kernel.
pub fn symbol(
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
    const w: u32 = if (mode == .bf16) 32 * group * 2 else if (mode == .fp4) 32 * group / 2 else 32 * group;
    const s: u32 = if (mode == .mxfp8) 32 * 2 else if (mode == .fp4 or mode == .fp8g) 32 * 4 else 0;
    const stage = (16 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 1 * 1 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// MXFP8/BF16 decode calls take half tiles below this many 64-column blocks (TF_QMMF_HALF_BELOW; 0 never): same sums.
pub const half_below_default: usize = 96;
/// High-SM (>= 96 SMs) default half-tile threshold and BF16 16-column quarter-tile threshold.
pub const half_below_wide: usize = 200;
pub const quarter_below_default: usize = 128;

fn halfBelow(sms: usize) !usize {
    const default = if (sms >= 96) half_below_wide else half_below_default;
    return @import("sys").environment.read(usize, "TF_QMMF_HALF_BELOW", default);
}

pub fn halfModeIndex(mode: Mode) ?usize {
    return switch (mode) {
        .mxfp8 => 0,
        .bf16 => 1,
        else => null,
    };
}

pub const reduce_symbols = [_][:0]const u8{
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

const quant = @import("qmmf_quant.zig");
pub fn promptSymbol(comptime out: Out, comptime fused: bool) [:0]const u8 {
    return quant.promptSymbol(.bf16, out, fused);
}

/// Large FP4, MXFP8 and BF16 grids use 128x128 prompt tiles; packed rows align to 128 columns.
pub fn promptEligible(m: usize, w: Weight) bool {
    return m >= prompt_rows and (w.mode == .bf16 or w.mode == .mxfp8 or w.mode == .fp4) and w.n >= 128 and
        (w.k >= 512 or (w.n == 10240 and w.k == 320)) and w.npad % 128 == 0;
}

const narrow8_bm64_shared: u32 = 3 * 9216;
const narrow48_wk4_shared: u32 = 65536;
const narrow48_wk2_shared: u32 = 32768;
const prompt_k64_smtot_shared: u32 = 81920;

pub const Lane = struct {
    mod: Module,
    fns: [modes.len][7]Function, // per mode: lane16, lane16c, lane32, lane32c, lane64, lane64c, fused
    f32_fns: [modes.len][7]Function,
    reduce: [2]Function, // by Out
    reduce_cols: ?Function = null, // tf_qmmf_reduce_cols (load() sets it): matmulCols' reduce into strided rows
    half: [2][2][2]Function, // by halfModeIndex, Out, then plain / cluster
    half_n: ?@import("qmmf_half.zig").Set = null, // TF_QMMF_HALF_BN: FP4, FP8 and FP8G half tiles too
    fp4_wide: ?@import("qmmf_wide.zig").Set = null,
    half_below: usize = half_below_default,
    quarter: [2][2]Function = undefined, // BF16 16-col quarter tiles: Out, then plain / cluster
    quarter_below: usize = 0, // 0: off; >0: 16-col BF16 tiles when 32-col blocks < quarter_below
    shared_down: [4]Function = undefined,
    shared_down_fp4: [4]Function = undefined,
    /// Output columns from which this lane fuses a split-K cluster call; 0 keeps its original schedule.
    fuse_split_n: usize = 0,
    fuse_s: [2][2][2]Function = undefined, // by halfModeIndex, Out, row tile 16 then 32: the fused form at decode rows
    fuse_s_fp4: quant.FuseFp4 = undefined,
    many: [6]Function = undefined,
    prompt: ?[2][2]Function = null, // BF16: Out, then plain / fused; loadPrompt() fills it on sm_12x
    prompt_quant: ?quant.PromptSet = null,
    prompt_k32: ?[2]Function = null, // Out; unsplit BF16 prompt calls, loadPrompt() fills it on sm_12x
    prompt_sms: usize = 0, // the device's SMs: the tile runs when its blocks fill more than half of them
    bf16_narrow8: ?Function = null, // BF16 N<=8 split-K FP32 narrow tail GEMM (sm_80+)
    bf16_narrow48_wk4: ?Function = null, // BF16 N<=48 SK=4 fused narrow tail GEMM (sm_80+)
    bf16_narrow48_wk2: ?Function = null, // BF16 N<=48 SK=2 fused narrow tail GEMM (sm_80+)
    bf16_prompt_k64: ?Function = null, // BF16 64x128 BK=64 fused prompt tile GEMM (sm_80+)
    clusters: bool, // sm_90 on: slices meet in a cluster's shared memory
    pdl: bool = false, // decode launches dependent (qmmf_kernel waits after its weight loads); weights fixed after load

    pub fn selectImage(capability_major: u32, use_vtc: bool, base: []const u8, vtc: []const u8) []const u8 {
        return @import("volta_fp16.zig").pick(base, vtc, capability_major == 7 and use_vtc);
    }

    pub fn load(d: *const Driver, capability_major: u32) !Lane {
        if (!kernels.available) return error.BuiltWithoutKernels;
        const volta_fp16 = @import("volta_fp16.zig");
        const use_vtc = capability_major == 7 and try volta_fp16.active(d);
        if (use_vtc and kernels.qmmf_vtc.len > 0) std.log.info("flashnext: Volta sm_70 FP16 Tensor Core (mma.m8n8k4) path active (TF_CUDA_VOLTA_FP16=1)", .{});
        return loadImage(d, capability_major, selectImage(capability_major, use_vtc, kernels.qmmf, kernels.qmmf_vtc));
    }

    pub fn loadImage(d: *const Driver, capability_major: u32, image: []const u8) !Lane {
        if (!kernels.available or image.len == 0) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, image);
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
        l.reduce_cols = try mod.function("tf_qmmf_reduce_cols");
        inline for (.{ Mode.mxfp8, Mode.bf16 }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ false, true }, 0..) |cl, ci| {
            const f = try mod.function(halfSymbol(mode, cl, wide));
            try f.allowDynamicShared(halfShared(mode));
            l.half[mi][oi][ci] = f;
        };
        l.quarter = try @import("qmmf_quarter.zig").load(mod);
        for (@import("qmmf_shared.zig").symbols, &l.shared_down) |name, *f| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(sharedBytes(.bf16, 64));
        }
        for (@import("qmmf_shared.zig").fp4_symbols, &l.shared_down_fp4) |name, *f| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(sharedBytes(.fp4, 64));
        }
        inline for (.{ Mode.mxfp8, Mode.bf16 }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ 16, 32 }, 0..) |bm, bi| {
            const f = try mod.function(symbol(mode, bm, false, true, wide));
            try f.allowDynamicShared(sharedBytes(mode, bm));
            l.fuse_s[mi][oi][bi] = f;
        };
        l.fuse_s_fp4 = try quant.loadFuseFp4(mod);
        inline for (@import("qmmf_many.zig").symbols, 0..) |name, i| {
            l.many[i] = try mod.function(name);
            try l.many[i].allowDynamicShared(sharedBytes(.fp4, row_tiles[i / 2]));
        }
        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        const sm_count: usize = @intCast(@max(sms, 1));
        l.half_below = try halfBelow(sm_count);
        if (sm_count >= 96 and l.half_below != 0) l.quarter_below = quarter_below_default;
        if (capability_major >= 8) {
            l.bf16_narrow8 = try mod.function("tf_qmmf_bf16_narrow8_bm64");
            const w4 = try mod.function("tf_qmmf_bf16_narrow48_wk4");
            try w4.allowDynamicShared(narrow48_wk4_shared);
            l.bf16_narrow48_wk4 = w4;
            l.bf16_narrow48_wk2 = try mod.function("tf_qmmf_bf16_narrow48_wk2");
            const pk = try mod.function("tf_qmmf_bf16_prompt_k64_smtot");
            try pk.allowDynamicShared(prompt_k64_smtot_shared);
            try pk.setAttribute(.preferred_shared_memory_carveout, 100);
            l.bf16_prompt_k64 = pk;
        }
        try @import("qmmf_half.zig").applyFor(&l, d, capability_major);
        try @import("qmmf_wide.zig").apply(&l, d);
        return l;
    }

    /// The BF16 prompt tile on the current device if it is sm_12x; only families that timed their shapes call this.
    pub const loadPrompt = @import("qmmf_prompt.zig").loadPrompt;

    pub fn unload(l: *Lane) void {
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
    pub const usesPrompt = @import("qmmf_prompt.zig").usesPrompt;

    /// matmul() writing y as `out` says: bf16, or fp32.
    pub fn matmulOut(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64) !void {
        const p = planFor(m, w, l.clusters);
        if (p.reduce and part == 0) return error.MissingLanePart;
        try l.tile(s, x, ldx, m, w, y, out, part, p);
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

    /// Strided-column matmulOut(.bf16); false if non-reducing/prompt; reduce_cols uses pdl=false (stream-ordered).
    pub fn matmulCols(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, ldy: usize, part: u64) !bool {
        if (m == 0 or w.n == 0) return false;
        const p = planFor(m, w, l.clusters);
        if (!p.reduce or l.usesPrompt(m, w)) return false;
        const f = l.reduce_cols orelse return error.MissingReduceCols;
        if (ldy < w.n) return error.InvalidLdy;
        if (part == 0) return error.MissingLanePart;
        try l.tile(s, x, ldx, m, w, y, .bf16, part, p);
        var r: launch_.Args = .{};
        r.add(part);
        r.add(y);
        r.add(@as(i32, @intCast(m)));
        r.add(@as(i32, @intCast(w.n)));
        r.add(@as(i32, @intCast(p.sk)));
        r.add(w.scale);
        r.add(@as(i64, @intCast(ldy)));
        // tf_qmmf_reduce_cols has no griddepcontrol.wait: stream-ordered after tile (pdl=false breaks PDL chains).
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast((w.n + 255) / 256), .y = @intCast(@min(m, 65535)), .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .pdl = false,
        }, s, &r);
        return true;
    }

    /// matmulOut(.f32) leaving K slices in `part` for a reducing consumer (returns sk); otherwise writes y, returns 1.
    pub fn matmulSlices(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !u32 {
        const p = planFor(m, w, l.clusters);
        if (!p.reduce or w.scale != 1.0) {
            try l.matmulOut(s, x, ldx, m, w, y, .f32, part);
            return 1;
        }
        if (part == 0) return error.MissingLanePart;
        try l.tile(s, x, ldx, m, w, y, .f32, part, p);
        return p.sk;
    }

    /// matmulSlices leaving K slices in `part` also for fused narrow weights so a consumer sums them in slice order.
    pub fn matmulSlicesSpread(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !u32 {
        const p = planFor(m, w, l.clusters);
        if (!p.fused or w.scale != 1.0 or part == 0 or l.usesPrompt(m, w)) return l.matmulSlices(s, x, ldx, m, w, y, part);
        try l.tile(s, x, ldx, m, w, y, .f32, part, .{ .bm = 64, .sk = p.sk, .fused = false, .cluster = false, .reduce = true });
        return p.sk;
    }

    /// The plan's tile launch: rows into y, or (a reducing plan) each K slice's sums into part.
    fn tile(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64, p: Plan) !void {
        const prompt = l.usesPrompt(m, w);
        const ldx_eff: usize = if (m == 1) w.k else ldx;
        if (w.mode == .bf16 and !p.cluster and w.k % group == 0 and (w.k / group) % p.sk == 0 and x % 16 == 0 and ldx_eff % 8 == 0) {
            if (w.n > 0 and w.n <= 8 and w.npad >= 64 and out == .f32 and !p.fused and p.bm == 64 and ((!p.reduce and p.sk == 1) or (p.reduce and part != 0))) if (l.bf16_narrow8) |fn8| {
                var a: launch_.Args = .{};
                a.add(x);
                a.add(w.codes);
                a.add(w.scale);
                a.add(y);
                a.add(if (p.reduce) part else @as(u64, 0));
                inline for (.{ m, w.n, w.k, p.sk, ldx_eff, @as(usize, 0) }) |v| a.add(@as(i32, @intCast(v)));
                return launch_.launch(fn8, .{ .grid = .{ .x = @intCast((m + 63) / 64), .y = 1, .z = p.sk }, .block = .{ .x = 128, .y = 1, .z = 1 }, .shared = narrow8_bm64_shared, .pdl = false }, s, &a);
            };
            if (w.n > 8 and w.n <= 48 and w.npad >= 64 and out == .bf16 and p.fused and (p.sk == 4 or p.sk == 2)) {
                const use_wk4 = p.sk == 4;
                if (if (use_wk4) l.bf16_narrow48_wk4 else l.bf16_narrow48_wk2) |fn48| {
                    var a: launch_.Args = .{};
                    a.add(x);
                    a.add(w.codes);
                    a.add(w.scale);
                    a.add(y);
                    inline for (.{ m, w.n, w.k, p.sk, ldx_eff, @as(usize, 0) }) |v| a.add(@as(i32, @intCast(v)));
                    return launch_.launch(fn48, .{ .grid = .{ .x = @intCast((m + 15) / 16), .y = 1, .z = 1 }, .block = .{ .x = if (use_wk4) 384 else 192, .y = 1, .z = 1 }, .shared = if (use_wk4) narrow48_wk4_shared else narrow48_wk2_shared, .pdl = false }, s, &a);
                }
            }
            const unfuse_small = l.clusters and l.half_below != 0 and l.quarter_below != 0 and p.sk <= 8 and ((m + p.bm - 1) / p.bm) * ((w.n + bn - 1) / bn) <= 128;
            if (!unfuse_small and m >= 64 and w.n >= 128 and w.k > 0 and w.npad % 128 == 0 and out == .bf16 and p.fused and !prompt) if (l.bf16_prompt_k64) |fpk| {
                const rt = (m + 63) / 64;
                const ct = (w.n + 127) / 128;
                if (rt * ct <= 65535) {
                    const row_tile_bytes = 64 * w.k * 2;
                    const bnd = @max(1, @min(rt, (12 << 20) / row_tile_bytes));
                    var a: launch_.Args = .{};
                    a.add(x);
                    a.add(w.codes);
                    a.add(w.scale);
                    a.add(y);
                    a.add(@as(u64, 0));
                    inline for (.{ m, w.n, w.k, p.sk, ldx_eff, bnd, @as(usize, 0) }) |v| a.add(@as(i32, @intCast(v)));
                    return launch_.launch(fpk, .{ .grid = .{ .x = @intCast(rt * ct), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .shared = prompt_k64_smtot_shared, .pdl = false }, s, &a);
                }
            };
        }
        const fp4_wide = try @import("qmmf_wide.zig").checked(l, x, ldx, m, w, y, out, part);
        const set = (if (out == .f32) l.f32_fns else l.fns)[modeIndex(w.mode)];
        const ti: usize = if (p.bm == 16) 0 else if (p.bm == 32) 1 else 2;
        const k32 = prompt and w.mode == .bf16 and p.sk == 1 and l.prompt_k32 != null;
        const bm: usize = if (prompt) 128 else p.bm;
        const rows_t = (m + bm - 1) / bm;
        const hm = halfModeIndex(w.mode);
        // fuse_split_n: a cluster call this wide on the fused form (row tile 64: the fused instance), one block a tile
        const fs = fp4_wide == null and l.fuse_split_n != 0 and p.cluster and w.n >= l.fuse_split_n and (hm != null or w.mode == .fp4);
        const base_blocks = rows_t * ((w.n + bn - 1) / bn);
        const unfuse = fp4_wide == null and l.clusters and l.half_below != 0 and l.quarter_below != 0 and p.fused and !prompt and p.sk <= 8 and base_blocks <= 128;
        const use_fused = (p.fused or fs) and !unfuse;
        const use_cluster = (p.cluster and !fs) or unfuse;
        const hn = if (l.half_n != null) @import("qmmf_half.zig").index(w.mode) else null;
        const quarter = fp4_wide == null and w.mode == .bf16 and p.bm == 16 and !use_fused and l.half_below != 0 and l.quarter_below != 0 and l.quarter_below <= l.half_below and rows_t * ((w.n + 31) / 32) * p.sk < l.quarter_below;
        const half = fp4_wide == null and !quarter and (hm != null or hn != null) and p.bm == 16 and !use_fused and base_blocks * p.sk < l.half_below;
        const f = if (fp4_wide) |wide| wide else if (k32) l.prompt_k32.?[@backingInt(out)] else if (prompt) (if (w.mode == .bf16) l.prompt.?[@backingInt(out)][@intFromBool(p.fused)] else l.prompt_quant.?[@intFromBool(w.mode == .mxfp8)][@backingInt(out)][@intFromBool(p.fused)]) else if (quarter) l.quarter[@backingInt(out)][@intFromBool(use_cluster)] else if (half) (if (hm) |i| l.half[i] else l.half_n.?[hn.?])[@backingInt(out)][@intFromBool(use_cluster)] else if (fs) (if (p.bm == 64) set[6] else if (hm) |i| l.fuse_s[i][@backingInt(out)][@intFromBool(p.bm == 32)] else l.fuse_s_fp4[@backingInt(out)][@intFromBool(p.bm == 32)]) else if (use_fused) set[6] else set[ti * 2 + @intFromBool(use_cluster)];
        const cols: usize = if (fp4_wide != null or prompt) 128 else if (quarter) 16 else if (half) 32 else bn;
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
            .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = if (use_fused) 1 else p.sk },
            .block = .{ .x = if (prompt) 256 else if (quarter) @import("qmmf_quarter.zig").threads else threads, .y = 1, .z = 1 },
            .shared = if (fp4_wide != null) @import("qmmf_wide.zig").shared else if (k32) prompt_k32_shared else if (prompt) quant.promptShared(w.mode) else if (quarter) @import("qmmf_quarter.zig").shared else if (half) halfShared(w.mode) else sharedBytes(w.mode, p.bm),
            .cluster = if (use_cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
            .pdl = l.pdl and !prompt, // the prompt entries do not wait
        }, s, &args);
    }
};

/// bf16 [n, k] into out, never overlapping w, in BF16 order [npad/64][k/64][8][4][32][4]: n8 tile, k16, lane, b0/b1.
pub fn packBf16(out: []u16, w: []const u16, n: usize, k: usize) void {
    const want = out.len / (4096 * pack_grain);
    const workers = if (want <= 1 or @import("builtin").single_threaded) 1 else @min(want, std.Thread.getCpuCount() catch 1);
    packBf16Workers(out, w, n, k, workers);
}
const pack_workers = 32;
const pack_grain = 32; // tiles a worker takes at least: 256 KiB of output, so small tensors stay on the caller
// each 64-row x 64-input tile is a disjoint 4096-word span of out, so workers own contiguous tile ranges
fn packBf16Workers(out: []u16, w: []const u16, n: usize, k: usize, max_threads: usize) void {
    const npad = (n + 127) / 128 * 128;
    std.debug.assert(out.len == npad * k and w.len == n * k and k % group == 0);
    if (out.len == 0) return;
    const out_lo = @intFromPtr(out.ptr);
    const out_hi = out_lo + out.len * @sizeOf(u16);
    const w_lo = @intFromPtr(w.ptr);
    const w_hi = w_lo + w.len * @sizeOf(u16);
    std.debug.assert(w.len == 0 or out_hi <= w_lo or w_hi <= out_lo);
    const workers = @min(std.math.clamp(max_threads, 1, pack_workers), out.len / 4096);
    var pool: [pack_workers]?std.Thread = @splat(null);
    for (1..workers) |i| {
        if (@import("builtin").single_threaded) break;
        pool[i] = std.Thread.spawn(.{ .stack_size = 1 << 20 }, packBf16Part, .{ out, w, n, k, workers, i }) catch null;
    }
    packBf16Part(out, w, n, k, workers, 0);
    for (1..workers) |i| {
        if (pool[i]) |t| t.join() else packBf16Part(out, w, n, k, workers, i);
    }
}
// end of worker idx's tiles; split as total * (idx + 1) / workers without the product overflowing
fn tileRangeEnd(total: usize, workers: usize, idx: usize) usize {
    return total / workers * (idx + 1) + total % workers * (idx + 1) / workers;
}
fn packBf16Part(out: []u16, w: []const u16, n: usize, k: usize, workers: usize, idx: usize) void {
    const kg = k / group;
    const tiles = out.len / 4096;
    const from = if (idx == 0) 0 else tileRangeEnd(tiles, workers, idx - 1);
    for (from..tileRangeEnd(tiles, workers, idx)) |tg| {
        const t = tg / kg;
        const col = tg % kg * group;
        const dst = out[tg * 4096 ..][0..4096];
        if (t * 64 >= n) {
            @memset(dst, 0);
            continue;
        }
        var i: usize = 0;
        for (0..8) |jj| for (0..4) |kt| for (0..8) |lr| {
            const row = t * 64 + jj * 8 + lr;
            if (row >= n) {
                @memset(dst[i..][0..16], 0);
                i += 16;
                continue;
            }
            const src = w[row * k + col + kt * 16 ..][0..16];
            for (0..4) |lc| {
                dst[i..][0..4].* = .{ src[2 * lc], src[2 * lc + 1], src[2 * lc + 8], src[2 * lc + 9] };
                i += 4;
            }
        };
    }
}

test "bf16 packing matches the serial oracle across worker counts, and tile ranges cover each total evenly" {
    const expectPack = @import("qmmf_test.zig").expectPackBf16;
    for ([_][2]usize{ .{ 257, 192 }, .{ 65, 4096 } }) |s| for ([_]usize{ 1, 2, 3, 7, 16, 32 }) |workers| {
        try expectPack(s[0], s[1], packBf16Workers, .{workers});
    };
    for ([_]usize{ 1, 2, 3, 7, 31, 32, 33, 1000, std.math.maxInt(usize) }) |total| for (1..pack_workers + 1) |workers| {
        const lo = total / workers;
        const hi = lo + @intFromBool(total % workers != 0);
        var at: usize = 0;
        for (0..workers) |i| {
            const end = tileRangeEnd(total, workers, i);
            try std.testing.expect(end >= at and end - at >= lo and end - at <= hi);
            at = end;
        }
        try std.testing.expectEqual(total, at);
    };
}

test "qmmf lane selection owner picks qmmf_vtc only on capability_major 7 with active sm_70 and payload" {
    const vf = @import("volta_fp16.zig");
    const base = "qmmf";
    const vtc = "qmmf_vtc";
    try std.testing.expectEqualStrings(base, Lane.selectImage(7, vf.enabledFor(7, 0, false), base, vtc));
    try std.testing.expectEqualStrings(vtc, Lane.selectImage(7, vf.enabledFor(7, 0, true), base, vtc));
    try std.testing.expectEqualStrings(base, Lane.selectImage(7, vf.enabledFor(7, 0, true), base, &.{}));
    for ([_]u32{ 8, 9, 12 }) |maj| try std.testing.expectEqualStrings(base, Lane.selectImage(maj, vf.enabledFor(7, 0, true), base, vtc));
    for ([_][2]u32{ .{ 7, 5 }, .{ 8, 0 }, .{ 8, 6 }, .{ 8, 9 }, .{ 12, 0 }, .{ 12, 1 } }) |cc| {
        try std.testing.expectEqualStrings(base, Lane.selectImage(cc[0], vf.enabledFor(cc[0], cc[1], true), base, vtc));
        try std.testing.expect(!try vf.activeFor(cc[0], cc[1]));
    }
}

test {
    _ = @import("qmmf_test.zig");
}
test {
    _ = @import("qmmf_many.zig");
    _ = @import("qmmf_quant.zig");
    _ = @import("qmmf_quarter.zig");
}
