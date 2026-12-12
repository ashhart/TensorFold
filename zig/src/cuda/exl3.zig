//! The EXL3 decode-row linear (exl3/linear.cu's device code): the plan, a layer's tensors, and the two kernels.
const std = @import("std");
const candidate = @import("exl3_candidate.zig");
const platform = @import("sys");
const driver = @import("driver.zig");
const abi = @import("abi.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

const c_stdio = struct {
    const FILE = opaque {};
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fclose(stream: *FILE) c_int;
};

fn loadExternalOr(d: *const Driver, comptime name: []const u8, embedded: []const u8) !Module {
    if (platform.getenv("TF_THOR_FATBIN_DIR")) |dir| {
        if (dir.len > 0) {
            var path_buf: [1024]u8 = undefined;
            if (std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}.fatbin", .{ dir, name }, 0)) |path_z| {
                if (c_stdio.fopen(path_z.ptr, "rb")) |fp| {
                    _ = c_stdio.fclose(fp);
                    return Module.loadExternal(d, name, null);
                }
            } else |_| {}
        }
    }
    if (!kernels.available) return error.BuiltWithoutKernels;
    return Module.load(d, embedded);
}

/// x's and y's element types (linear.cu DType).
pub const DType = enum(i32) { f16 = 0, bf16 = 1, f32 = 2 };

/// The three codebooks (exl3_format.zig's, numbered as the kernel's).
pub const Codebook = enum(u3) { inst3 = 0, mcg = 1, mul1 = 2 };

/// One compiled kernel: 2 * bits halves, a codebook, and the warps one block runs.
pub const Variant = struct { halves: u32, codebook: Codebook, warps: u32 };

/// Every instantiation of exl3_linear.cu: every width (whole bits, the mul1 half steps), 2, 4 and 8 warps.
pub const variants = blk: {
    var vs: [90]Variant = undefined;
    var i: usize = 0;
    const counts = [_]u32{ 4, 8, 2 }; // 2 last: the 4- and 8-warp indices stay as they were
    for (counts) |warps| {
        for ([_]u32{ 2, 1, 0 }) |cbi| {
            const cb: Codebook = @fromBackingInt(@intCast(cbi));
            var halves: u32 = 2;
            while (halves <= 16) : (halves += 2) {
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
            if (cb != .mul1) continue; // the half steps exist only with mul1
            halves = 3;
            while (halves <= 13) : (halves += 2) { // the mul1 half steps, 1.5 to 6.5 bits (format.py's BITS)
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
        }
    }
    break :blk vs;
};

/// The kernel's extern "C" name for an instantiation (linear.cu's TF_EXL3_LINEAR macro).
pub fn symbol(comptime halves: u32, comptime codebook: Codebook, comptime warps: u32) [:0]const u8 {
    return std.fmt.comptimePrint("tf_exl3_linear_{d}_{d}_{d}", .{ halves, @backingInt(codebook), warps });
}

pub const rot_in_symbol = "tf_exl3_rot_in";

const midm_tables = @import("exl3_midm.zig");
pub const Mpg = midm_tables.Mpg;
pub const mpg_variants = midm_tables.mpg_variants;
pub const Wc = midm_tables.Wc;
pub const wc_variants = midm_tables.wc_variants;
pub const wcPick = midm_tables.wcPick;
const wcShared = midm_tables.wcShared;
const mpgIndex = midm_tables.mpgIndex;

pub fn variantIndex(halves: u32, codebook: Codebook, warps: u32) ?usize {
    for (variants, 0..) |v, i| {
        if (v.halves == halves and v.codebook == codebook and v.warps == warps) return i;
    }
    return null;
}

/// From this many 128-column blocks a shape plans one K split, so a view that wide keeps the whole matrix's bits.
pub const wide_blocks = 64;

/// The kernel matmul launches after the rotation: a linear_wc, a mid-M kernel or the linear, by index.
pub const Pick = union(enum) { wc: usize, mpg: usize, linear: usize };

/// matmul's choice for m rows of `w` with explicit plan options (`blocks`, `min_tiles`, `max_wk`); a fixed plan keeps linear.
pub fn pickWithOpts(w: Weight, m: usize, blocks: usize, min_tiles: usize, max_wk: u32, midm: bool, use_wc: bool, min_rows: usize) ?Pick {
    const p = planWithOpts(w, blocks, min_tiles, max_wk);
    const idx = variantIndex(w.halves, w.codebook, p.wk) orelse return null;
    if (!midm or w.sk != 0) return .{ .linear = idx };
    if (use_wc) if (wcPick(w, m, p.sk, p.wk, min_rows)) |wi| return .{ .wc = wi };
    // 17-48 rows: 16-row groups; 49-128: 32-row groups, each group's tiles decoded once (linear.cu's dispatch)
    if (m >= min_rows) if (mpgIndex(w.halves, w.codebook, p.wk, if (m > 48) 2 else 1)) |mi| return .{ .mpg = mi };
    return .{ .linear = idx };
}

/// matmul's choice for m rows of `w` at split-K target `blocks` (null: no kernel for its width); a fixed plan keeps linear.
pub fn pickWith(w: Weight, m: usize, blocks: usize, midm: bool, use_wc: bool, min_rows: usize) ?Pick {
    return pickWithOpts(w, m, blocks, 8, 8, midm, use_wc, min_rows);
}

/// matmul's choice for m rows of `w` (null: no kernel for its width); a family's fixed plan keeps the linear.
pub fn pick(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize) ?Pick {
    return pickWith(w, m, 192, midm, use_wc, min_rows);
}

/// Launch split-K count and warps per CTA returned by `plan`, `planThor`, `planWith`, `planWithOpts`, `planOf`, and `Linear.planFor`.
pub const Plan = struct { sk: u32, wk: u32 };

/// What one shape launches with an explicit warp cap (`max_wk`: 2, 4 or 8) and minimum k-tiles per warp.
pub fn planThor(k: usize, n: usize, blocks: usize, min_tiles: usize, max_wk: u32) Plan {
    const kt = k / 16;
    const nb = n / 128;
    const cap_wk: usize = if (max_wk == 2 or max_wk == 4 or max_wk == 8) max_wk else 8;
    const mt: usize = @max(min_tiles, 1);
    var sk: usize = 1;
    var wk: usize = @min(if (nb >= wide_blocks) @as(usize, 8) else @as(usize, 4), cap_wk);
    if (nb < wide_blocks) {
        while (nb * sk < blocks and sk < 64) sk *= 2;
    }
    while ((wk > 4 or sk > 1) and (kt % (sk * wk) != 0 or kt / (sk * wk) < mt)) {
        if (wk > 4) wk = 4 else if (sk > 1) sk /= 2 else break;
    }
    return .{ .sk = @intCast(sk), .wk = @intCast(wk) };
}

/// What one shape launches, from the shape alone so a row's bits never depend on the row count (linear.py plan).
pub fn plan(k: usize, n: usize, blocks: usize, min_tiles: usize) Plan {
    return planThor(k, n, blocks, min_tiles, 8);
}

/// Words between k tiles and 128-column blocks of one layout: strips [N/128, K/16, 8, W] or stored [K/16, N/16, W].
pub fn strides(k: usize, n: usize, halves: usize, strips: bool) struct { k: usize, nb: usize } {
    const words = halves * 4;
    return if (strips)
        .{ .k = 8 * words, .nb = (k / 16) * 8 * words }
    else
        .{ .k = (n / 16) * words, .nb = 8 * words };
}

/// Repack stored `[K/16, N/16, halves*4]` u32 trellis into coalesced `[N/128, K/16, 8, halves*4]` strips
/// matching `strides(k, n, halves, true)`.
pub fn repackToStrips(dst: []u8, src: []const u8, k: usize, n: usize, halves: usize) void {
    std.debug.assert(k % 16 == 0 and n % 128 == 0 and halves > 0);
    const kt = k / 16;
    const nb = n / 128;
    const block_bytes = 8 * halves * 4 * 4; // 8 N-tiles * (halves * 4) u32 words * 4 bytes/word
    const total = kt * nb * block_bytes;
    std.debug.assert(src.len >= total and dst.len >= total);
    for (0..nb) |b| {
        const dst_strip = b * kt * block_bytes;
        for (0..kt) |t| {
            const src_off = (t * nb + b) * block_bytes;
            const dst_off = dst_strip + t * block_bytes;
            @memcpy(dst[dst_off..][0..block_bytes], src[src_off..][0..block_bytes]);
        }
    }
}

/// One layer's tensors on the device: the trellis words, the Hadamard scales, the optional bias, shape and layout.
pub const Weight = struct {
    trellis: u64, // u32 words, `stride_k` and `stride_nb` apart
    suh: u64, // fp16 [k]
    svh: u64, // fp16 [n]
    bias: u64 = 0, // fp16 [n], 0 when the layer has none
    k: u32,
    n: u32,
    halves: u32, // 2 * bits, odd for the mul1 half steps
    codebook: Codebook,
    stride_k: u64,
    stride_nb: u64,
    sk: u32 = 0, // the K splits and warps a program the family fixed for this shape; 0: plan()'s
    wk: u32 = 0,

    /// Columns [from, from + n) as a view of the stored matrix: whole 128-column blocks, the parent's strides.
    pub fn columns(w: Weight, from: u32, n: u32) !Weight {
        if (from % 128 != 0 or n % 128 != 0 or n == 0 or @as(u64, from) + n > w.n) return error.Exl3Shape;
        var v = w;
        v.n = n;
        v.sk = 0; // a narrower view plans as its own shape
        v.wk = 0;
        v.trellis = w.trellis + @as(u64, from / 128) * w.stride_nb * 4;
        v.svh = w.svh + @as(u64, from) * 2;
        if (w.bias != 0) v.bias = w.bias + @as(u64, from) * 2;
        return v;
    }

    /// `columns` that launches the parent's (sk, wk) as it plans for the whole matrix, so each column keeps its bits.
    pub fn pinnedColumns(w: Weight, from: u32, n: u32) !Weight {
        var v = try w.columns(from, n);
        const p = planOf(w);
        v.sk = p.sk;
        v.wk = p.wk;
        return v;
    }
};

/// A weight's launch with explicit split-K block target, minimum k-tiles/warp, and warp cap (`w.sk != 0` keeps its fixed plan).
pub fn planWithOpts(w: Weight, blocks: usize, min_tiles: usize, max_wk: u32) Plan {
    if (w.sk != 0) return .{ .sk = w.sk, .wk = w.wk };
    return planThor(w.k, w.n, blocks, min_tiles, max_wk);
}

/// A weight's launch for a specific split-K block target (`w.sk != 0` keeps its fixed plan).
pub fn planWith(w: Weight, blocks: usize) Plan {
    return planWithOpts(w, blocks, 8, 8);
}

/// A weight's launch: the family's fixed (sk, wk) when given, else plan()'s; either is the shape's alone.
pub fn planOf(w: Weight) Plan {
    return planWith(w, 192);
}

/// Default split-K target blocks: `TF_EXL3_BLOCKS` if valid positive integer, else 80 (`4 * 20` SMs on Thor `<= 24` SMs), else 192.
pub fn targetBlocksFor(sm_count: c_int, env_override: ?[]const u8) usize {
    if (env_override) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            if (std.fmt.parseInt(usize, trimmed, 10)) |parsed| {
                if (parsed > 0) return parsed;
            } else |_| {}
        }
    }
    if (sm_count > 0 and sm_count <= 24) return 80;
    return 192;
}

/// Default max warps per CTA: `TF_EXL3_MAX_WK` if valid (`2`, `4`, `8`), else 4 on `<= 24`-SM GPUs (Thor 4 CTAs/SM), else 8.
pub fn maxWkFor(sm_count: c_int, env_override: ?[]const u8) u32 {
    if (env_override) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            if (std.fmt.parseInt(u32, trimmed, 10)) |parsed| {
                if (parsed == 2 or parsed == 4 or parsed == 8) return parsed;
            } else |_| {}
        }
    }
    if (sm_count > 0 and sm_count <= 24) return 4;
    return 8;
}

/// Default min k-tiles per warp: `TF_EXL3_MIN_TILES` if valid (`1..16`), else 2 on `<= 24`-SM GPUs (saturates 20 SMs on small-N/K), else 8.
pub fn minTilesFor(sm_count: c_int, env_override: ?[]const u8) usize {
    if (env_override) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            if (std.fmt.parseInt(usize, trimmed, 10)) |parsed| {
                if (parsed >= 1 and parsed <= 16) return parsed;
            } else |_| {}
        }
    }
    if (sm_count > 0 and sm_count <= 24) return 2;
    return 8;
}

fn deviceSmCount(d: *const Driver) c_int {
    var dev: abi.Device = 0;
    var sm_count: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success or
        d.api.cuDeviceGetAttribute(&sm_count, .multiprocessor_count, dev) != abi.success)
    {
        return 0;
    }
    return sm_count;
}

/// Whether the current context's device takes programmatic dependent launches (compute capability 9.0 or newer).
fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

/// The module and its kernels.
pub const Linear = struct {
    mod: Module,
    fns: [variants.len]Function,
    rot_in: Function,
    rot_in_strided: ?Function = null,
    mpg: [mpg_variants.len]Function = undefined,
    group: [2]Function = undefined, // tf_exl3_group_8_2_{4,8}: projection groups of 4-bit mul1 layers
    rot_group: Function = undefined,
    wc: [wc_variants.len]Function = undefined,
    /// Split-K target block count (auto-tuned to 80 on <=24-SM GPUs like Thor; override with TF_EXL3_BLOCKS).
    target_blocks: usize = 192,
    /// Minimum k-tiles per warp (auto-tuned to 2 on <=24-SM GPUs like Thor; override with TF_EXL3_MIN_TILES).
    min_tiles: usize = 8,
    /// Maximum warps per CTA (auto-tuned to 4 on <=24-SM GPUs like Thor; override with TF_EXL3_MAX_WK).
    max_wk: u32 = 8,
    /// 17-128 rows of 4- and 6-bit mul1 layers on linear_wc (false: the mid-M kernels; the same bits either way).
    use_wc: bool = true,
    /// Programmatic dependent launch for the rotations and the decode-row linears (TF_EXL3_PDL=0: plain launches).
    pdl: bool = true,
    /// 17-128 rows on the mid-M kernels where a width has them (false: the linear at every row count, same bits).
    midm: bool = true,
    /// The least rows the mid-M kernels and linear_wc take (the kernel contract: 1, proving their bits at every count).
    min_rows: usize = 17,

    pub fn load(d: *const Driver) !Linear {
        var l: Linear = .{ .mod = try loadExternalOr(d, "exl3_linear", kernels.exl3_linear), .fns = undefined, .rot_in = undefined };
        errdefer l.mod.unload();
        l.rot_in = try l.mod.function(rot_in_symbol);
        l.rot_in_strided = l.mod.function("tf_exl3_rot_in_strided") catch null;
        inline for (0..variants.len) |i| {
            l.fns[i] = try l.mod.function(symbol(variants[i].halves, variants[i].codebook, variants[i].warps));
        }
        inline for (mpg_variants, 0..) |v, i| {
            l.mpg[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_mpg_{d}_{d}_{d}", .{ v.halves, v.warps, v.p }));
        }
        inline for (wc_variants, 0..) |v, i| {
            l.wc[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_wc_{d}_{d}_{d}_{d}", .{ v.halves, v.mt, v.ks, @intFromBool(v.fold) }));
            try l.wc[i].allowDynamicShared(wcShared(v));
        }
        l.group = .{ try l.mod.function("tf_exl3_group_8_2_4"), try l.mod.function("tf_exl3_group_8_2_8") };
        l.rot_group = try l.mod.function("tf_exl3_rot_group");
        const sm_count = deviceSmCount(d);
        l.target_blocks = targetBlocksFor(sm_count, platform.getenv("TF_EXL3_BLOCKS"));
        l.min_tiles = minTilesFor(sm_count, platform.getenv("TF_EXL3_MIN_TILES"));
        l.max_wk = maxWkFor(sm_count, platform.getenv("TF_EXL3_MAX_WK"));
        l.pdl = dependentLaunches(d); // sm_90 and newer; the kernels' waits compile to nothing below
        if (platform.c.getenv("TF_EXL3_PDL")) |v| l.pdl = !std.mem.eql(u8, std.mem.span(v), "0");
        return l;
    }

    pub fn unload(l: *Linear) void {
        l.mod.unload();
    }

    /// This Linear's launch plan for `w` using `l.target_blocks`, `l.min_tiles`, `l.max_wk` (preserving fixed `w.sk`/`w.wk`).
    pub fn planFor(l: *const Linear, w: Weight) Plan {
        return planWithOpts(w, l.target_blocks, l.min_tiles, l.max_wk);
    }

    /// This Linear's kernel pick for `m` rows of `w` using `l.target_blocks`, `l.min_tiles`, `l.max_wk`.
    pub fn pickFor(l: *const Linear, w: Weight, m: usize) ?Pick {
        return pickWithOpts(w, m, l.target_blocks, l.min_tiles, l.max_wk, l.midm, l.use_wc, l.min_rows);
    }

    /// Shared bytes one call needs for `l`'s plan: WK * min(m, 8) * 128 floats of warp sums, at most 32 KB.
    pub fn sharedBytesFor(l: *const Linear, w: Weight, m: usize) u32 {
        const p = l.planFor(w);
        return @intCast(p.wk * @min(m, 8) * 128 * 4);
    }

    /// Split partials one call needs (fp32 [sk, m, n]) under `l`'s plan when it splits K, else 0.
    pub fn zBytesFor(l: *const Linear, w: Weight, m: usize) usize {
        const p = l.planFor(w);
        return if (p.sk > 1) @as(usize, p.sk) * m * w.n * 4 else 0;
    }

    /// Shared bytes one call needs: WK * min(m, 8) * 128 floats of warp sums, at most 32 KB.
    pub fn sharedBytes(w: Weight, m: usize) u32 {
        const p = planOf(w);
        return @intCast(p.wk * @min(m, 8) * 128 * 4);
    }

    /// Split partials one call needs (fp32 [sk, m, n]) when the plan splits K, else 0.
    pub fn zBytes(w: Weight, m: usize) usize {
        const p = planOf(w);
        return if (p.sk > 1) @as(usize, p.sk) * m * w.n * 4 else 0;
    }

    /// Counter bytes one call needs: per pass and block, zeroed (fill8(0), never zeros()).
    pub fn counterBytes(w: Weight) usize {
        return 8 * (w.n / 128) * 4;
    }

    /// y [m, n] = x [m, k] through the weight; `xh` is fp16 [m, k] scratch, `z` the split partials, `counters` zeroed.
    pub fn matmul(l: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
        // Shapes the loader admits (linear.py's k % 128 and n % 128, 1..128 rows) are returned errors here too.
        if (m < 1 or m > 128) return error.Exl3Shape;
        try l.matmulChunk(s, w, x, w.k, x_dtype, m, y, w.n, y_dtype, xh, z, counters);
    }

    /// Strided matmul supporting arbitrary m >= 1 (chunks > 128 in 128-row passes) and arbitrary x_ld / y_ld!
    /// x [m, k] at stride x_ld elements, y [m, n] at stride y_ld elements.
    pub fn matmulStrided(
        l: *const Linear,
        s: Stream,
        w: Weight,
        x: u64,
        x_ld: usize,
        x_dtype: DType,
        m: usize,
        y: u64,
        y_ld: usize,
        y_dtype: DType,
        xh: u64,
        z: u64,
        counters: u64,
    ) !void {
        if (m < 1 or w.k % 128 != 0 or w.n % 128 != 0) return error.Exl3Shape;
        if (x_ld < w.k or y_ld < w.n) return error.Exl3Shape;
        if (x_ld > std.math.maxInt(i32) or y_ld > std.math.maxInt(i32)) return error.Exl3Shape;
        const xe: u64 = if (x_dtype == .f32) 4 else 2;
        const ye: u64 = if (y_dtype == .f32) 4 else 2;
        var row: usize = 0;
        while (row < m) : (row += 128) {
            const cm = @min(m - row, 128);
            const x_ptr = x + @as(u64, row) * @as(u64, x_ld) * xe;
            const y_ptr = y + @as(u64, row) * @as(u64, y_ld) * ye;
            try l.matmulChunk(s, w, x_ptr, x_ld, x_dtype, cm, y_ptr, y_ld, y_dtype, xh, z, counters);
        }
    }

    fn matmulChunk(
        l: *const Linear,
        s: Stream,
        w: Weight,
        x: u64,
        x_ld: usize,
        x_dtype: DType,
        m: usize,
        y: u64,
        y_ld: usize,
        y_dtype: DType,
        xh: u64,
        z: u64,
        counters: u64,
    ) !void {
        if (m < 1 or m > 128) return error.Exl3Shape;
        if (w.k % 128 != 0 or w.n % 128 != 0) return error.Exl3Shape;
        const p = l.planFor(w);
        if ((w.k / 16) % (p.sk * p.wk) != 0) return error.Exl3Shape;
        const allow_wc = l.use_wc and (y_ld == w.n or m == 1);
        const how = pickWithOpts(w, m, l.target_blocks, l.min_tiles, l.max_wk, l.midm, allow_wc, l.min_rows) orelse return error.UnsupportedExl3Width;
        if (p.sk > 1 and z == 0) return error.Exl3Scratch;

        if (x_ld == w.k or m == 1) {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(w.suh);
            r.add(xh);
            r.add(@as(i32, @backingInt(x_dtype)));
            r.add(@as(i32, @intCast(m)));
            r.add(@as(i32, @intCast(w.k)));
            try launch_.launch(l.rot_in, .{
                .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
                .shared = 0,
                .pdl = l.pdl, // tf_exl3_rot_in waits for the previous kernel's rows itself
            }, s, &r);
        } else {
            const rot_s = l.rot_in_strided orelse return error.UnsupportedExl3Width;
            var r: launch_.Args = .{};
            const ra: RotInStridedC = .{
                .x = x,
                .suh = w.suh,
                .xh = xh,
                .x_dtype = @backingInt(x_dtype),
                .m = @intCast(m),
                .k = @intCast(w.k),
                .x_ld = @intCast(x_ld),
            };
            r.add(ra);
            try launch_.launch(rot_s, .{
                .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
                .shared = 0,
            }, s, &r);
        }

        const la: LinearArgsC = .{
            .xh = xh,
            .t = w.trellis,
            .stride_k = @intCast(w.stride_k),
            .stride_nb = @intCast(w.stride_nb),
            .svh = w.svh,
            .bias = w.bias,
            .y = y,
            .z = if (p.sk > 1) z else @as(u64, 0),
            .counters = counters,
            .y_dtype = @backingInt(y_dtype),
            .n = @intCast(w.n),
            .sk = @intCast(p.sk),
            .m = @intCast(m),
            .k = @intCast(w.k),
        };
        switch (how) {
            .wc => |wi| {
                const v = wc_variants[wi];
                var args: launch_.Args = .{};
                const wa: WcArgsC = .{
                    .xh = la.xh,
                    .t = la.t,
                    .stride_k = la.stride_k,
                    .stride_nb = la.stride_nb,
                    .svh = la.svh,
                    .bias = la.bias,
                    .y = la.y,
                    .z = la.z,
                    .counters = la.counters,
                    .y_dtype = la.y_dtype,
                    .n = la.n,
                    .sk = la.sk,
                    .m = la.m,
                    .k = la.k,
                    .wk = @intCast(p.wk),
                };
                args.add(wa);
                const rg = 16 * v.mt;
                try launch_.launch(l.wc[wi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = if (v.fold) 1 else p.sk, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = wcShared(v),
                }, s, &args);
            },
            .mpg => |mi| {
                var args: launch_.Args = .{};
                args.add(la);
                args.add(@as(i32, @intCast(y_ld)));
                const rg = 16 * mpg_variants[mi].p;
                try launch_.launch(l.mpg[mi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = p.sk, .z = 1 },
                    .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                    .shared = l.sharedBytesFor(w, m),
                }, s, &args);
            },
            .linear => |idx| {
                var args: launch_.Args = .{};
                args.add(la);
                args.add(@as(i32, @intCast(y_ld)));
                try launch_.launch(l.fns[idx], .{
                    .grid = .{ .x = @intCast(w.n / 128 * p.sk), .y = 1, .z = 1 },
                    .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                    .shared = l.sharedBytesFor(w, m),
                    .pdl = l.pdl, // prefetches its weights, then waits for the rotation
                }, s, &args);
            },
        }
    }

    /// y_i = x through each of `ws` in one rotation and one launch (a member's own bits); scratch back to back, zeroed.
    pub fn matmulGroup(l: *const Linear, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, m: usize, ys: []const u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
        if (!groupableWithOpts(ws, m, l.target_blocks, l.min_tiles, l.max_wk) or ys.len != ws.len) return error.Exl3Group;
        const k = ws[0].k;
        var rot: RotGroupC = .{ .x = x, .suh = @splat(0), .xh = @splat(0), .x_dtype = @backingInt(x_dtype), .m = @intCast(m), .k = @intCast(k) };
        var g: GroupArgsC = .{ .l = undefined, .ends = @splat(0) };
        var zat = z;
        var cat = counters;
        var end: i32 = 0;
        for (ws, ys, 0..) |w, y, i| {
            const p = l.planFor(w);
            if (p.sk > 1 and z == 0) return error.Exl3Scratch;
            rot.suh[i] = w.suh;
            rot.xh[i] = xh + i * m * k * 2;
            g.l[i] = .{ .xh = rot.xh[i], .t = w.trellis, .stride_k = @intCast(w.stride_k), .stride_nb = @intCast(w.stride_nb), .svh = w.svh, .bias = w.bias, .y = y, .z = if (p.sk > 1) zat else 0, .counters = cat, .y_dtype = @backingInt(y_dtype), .n = @intCast(w.n), .sk = @intCast(p.sk), .m = @intCast(m), .k = @intCast(k) };
            zat += l.zBytesFor(w, m);
            cat += counterBytes(w);
            end += @intCast(w.n / 128 * p.sk);
            g.ends[i] = end;
        }
        for (ws.len..3) |i| g.ends[i] = end;
        var ra: launch_.Args = .{};
        ra.add(rot);
        try launch_.launch(l.rot_group, .{ .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(m), .z = @intCast(ws.len) }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = l.pdl }, s, &ra);
        var ga: launch_.Args = .{};
        ga.add(g);
        const wk = l.planFor(ws[0]).wk;
        try launch_.launch(l.group[if (wk == 4) 0 else 1], .{ .grid = .{ .x = @intCast(end), .y = 1, .z = 1 }, .block = .{ .x = wk * 32, .y = 1, .z = 1 }, .shared = l.sharedBytesFor(ws[0], m), .pdl = l.pdl }, s, &ga);
    }
};

/// Members one group launch takes with explicit plan options: 2 or 3 4-bit mul1 layers of one K and one warp count, at 1 to 16 rows.
pub fn groupableWithOpts(ws: []const Weight, m: usize, blocks: usize, min_tiles: usize, max_wk: u32) bool {
    if (ws.len < 2 or ws.len > 3 or m < 1 or m > 16) return false;
    const wk = planWithOpts(ws[0], blocks, min_tiles, max_wk).wk;
    if (wk != 4 and wk != 8) return false;
    for (ws) |w| {
        const p = planWithOpts(w, blocks, min_tiles, max_wk);
        if (w.halves != 8 or w.codebook != .mul1 or w.k != ws[0].k or p.wk != wk) return false;
        if (w.k % 128 != 0 or w.n % 128 != 0 or (w.k / 16) % (p.sk * wk) != 0) return false;
    }
    return true;
}

/// Members one group launch takes at split-K block target `blocks`: 2 or 3 4-bit mul1 layers of one K and one warp count, at 1 to 16 rows.
pub fn groupableWith(ws: []const Weight, m: usize, blocks: usize) bool {
    return groupableWithOpts(ws, m, blocks, 8, 8);
}

/// Members one group launch takes: 2 or 3 4-bit mul1 layers of one K and one warp count, at 1 to 16 rows.
pub fn groupable(ws: []const Weight, m: usize) bool {
    return groupableWith(ws, m, 192);
}

/// linear.cu's LinearArgs, WcArgs, RotInStridedArgs, GroupArgs and RotGroupArgs as the kernels read them.
const LinearArgsC = extern struct { xh: u64, t: u64, stride_k: i64, stride_nb: i64, svh: u64, bias: u64, y: u64, z: u64, counters: u64, y_dtype: i32, n: i32, sk: i32, m: i32, k: i32 };
const WcArgsC = extern struct { xh: u64, t: u64, stride_k: i64, stride_nb: i64, svh: u64, bias: u64, y: u64, z: u64, counters: u64, y_dtype: i32, n: i32, sk: i32, m: i32, k: i32, wk: i32 };
const RotInStridedC = extern struct { x: u64, suh: u64, xh: u64, x_dtype: i32, m: i32, k: i32, x_ld: i32 };
const GroupArgsC = extern struct { l: [3]LinearArgsC, ends: [3]i32 };
const RotGroupC = extern struct { x: u64, suh: [3]u64, xh: [3]u64, x_dtype: i32, m: i32, k: i32 };

comptime {
    std.debug.assert(@sizeOf(LinearArgsC) == 96);
    std.debug.assert(@sizeOf(WcArgsC) == 96);
    std.debug.assert(@sizeOf(RotInStridedC) == 40);
}

/// The loaded kernels plus the scratch one stream's dense calls share; prompt rows run in 128-row blocks (forward.py).
pub const Dense = struct {
    d: *const Driver,
    lin: Linear,
    target_blocks: usize = 192,
    min_tiles: usize = 8,
    max_wk: u32 = 8,
    xh: ?memory.DeviceBuffer = null, // the rotated inputs, 128 rows of the widest layer at most
    z: ?memory.DeviceBuffer = null, // the split partials, 128 rows at most
    candidate_mod: ?Module = null,
    candidate_k: ?candidate.Kernels = null,
    implementation: enum { reference, tiles } = .reference,
    counters: ?memory.DeviceBuffer = null, // per pass and block: zeroed on the calls' stream, reset by the kernel

    pub fn load(d: *const Driver) !Dense {
        const lin = try Linear.load(d);
        return .{ .d = d, .lin = lin, .target_blocks = lin.target_blocks, .min_tiles = lin.min_tiles, .max_wk = lin.max_wk };
    }

    pub fn unload(de: *Dense) void {
        if (de.candidate_k) |*k| k.deinit();
        if (de.candidate_mod) |*m| m.unload();
        de.lin.unload();
        const slots = [_]*?memory.DeviceBuffer{ &de.xh, &de.z, &de.counters };
        for (slots) |slot| {
            if (slot.* != null) slot.*.?.free();
            slot.* = null;
        }
    }

    /// A scratch buffer's address, grown when a layer needs more than it holds.
    fn scratch(de: *Dense, slot: *?memory.DeviceBuffer, bytes: usize) !u64 {
        if (slot.* != null and slot.*.?.len >= bytes) return slot.*.?.ptr;
        const replacement = try memory.DeviceBuffer.alloc(de.d, bytes);
        if (slot.* != null) slot.*.?.free();
        slot.* = replacement;
        return slot.*.?.ptr;
    }

    /// Grow every scratch buffer to what 128 rows of `w` need on `s`, so a call in a graph capture allocates nothing.
    pub fn reserve(de: *Dense, s: Stream, w: Weight) !void {
        const p = planWithOpts(w, de.target_blocks, de.min_tiles, de.max_wk);
        if (p.sk > 1) _ = try de.scratch(&de.z, @as(usize, p.sk) * 128 * w.n * 4);
        _ = try de.grownCounters(s, Linear.counterBytes(w));
        _ = try de.scratch(&de.xh, 128 * w.k * 2);
    }

    /// The counters, zeroed on `s` when they grow: each block's last arriving program resets its own.
    fn grownCounters(de: *Dense, s: Stream, bytes: usize) !u64 {
        if (de.counters != null and de.counters.?.len >= bytes) return de.counters.?.ptr;
        const ptr = try de.scratch(&de.counters, bytes);
        try de.counters.?.fill8(0, s.handle);
        return ptr;
    }

    /// `reserve` for a group `decodeGroup` launches at once: its members' scratch side by side, at 16 rows.
    pub fn reserveGroup(de: *Dense, s: Stream, ws: []const Weight) !void {
        if (groupableWithOpts(ws, 16, de.target_blocks, de.min_tiles, de.max_wk)) _ = try de.groupScratch(s, ws, 16);
    }

    /// A group's scratch at `rows`: its members' split partials, counters and rotated inputs side by side.
    pub fn groupScratch(de: *Dense, s: Stream, ws: []const Weight, rows: usize) !struct { z: u64, counters: u64, xh: u64 } {
        var zb: usize = 0;
        var cb: usize = 0;
        for (ws) |w| {
            const p = planWithOpts(w, de.target_blocks, de.min_tiles, de.max_wk);
            if (p.sk > 1) zb += @as(usize, p.sk) * 128 * w.n * 4;
            cb += Linear.counterBytes(w);
        }
        return .{
            .z = if (zb > 0) try de.scratch(&de.z, zb) else 0,
            .counters = try de.grownCounters(s, cb),
            .xh = try de.scratch(&de.xh, ws.len * rows * ws[0].k * 2),
        };
    }

    /// Decode rows: one call (the kernel takes 1..128), any count above in 128-row blocks.
    pub fn decode(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, false);
        return de.blocks(s, w, x, x_dtype, rows, y, y_dtype);
    }

    /// Prompt rows: 128-row blocks of `matmul`, so a row's bits never depend on where its chunk starts.
    pub fn prompt(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, true);
        return de.blocks(s, w, x, x_dtype, rows, y, y_dtype);
    }
    pub fn candidateWeight(w: Weight) !candidate.Matrix {
        const st = strides(w.k, w.n, w.halves, false);
        if (w.halves % 2 != 0 or w.bias != 0 or w.stride_k != st.k or w.stride_nb != st.nb)
            return error.CandidateFormat;
        const m: candidate.Matrix = .{ .trellis = w.trellis, .suh = w.suh, .svh = w.svh, .k = w.k, .n = w.n, .bits = w.halves / 2, .codebook = @fromBackingInt(@intCast(@backingInt(w.codebook))) };
        try m.check();
        return m;
    }

    fn tiles(de: *Dense, s: Stream, w: Weight, x: u64, xd: DType, rows: usize, y: u64, yd: DType, prompt_path: bool) !void {
        const m = try candidateWeight(w);
        if (xd != .bf16 or yd == .f16) return error.CandidateFormat;
        if (de.candidate_k == null or de.candidate_k.?.k_max < w.k) {
            if (!kernels.available) return error.BuiltWithoutKernels;
            var mod = try Module.load(de.d, kernels.exl3_candidate);
            errdefer mod.unload();
            const replacement = try candidate.Kernels.resolve(de.d, mod, w.k);
            if (de.candidate_k) |*k| k.deinit();
            if (de.candidate_mod) |*old| old.unload();
            de.candidate_mod = mod;
            de.candidate_k = replacement;
        }
        const k = &de.candidate_k.?;
        if (prompt_path) return k.prompt(s, x, w.k, m, y, rows, yd == .f32);
        return k.rows(s, x, w.k, m, y, rows, yd == .f32);
    }

    /// Decode rows of a projection group in one launch where `groupable`, else member by member (the same bits).
    pub fn decodeGroup(de: *Dense, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, rows: usize, ys: []const u64, y_dtype: DType) !void {
        if (!groupableWithOpts(ws, rows, de.target_blocks, de.min_tiles, de.max_wk)) {
            for (ws, ys) |w, y| try de.decode(s, w, x, x_dtype, rows, y, y_dtype);
            return;
        }
        const sc = try de.groupScratch(s, ws, rows);
        try de.lin.matmulGroup(s, ws, x, x_dtype, rows, ys, y_dtype, sc.xh, sc.z, sc.counters);
    }

    fn blocks(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        const p = planWithOpts(w, de.target_blocks, de.min_tiles, de.max_wk);
        const z: u64 = if (p.sk > 1) try de.scratch(&de.z, @as(usize, p.sk) * 128 * w.n * 4) else 0;
        const counters = try de.grownCounters(s, Linear.counterBytes(w));
        const xe: u64 = if (x_dtype == .f32) 4 else 2;
        const ye: u64 = if (y_dtype == .f32) 4 else 2;
        var r: usize = 0;
        while (r < rows) : (r += 128) {
            const m = @min(rows - r, 128);
            const xh = try de.scratch(&de.xh, m * w.k * 2);
            try de.lin.matmul(s, w, x + @as(u64, r) * w.k * xe, x_dtype, m, y + @as(u64, r) * w.n * ye, y_dtype, xh, z, counters);
        }
    }
};

test "the plan matches linear.py's for known shapes" {
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 8, .wk = 4 }), plan(4096, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 2, .wk = 4 }), plan(1024, 4096, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 4096, 192, 8));
}

test "the stored and strips strides of one layout" {
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, false)), .{ .k = 4096, .nb = 256 }), strides(4096, 2048, 8, false));
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, true)), .{ .k = 256, .nb = 65536 }), strides(4096, 2048, 8, true));
}

test "every variant's symbol is its instantiation's name" {
    try std.testing.expectEqualStrings("tf_exl3_linear_8_2_4", symbol(8, .mul1, 4));
    try std.testing.expectEqualStrings("tf_exl3_linear_7_2_8", symbol(7, .mul1, 8));
    try std.testing.expectEqualStrings("tf_exl3_linear_8_0_4", symbol(8, .inst3, 4));
    try std.testing.expectEqual(@as(?usize, 5), variantIndex(12, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, 2), variantIndex(6, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, null), variantIndex(3, .mcg, 4)); // the half steps are mul1's alone
}

test "matmul refuses shapes the loader would refuse, before any launch" {
    const l: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined };
    const s: Stream = undefined; // never reached: the refusal comes first
    const st = strides(4096, 1024, 8, false);
    const w: Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .k = 4096, .n = 1024, .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 0, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 129, 0, .bf16, 0, 0, 0));
    var kbad = w;
    kbad.k = 144; // k % 16 == 0 but not a multiple of 128
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, kbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    var nbad = w;
    nbad.n = 100;
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, nbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Scratch, l.matmul(s, w, 0, .bf16, 8, 0, .bf16, 0, 0, 0)); // plan(4096, 1024) splits K
}

test "a failed scratch allocation keeps the old scratch owned" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    var slot: ?memory.DeviceBuffer = try memory.DeviceBuffer.alloc(&d, 16);
    defer {
        if (mock.frees == 0) slot.?.free();
        slot = null;
    }
    mock.fail = true;
    try std.testing.expectError(error.NotReady, de.scratch(&slot, 32));
    try std.testing.expectEqual(@as(usize, 0), mock.frees);
    try std.testing.expectEqual(@as(usize, 16), slot.?.len);
}

test "a column view keeps the parent's strides and moves to its first 128-column block" {
    for ([_]bool{ false, true }) |strips| {
        const st = strides(256, 1024, 6, strips);
        const w: Weight = .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .bias = 0x4000, .k = 256, .n = 1024, .halves = 6, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
        const v = try w.columns(384, 512);
        try std.testing.expectEqual(@as(u32, 512), v.n);
        try std.testing.expectEqual(w.trellis + 3 * st.nb * 4, v.trellis);
        try std.testing.expectEqual(w.svh + 384 * 2, v.svh);
        try std.testing.expectEqual(w.bias + 384 * 2, v.bias);
        try std.testing.expectEqual(w.suh, v.suh);
        try std.testing.expectEqual(w.stride_k, v.stride_k);
        try std.testing.expectEqual(w.stride_nb, v.stride_nb);
        try std.testing.expectEqual(w, try w.columns(0, 1024));
        try std.testing.expectError(error.Exl3Shape, w.columns(64, 128));
        try std.testing.expectError(error.Exl3Shape, w.columns(0, 192));
        try std.testing.expectError(error.Exl3Shape, w.columns(896, 256));
    }
}

test "the counters are zeroed on the calls' stream only as they grow" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    defer if (de.counters) |*c| c.free();
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x5100) };
    _ = try de.grownCounters(s, 64);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    try std.testing.expectEqual(s.handle, mock.memset_stream);
    _ = try de.grownCounters(s, 64);
    _ = try de.grownCounters(s, 32);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    _ = try de.grownCounters(s, 128);
    try std.testing.expectEqual(@as(usize, 2), mock.memsets);
    try std.testing.expectEqual(@as(usize, 0), mock.legacy_memsets);
}

test "candidate selection refuses layouts it cannot represent" {
    const st = strides(128, 256, 8, false);
    var w: Weight = .{ .trellis = 1, .suh = 2, .svh = 3, .k = 128, .n = 256, .halves = 8, .codebook = .mcg, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectEqual(@as(u32, 4), (try Dense.candidateWeight(w)).bits);
    w.halves = 7;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.halves = 8;
    w.bias = 4;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.bias = 0;
    w.stride_k = 0;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
}

test "targetBlocksFor and planFor retune 20-SM Thor to 80 blocks and honor TF_EXL3_BLOCKS" {
    try std.testing.expectEqual(@as(usize, 80), targetBlocksFor(20, null));
    try std.testing.expectEqual(@as(usize, 80), targetBlocksFor(24, null));
    try std.testing.expectEqual(@as(usize, 192), targetBlocksFor(25, null));
    try std.testing.expectEqual(@as(usize, 192), targetBlocksFor(128, null));
    try std.testing.expectEqual(@as(usize, 192), targetBlocksFor(0, null));
    try std.testing.expectEqual(@as(usize, 120), targetBlocksFor(20, "120"));
    try std.testing.expectEqual(@as(usize, 64), targetBlocksFor(128, " 64 "));
    try std.testing.expectEqual(@as(usize, 80), targetBlocksFor(20, "0"));
    try std.testing.expectEqual(@as(usize, 80), targetBlocksFor(20, "bad"));

    const st = strides(2048, 6144, 8, true);
    const w: Weight = .{ .trellis = 1, .suh = 2, .svh = 3, .k = 2048, .n = 6144, .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    var thor_lin: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined, .target_blocks = 80 };
    var big_lin: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined, .target_blocks = 192 };
    // nb = 48: 192 blocks -> sk=4 (192 CTAs); 80 blocks -> sk=2 (96 CTAs, half split-K overhead)
    try std.testing.expectEqual(@as(u32, 4), big_lin.planFor(w).sk);
    try std.testing.expectEqual(@as(u32, 2), thor_lin.planFor(w).sk);
    // Fixed weight plans bypass target_blocks
    var fixed = w;
    fixed.sk = 1;
    fixed.wk = 8;
    try std.testing.expectEqual(@as(u32, 1), thor_lin.planFor(fixed).sk);
    try std.testing.expectEqual(@as(u32, 8), thor_lin.planFor(fixed).wk);
}

test "repackToStrips transposes stored [K/16, N/16, halves*4] into coalesced [N/128, K/16, 8, halves*4] strips" {
    const gpa = std.testing.allocator;
    for ([_]struct { k: usize, n: usize, halves: usize }{
        .{ .k = 128, .n = 256, .halves = 5 },
        .{ .k = 256, .n = 384, .halves = 6 },
        .{ .k = 256, .n = 512, .halves = 8 },
        .{ .k = 128, .n = 512, .halves = 12 },
    }) |c| {
        const tw = c.halves * 4;
        const kt = c.k / 16;
        const nb = c.n / 128;
        const total_words = kt * nb * 8 * tw;
        const src = try gpa.alloc(u32, total_words);
        defer gpa.free(src);
        const dst = try gpa.alloc(u32, total_words);
        defer gpa.free(dst);
        for (src, 0..) |*w, i| w.* = @as(u32, @intCast(i * 2654435761 & 0xffffffff));

        repackToStrips(std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(src), c.k, c.n, c.halves);

        const st_stored = strides(c.k, c.n, c.halves, false);
        const st_strips = strides(c.k, c.n, c.halves, true);
        for (0..nb) |b| {
            for (0..kt) |t| {
                for (0..8) |j| {
                    for (0..tw) |word| {
                        const s_idx = t * st_stored.k + b * st_stored.nb + j * tw + word;
                        const d_idx = b * st_strips.nb + t * st_strips.k + j * tw + word;
                        try std.testing.expectEqual(src[s_idx], dst[d_idx]);
                    }
                }
            }
        }
    }
}

test "matmulStrided chunks >128 rows and routes strided x_ld/y_ld cleanly" {
    const Trace = struct {
        var calls: usize = 0;
        var fns: [16]usize = undefined;
        var rot_x: [8]u64 = undefined;
        var rot_ld: [8]i32 = undefined;
        var rot_m: [8]i32 = undefined;
        var rot_n: usize = 0;
        var lin_y: [8]u64 = undefined;
        var lin_yld: [8]i32 = undefined;
        var lin_m: [8]i32 = undefined;
        var lin_sk: [8]i32 = undefined;
        var lin_n: usize = 0;

        fn reset() void {
            calls = 0;
            rot_n = 0;
            lin_n = 0;
        }
        fn launchFn(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const id = @intFromPtr(f);
            fns[calls] = id;
            calls += 1;
            if (id == 1) {
                rot_x[rot_n] = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
                rot_m[rot_n] = @as(*const i32, @ptrCast(@alignCast(args.?[4].?))).*;
                rot_ld[rot_n] = @as(*const i32, @ptrCast(@alignCast(args.?[5].?))).*;
                rot_n += 1;
            } else if (id == 2) {
                const ra = @as(*const RotInStridedC, @ptrCast(@alignCast(args.?[0].?))).*;
                rot_x[rot_n] = ra.x;
                rot_m[rot_n] = ra.m;
                rot_ld[rot_n] = ra.x_ld;
                rot_n += 1;
            } else if (id == 3 or id == 4) {
                const la = @as(*const LinearArgsC, @ptrCast(@alignCast(args.?[0].?))).*;
                const yld = @as(*const i32, @ptrCast(@alignCast(args.?[1].?))).*;
                lin_y[lin_n] = la.y;
                lin_yld[lin_n] = yld;
                lin_m[lin_n] = la.m;
                lin_sk[lin_n] = la.sk;
                lin_n += 1;
            }
            return 0;
        }
    };

    var d: Driver = undefined;
    d.api.cuLaunchKernel = Trace.launchFn;
    var l: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = .{ .d = &d, .handle = @ptrFromInt(1) }, .rot_in_strided = .{ .d = &d, .handle = @ptrFromInt(2) }, .target_blocks = 80, .pdl = false };
    for (&l.fns) |*f| f.* = .{ .d = &d, .handle = @ptrFromInt(3) };
    for (&l.mpg) |*f| f.* = .{ .d = &d, .handle = @ptrFromInt(4) };
    for (&l.wc) |*f| f.* = .{ .d = &d, .handle = @ptrFromInt(5) };

    const st = strides(2048, 256, 8, true);
    const w: Weight = .{ .trellis = 0x100, .suh = 0x200, .svh = 0x300, .k = 2048, .n = 256, .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    const s: Stream = .{ .d = &d, .handle = null };

    // Refuses invalid strides / zero rows
    try std.testing.expectError(error.Exl3Shape, l.matmulStrided(s, w, 0x1000, 2048, .bf16, 0, 0x2000, 256, .bf16, 0x3000, 0x4000, 0x5000));
    try std.testing.expectError(error.Exl3Shape, l.matmulStrided(s, w, 0x1000, 1024, .bf16, 4, 0x2000, 256, .bf16, 0x3000, 0x4000, 0x5000));
    try std.testing.expectError(error.Exl3Shape, l.matmulStrided(s, w, 0x1000, 2048, .bf16, 4, 0x2000, 128, .bf16, 0x3000, 0x4000, 0x5000));

    // m = 200 chunks into 128 + 72 with x_ld = 3072 (bf16 = 2B), y_ld = 768 (f32 = 4B), skipping wc and using mpg!
    Trace.reset();
    try l.matmulStrided(s, w, 0x10000, 3072, .bf16, 200, 0x20000, 768, .f32, 0x30000, 0x40000, 0x50000);
    try std.testing.expectEqual(@as(usize, 2), Trace.rot_n);
    try std.testing.expectEqual(@as(usize, 2), Trace.lin_n);
    try std.testing.expectEqual(@as(usize, 2), Trace.fns[0]); // rot_in_strided
    try std.testing.expectEqual(@as(usize, 4), Trace.fns[1]); // mpg (wc skipped for y_ld != w.n!)
    try std.testing.expectEqual(@as(u64, 0x10000), Trace.rot_x[0]);
    try std.testing.expectEqual(@as(i32, 128), Trace.rot_m[0]);
    try std.testing.expectEqual(@as(i32, 3072), Trace.rot_ld[0]);
    try std.testing.expectEqual(@as(u64, 0x10000 + 128 * 3072 * 2), Trace.rot_x[1]);
    try std.testing.expectEqual(@as(i32, 72), Trace.rot_m[1]);
    try std.testing.expectEqual(@as(u64, 0x20000), Trace.lin_y[0]);
    try std.testing.expectEqual(@as(i32, 768), Trace.lin_yld[0]);
    try std.testing.expectEqual(@as(i32, 128), Trace.lin_m[0]);
    try std.testing.expectEqual(@as(u64, 0x20000 + 128 * 768 * 4), Trace.lin_y[1]);
    try std.testing.expectEqual(@as(i32, 768), Trace.lin_yld[1]);
    try std.testing.expectEqual(@as(i32, 72), Trace.lin_m[1]);
    try std.testing.expectEqual(@as(i32, @intCast(l.planFor(w).sk)), Trace.lin_sk[0]);
}

test "planThor, maxWkFor and minTilesFor retune Qwen4-35B-A3B dense shapes for 20-SM Thor within 16 MiB exl3_z" {
    try std.testing.expectEqual(@as(u32, 4), maxWkFor(20, null));
    try std.testing.expectEqual(@as(u32, 4), maxWkFor(24, null));
    try std.testing.expectEqual(@as(u32, 8), maxWkFor(25, null));
    try std.testing.expectEqual(@as(u32, 8), maxWkFor(128, null));
    try std.testing.expectEqual(@as(u32, 8), maxWkFor(0, null));
    try std.testing.expectEqual(@as(u32, 2), maxWkFor(20, "2"));
    try std.testing.expectEqual(@as(u32, 8), maxWkFor(20, " 8 "));
    try std.testing.expectEqual(@as(u32, 4), maxWkFor(20, "6")); // invalid falls back to SM default
    try std.testing.expectEqual(@as(u32, 4), maxWkFor(20, "bad"));

    try std.testing.expectEqual(@as(usize, 2), minTilesFor(20, null));
    try std.testing.expectEqual(@as(usize, 2), minTilesFor(24, null));
    try std.testing.expectEqual(@as(usize, 8), minTilesFor(25, null));
    try std.testing.expectEqual(@as(usize, 8), minTilesFor(0, null));
    try std.testing.expectEqual(@as(usize, 4), minTilesFor(20, "4"));
    try std.testing.expectEqual(@as(usize, 16), minTilesFor(128, "16"));
    try std.testing.expectEqual(@as(usize, 2), minTilesFor(20, "0"));
    try std.testing.expectEqual(@as(usize, 2), minTilesFor(20, "17"));
    try std.testing.expectEqual(@as(usize, 2), minTilesFor(20, "bad"));

    const thor_lin: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined, .target_blocks = 80, .min_tiles = 2, .max_wk = 4 };
    const mkW = struct {
        fn f(k: u32, n: u32, halves: u32) Weight {
            const st = strides(k, n, halves, true);
            return .{ .trellis = 1, .suh = 2, .svh = 3, .k = k, .n = n, .halves = halves, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
        }
    }.f;

    // qkv (2048x8192): kills WK=8 1-CTA/SM -> SK=1, WK=4 (64 CTAs @ 4 CTAs/SM), zBytes=0
    const qkv = mkW(2048, 8192, 10);
    try std.testing.expectEqual(Plan{ .sk = 1, .wk = 8 }, planOf(qkv));
    try std.testing.expectEqual(Plan{ .sk = 1, .wk = 4 }, thor_lin.planFor(qkv));
    try std.testing.expectEqual(@as(usize, 0), thor_lin.zBytesFor(qkv, 128));
    try std.testing.expectEqual(Pick{ .linear = variantIndex(10, .mul1, 4).? }, thor_lin.pickFor(qkv, 1).?);

    // out (4096x2048): SK=8, WK=4 (128 CTAs), zBytes(128) = 8 MiB <= 16 MiB
    const out = mkW(4096, 2048, 10);
    try std.testing.expectEqual(Plan{ .sk = 8, .wk = 4 }, thor_lin.planFor(out));
    try std.testing.expectEqual(@as(usize, 8 << 20), thor_lin.zBytesFor(out, 128));

    // shared_gate (2048x512): SK=16, WK=4 (64 CTAs instead of 16), zBytes(128) = 4 MiB <= 16 MiB
    const shared_gate = mkW(2048, 512, 10);
    try std.testing.expectEqual(Plan{ .sk = 4, .wk = 4 }, planOf(shared_gate));
    try std.testing.expectEqual(Plan{ .sk = 16, .wk = 4 }, thor_lin.planFor(shared_gate));
    try std.testing.expectEqual(@as(usize, 4 << 20), thor_lin.zBytesFor(shared_gate, 128));
    // With min_tiles=4 override: SK=8, WK=4 (32 CTAs)
    try std.testing.expectEqual(Plan{ .sk = 8, .wk = 4 }, planThor(2048, 512, 80, 4, 4));

    // shared_down (512x2048): SK=4, WK=4 (64 CTAs instead of 16 leaving 4 SMs idle!), zBytes(128) = 4 MiB <= 16 MiB
    const shared_down = mkW(512, 2048, 10);
    try std.testing.expectEqual(Plan{ .sk = 1, .wk = 4 }, planOf(shared_down));
    try std.testing.expectEqual(Plan{ .sk = 4, .wk = 4 }, thor_lin.planFor(shared_down));
    try std.testing.expectEqual(@as(usize, 4 << 20), thor_lin.zBytesFor(shared_down, 128));

    // lm_head (2048x248320): kills WK=8 -> SK=1, WK=4 (1940 CTAs @ 4 CTAs/SM), zBytes=0
    const lm_head = mkW(2048, 248320, 12);
    try std.testing.expectEqual(Plan{ .sk = 1, .wk = 8 }, planOf(lm_head));
    try std.testing.expectEqual(Plan{ .sk = 1, .wk = 4 }, thor_lin.planFor(lm_head));
    try std.testing.expectEqual(@as(usize, 0), thor_lin.zBytesFor(lm_head, 128));

    // Verify all nb in 1..63 at blocks=80, min_tiles=2, max_wk=4 stay strictly <= 16 MiB exl3_z_bytes at m=128
    for (1..64) |nb| {
        const w = mkW(4096, @intCast(nb * 128), 10);
        try std.testing.expect(thor_lin.zBytesFor(w, 128) <= (16 << 20));
    }
}

pub const block = @import("exl3_block.zig");

test {
    _ = @import("exl3_dense_test.zig");
}
