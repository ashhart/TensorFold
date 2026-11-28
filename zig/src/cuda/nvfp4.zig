//! NVFP4 checkpoints (e2m1 codes, e4m3 scales a 16 inputs, fp32 global scale) for the lane matmul and the prompt GEMM.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const abi = @import("abi.zig");
const qmmf = @import("qmmf.zig");
const sys = @import("sys");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const group = qmmf.group;

/// Rows padded as qmm.pack pads them: whole 128-row blocks.
pub fn padded(n: usize) usize {
    return (n + 127) / 128 * 128;
}

/// Codes [n, k/2] (low nibble first) as qmm.pack tiles them: int32 words [npad/64][k/64][8][32][2], rows past n zero.
pub fn packWords(out: []u32, codes: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / group;
    std.debug.assert(out.len == npad / 64 * kg * 512 and codes.len == n * k / 2 and k % group == 0);
    const offs = [8]usize{ 0, 8, 16, 24, 1, 9, 17, 25 };
    for (out, 0..) |*o, idx| {
        const v = idx & 1;
        const lane = (idx >> 1) & 31;
        const j = (idx >> 6) & 7;
        const tg = idx >> 9;
        const g = tg % kg;
        const row = (tg / kg) * 64 + j * 8 + (lane >> 2);
        var word: u32 = 0;
        if (row < n) for (offs, 0..) |off, p| {
            const input = g * 64 + 32 * v + 2 * (lane & 3) + off;
            const byte = codes[row * (k / 2) + input / 2];
            const nib: u32 = if (input & 1 == 0) byte & 0xF else byte >> 4;
            word |= nib << @intCast(4 * p);
        };
        o.* = word;
    }
}

/// e4m3 scales [n, k/16] as a 64-column tile's scales together [npad/64][k/64][64][4], rows past n zero.
pub fn packScales(out: []u8, scales: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / group;
    std.debug.assert(out.len == npad * (k / 16) and scales.len == n * (k / 16));
    for (0..npad / 64) |t| for (0..kg) |g| for (0..64) |c| for (0..4) |q| {
        const row = t * 64 + c;
        out[((t * kg + g) * 64 + c) * 4 + q] = if (row < n) scales[row * (k / 16) + g * 4 + q] else 0;
    };
}

/// The lane matmul's view of a packed NVFP4 projection.
pub fn weight(words: u64, scales: u64, global_scale: f32, n: usize, k: usize) qmmf.Weight {
    return .{ .mode = .fp4, .codes = words, .scales = scales, .scale = global_scale, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(padded(n)) };
}

/// prompt16.cu's PROMPT_TILE 4 (FP4, per-tensor FP8; 128 x 128), a small-row FP8 tile, and prompt_lean.
pub const Prompt = struct {
    mod: Module,
    fp4: Function,
    fp8: Function,
    fp8_smallm: ?Function = null,
    fp4_f32: Function, // FP4 writing the fp32 sums unrounded
    bf16: Function, // BF16 on 2 x 4 warps, 3 stages, the lane's K slices (bf16Shared): the lane's bits
    bf16_f32: Function,
    lean: Function, // prompt_lean FP4, bf16 out
    lean_f32: Function, // and fp32 out
    lean_swiglu: Function, // a gate/up pair on the lean tile, bf16(silu(gate) * up) out
    capability: u32, // SM architecture, paired with the physical count for the qualified mobile path
    dense_lean: [2]?Function = .{ null, null }, // optional 64 x 128 tile; GLM loads it only under its own flag
    sms: usize, // the current device's multiprocessors: prompt_lean's blocks (one a multiprocessor, tiles in turn)
    smallm_enabled: bool = false, // Enabled only when the flag is on and this image/device exposes the qualified kernel.

    pub const Tile = enum { lean, classic, smallm };

    const bm = 128;
    const bn = 128;
    const threads = 128;
    const name = "_ZN11tf_prompt1613prompt_kernelILi{d}ELi128ELi128ELi2ELi2ELi2ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
    pub const fp8_smallm_symbol = "_ZN11tf_prompt1613prompt_kernelILi1ELi16ELi128ELi1ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
    pub const symbols = [3][:0]const u8{
        std.fmt.comptimePrint(name, .{ 0, 0 }),
        std.fmt.comptimePrint(name, .{ 1, 0 }),
        std.fmt.comptimePrint(name, .{ 0, 1 }),
    };
    const bf16_threads = 256;

    /// prompt16.cu Tile<BF16, 128, 128, 2, 4, 3>::SMEM: x and the bf16 words of 64 inputs, three stages.
    pub fn bf16Shared() u32 {
        return 3 * ((bm * group * 2 + bn * group * 2 + 127) / 128 * 128);
    }

    const lean_bm = 128;
    const lean_bn = 256;
    const lean_threads = 256;
    const lean_stages = 3;
    const lean_name = "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
    /// prompt_lean's LeanOut instances: bf16, fp32, and the gate/up pair's SwiGLU (prompt16_lean.cuh).
    pub const lean_symbols = [3][:0]const u8{
        std.fmt.comptimePrint(lean_name, .{0}),
        std.fmt.comptimePrint(lean_name, .{1}),
        std.fmt.comptimePrint(lean_name, .{2}),
    };

    pub const dense_lean_symbols = [2][:0]const u8{
        "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi2ELi4ELi3ELi0EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi",
        "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi2ELi4ELi3ELi1EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi",
    };
    pub fn denseLeanSharedBytes() u32 {
        return 3 * (64 * group * 2 + 128 * group / 2 + 128 * 4) + 48;
    }
    /// Same K16 fragments and rounding, independent 64 x 128 tiles, at most two blocks per multiprocessor.
    pub fn denseMatmulOut(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        if (w.mode != .fp4) return error.FormatMismatch;
        const f = p.dense_lean[if (out == .f32) 1 else 0] orelse return error.FormatNotLoaded;
        return run(s, x, ldx, m, w, y, f, .{
            .bm = 64,
            .bn = 128,
            .threads = 256,
            .shared = denseLeanSharedBytes(),
            .blocks = 2 * p.sms,
            .lean = true,
        }, null);
    }

    /// prompt16.cu LeanTile<FP4, 128, 256, 1, 8, 3>::SMEM: three stages, then a full and an empty barrier each.
    pub fn leanSharedBytes() u32 {
        const stage: u32 = (lean_bm * group * 2 + lean_bn * group / 2 + lean_bn * 4 + 127) / 128 * 128;
        return lean_stages * stage + 2 * lean_stages * 8;
    }

    /// prompt16.cu Tile<MODE, 128, 128, 2, 2, 2>::SMEM.
    pub fn sharedBytes(mode: qmmf.Mode) u32 {
        const w: u32 = if (mode == .fp4) bn * group / 2 else bn * group;
        const s: u32 = if (mode == .fp4) bn * 4 else 0;
        return 2 * ((bm * group * 2 + w + s + 127) / 128 * 128);
    }

    /// Tile<FP8, 16, 128, 1, 4, 2>::SMEM.
    pub fn smallmSharedBytes() u32 {
        const small_bm = 16;
        const small_bn = 128;
        const stage = (small_bm * group * 2 + small_bn * group + 127) / 128 * 128;
        return 2 * stage;
    }

    /// Select the measured 16-row FP8 tile only on the RTX 5090 Mobile's SM120/82-SM geometry.
    pub fn useSmallm(p: Prompt, m: usize, w: qmmf.Weight) bool {
        if (p.capability != 120 or p.sms != 82) return false;
        if (w.mode != .fp8 or w.k != 5120 or w.n != 1024 or m <= 16 or m > 128) return false;
        const columns = (w.n + 127) / 128;
        const classic = columns;
        const smallm = ((m + 15) / 16) * columns;
        return classic < p.sms and smallm > classic and smallm <= 2 * p.sms;
    }

    pub fn load(d: *const Driver) !Prompt {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.prompt16);
        errdefer mod.unload();
        const fp4 = try mod.function(symbols[0]);
        try fp4.allowDynamicShared(sharedBytes(.fp4));
        const fp8 = try mod.function(symbols[1]);
        try fp8.allowDynamicShared(sharedBytes(.fp8));
        const fp4_f32 = try mod.function(symbols[2]);
        try fp4_f32.allowDynamicShared(sharedBytes(.fp4));
        const bf16 = try mod.function("tf_prompt_bf16");
        try bf16.allowDynamicShared(bf16Shared());
        const bf16_f32 = try mod.function("tf_prompt_bf16_f32");
        try bf16_f32.allowDynamicShared(bf16Shared());
        const lean = try mod.function(lean_symbols[0]);
        try lean.allowDynamicShared(leanSharedBytes());
        const lean_f32 = try mod.function(lean_symbols[1]);
        try lean_f32.allowDynamicShared(leanSharedBytes());
        const lean_swiglu = try mod.function(lean_symbols[2]);
        try lean_swiglu.allowDynamicShared(leanSharedBytes());
        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        const capability = try d.currentCapability();
        const physical_sms: usize = @intCast(@max(sms, 1));
        const requested = try smallmRequested();
        var fp8_smallm: ?Function = null;
        if (requested and capability == 120 and physical_sms == 82) {
            const function = try mod.function(fp8_smallm_symbol);
            try function.allowDynamicShared(smallmSharedBytes());
            fp8_smallm = function;
        }
        return .{ .mod = mod, .fp4 = fp4, .fp8 = fp8, .fp8_smallm = fp8_smallm, .fp4_f32 = fp4_f32, .bf16 = bf16, .bf16_f32 = bf16_f32, .lean = lean, .lean_f32 = lean_f32, .lean_swiglu = lean_swiglu, .capability = capability, .sms = physical_sms, .smallm_enabled = requested and fp8_smallm != null };
    }

    /// TF_QMMF_PROMPT16_SMALLM from its text: off unless exactly 1, as no served model is qualified on the 16-row tile.
    pub fn smallmRequested() !bool {
        return sys.environment.read(bool, "TF_QMMF_PROMPT16_SMALLM", false);
    }

    /// GLM's enabled dense-lean path resolves its optional symbols; shared loading does not require them.
    pub fn loadDenseLean(p: *Prompt) !void {
        for (&p.dense_lean, dense_lean_symbols) |*slot, symbol| {
            const f = try p.mod.function(symbol);
            try f.allowDynamicShared(denseLeanSharedBytes());
            slot.* = f;
        }
    }

    pub fn unload(p: *Prompt) void {
        p.mod.unload();
    }

    /// y [m, n] bf16 = prompt rows x [m, k] bf16 (rows `ldx` apart) times an FP4 or FP8 weight (linear._prompt).
    pub fn matmul(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64) !void {
        return p.matmulOut(s, x, ldx, m, w, y, .bf16);
    }

    /// matmul() writing y as `out` says: bf16, or fp32 (FP4 and BF16 only).
    pub fn matmulOut(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        if (w.mode == .bf16) return p.matmulBf16(s, x, ldx, m, w, y, out);
        return p.matmulTile(s, x, ldx, m, w, y, out, .lean);
    }

    /// matmulOut() on a chosen tile. The FP8 small-row variant preserves the same K accumulation order.
    pub fn matmulTile(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out, tile: Tile) !void {
        if (w.mode == .fp4 and tile == .lean) return run(s, x, ldx, m, w, y, if (out == .f32) p.lean_f32 else p.lean, p.leanShape(lean_bn), null);
        if (tile == .smallm) {
            if (w.mode != .fp8) return error.FormatMismatch;
            if (out == .f32) return error.EpilogueNotBuilt;
            const function = p.fp8_smallm orelse return error.SmallmUnavailable;
            return run(s, x, ldx, m, w, y, function, .{ .bm = 16, .bn = 128, .threads = 128, .shared = smallmSharedBytes() }, null);
        }
        const f = switch (w.mode) {
            .fp4 => if (out == .f32) p.fp4_f32 else p.fp4,
            .fp8 => if (out == .f32) return error.EpilogueNotBuilt else p.fp8,
            else => return error.FormatMismatch,
        };
        if (w.mode == .fp8 and tile == .lean and p.smallm_enabled and p.useSmallm(m, w)) {
            const function = p.fp8_smallm orelse return error.SmallmUnavailable;
            return run(s, x, ldx, m, w, y, function, .{ .bm = 16, .bn = 128, .threads = 128, .shared = smallmSharedBytes() }, null);
        }
        return run(s, x, ldx, m, w, y, f, .{ .bm = bm, .bn = bn, .threads = threads, .shared = sharedBytes(w.mode) }, null);
    }

    /// y [m, n] = bf16(silu(gate) * up) in one lean launch: two matmulTile()s then tf_q35_mlp_act's bytes (`rows`: P).
    pub fn swiglu(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, gate: qmmf.Weight, up: qmmf.Weight, y: u64, rows: u64) !void {
        if (!pairs(gate, up)) return error.FormatMismatch;
        return run(s, x, ldx, m, gate, y, p.lean_swiglu, p.leanShape(lean_bn / 2), .{ .w = up, .rows = rows });
    }

    /// Whether swiglu() takes this gate and up: both FP4 of one shape, whole 128-feature tiles.
    pub fn pairs(gate: qmmf.Weight, up: qmmf.Weight) bool {
        return gate.mode == .fp4 and up.mode == .fp4 and gate.n == up.n and gate.k == up.k and gate.npad == up.npad and
            gate.n % (lean_bn / 2) == 0;
    }

    fn leanShape(p: Prompt, columns: usize) Shape {
        return .{ .bm = lean_bm, .bn = columns, .threads = lean_threads, .shared = leanSharedBytes(), .blocks = p.sms, .lean = true };
    }

    const Shape = struct { bm: usize, bn: usize, threads: u32, shared: u32, blocks: usize = std.math.maxInt(usize), lean: bool = false };
    /// The lean pair's second weight and the device row count (prompt_lean's trailing arguments).
    const Pair = struct { w: qmmf.Weight, rows: u64 };

    fn run(s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, f: Function, t: Shape, pair: ?Pair) !void {
        const rows_t = (m + t.bm - 1) / t.bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (t.bm * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(y);
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        if (t.lean) { // prompt_lean's trailing arguments: the pair's up weight and row count, zeros for one product
            const two: Pair = pair orelse .{ .w = .{ .mode = .fp4, .codes = 0, .scales = 0, .scale = 0, .n = 0, .k = 0, .npad = 0 }, .rows = 0 };
            args.add(two.w.codes);
            args.add(two.w.scales);
            args.add(two.w.scale);
            args.add(two.rows);
        }
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(@min(t.blocks, rows_t * ((w.n + t.bn - 1) / t.bn))), .y = 1, .z = 1 },
            .block = .{ .x = t.threads, .y = 1, .z = 1 },
            .shared = t.shared,
        }, s, &args);
    }

    /// A BF16 weight in the lane's word order: the lane's K slices (qmmf.slices, pinned ones too), folded in order.
    fn matmulBf16(p: Prompt, s: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out) !void {
        const rows_t = (m + bm - 1) / bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, bm) * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scale);
        args.add(y);
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(qmmf.slices(w))));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(if (out == .f32) p.bf16_f32 else p.bf16, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + bn - 1) / bn)), .y = 1, .z = 1 },
            .block = .{ .x = bf16_threads, .y = 1, .z = 1 },
            .shared = bf16Shared(),
        }, s, &args);
    }
};

test "the prompt tile's shared bytes and instance names" {
    try std.testing.expectEqual(@as(u32, 41984), Prompt.sharedBytes(.fp4));
    try std.testing.expectEqual(@as(u32, 76848), Prompt.leanSharedBytes()); // 3 x (16384 + 8192 + 1024) + 48
    const lean = "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi2EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
    try std.testing.expectEqualStrings(lean, Prompt.lean_symbols[2]);
    try std.testing.expectEqual(@as(u32, 49152), Prompt.sharedBytes(.fp8)); // 2 x (16384 + 8192): no scale tile
    try std.testing.expectEqualStrings("_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii", Prompt.symbols[0]);
    try std.testing.expectEqualStrings(
        "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb1EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
        Prompt.symbols[2],
    );
    try std.testing.expectEqual(@as(u32, 20480), Prompt.smallmSharedBytes());
    try std.testing.expectEqualStrings("_ZN11tf_prompt1613prompt_kernelILi1ELi16ELi128ELi1ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii", Prompt.fp8_smallm_symbol);
}

test "FP8 small-row prompt dispatch matches its exact SM and shape boundaries" {
    var p: Prompt = undefined;
    p.capability = 120;
    p.sms = 82;
    const w: qmmf.Weight = .{ .mode = .fp8, .codes = 1, .scales = 0, .scale = 0.125, .n = 1024, .k = 5120, .npad = 1024 };
    for ([_]usize{1024}) |n| {
        var shape = w;
        shape.n = @intCast(n);
        for ([_]usize{ 17, 31, 32, 33, 63, 64, 65, 127, 128 }) |m|
            try std.testing.expect(p.useSmallm(m, shape));
    }
    for ([_]usize{ 0, 1, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1025, 2048 }) |n| {
        var shape = w;
        shape.n = @intCast(n);
        try std.testing.expect(!p.useSmallm(128, shape));
    }
    try std.testing.expect(!p.useSmallm(16, w));
    try std.testing.expect(!p.useSmallm(129, w));
    for ([_]u32{ 4992, 5248 }) |k| {
        var shape = w;
        shape.k = k;
        try std.testing.expect(!p.useSmallm(64, shape));
    }
    var wrong_mode = w;
    wrong_mode.mode = .fp4;
    try std.testing.expect(!p.useSmallm(64, wrong_mode));
    p.sms = 48;
    try std.testing.expect(!p.useSmallm(128, w));
    p.sms = 170;
    try std.testing.expect(!p.useSmallm(128, w));
    p.sms = 82;
    p.capability = 121;
    try std.testing.expect(!p.useSmallm(128, w));
    p.capability = 120;
    p.sms = 0;
    try std.testing.expect(!p.useSmallm(128, w));
}

test "word tiling reads each nibble where qmm.pack puts it" {
    const gpa = std.testing.allocator;
    const n = 130;
    const k = 128;
    const codes = try gpa.alloc(u8, n * k / 2);
    defer gpa.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 13 + 5);
    const out = try gpa.alloc(u32, padded(n) / 64 * (k / group) * 512);
    defer gpa.free(out);
    packWords(out, codes, n, k);
    // idx: v 1, lane 6, j 2, g 1, t 0 -> row 2 * 8 + 1 = 17; its nibble p 4 is input 64 + 32 + 2 * 2 + 1 = 101
    const idx = (((0 * 2 + 1) * 8 + 2) * 32 + 6) * 2 + 1;
    const byte = codes[17 * (k / 2) + 101 / 2];
    try std.testing.expectEqual(@as(u32, byte >> 4), (out[idx] >> 16) & 0xF);
    try std.testing.expectEqual(@as(u32, 0), out[((2 * 2 + 0) * 8 + 4) * 64]); // row 128 + 32 = 160: padding
}

test "scale tiles keep a column's four scales of each 64 inputs together" {
    const n = 2;
    const k = 128;
    var s: [n * k / 16]u8 = undefined;
    for (&s, 0..) |*b, i| b.* = @truncate(i + 1);
    var out: [128 * k / 16]u8 = undefined;
    packScales(&out, &s, n, k);
    try std.testing.expectEqual(s[1 * 8 + 4 + 2], out[((0 * 2 + 1) * 64 + 1) * 4 + 2]); // row 1, group 1, quarter 2
    try std.testing.expectEqual(@as(u8, 0), out[((0 * 2 + 0) * 64 + 5) * 4]); // row 5: padding
}

test "env defaults: TF_QMMF_PROMPT16_SMALLM is off unless set to 1" {
    const name = "TF_QMMF_PROMPT16_SMALLM";
    const saved = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = sys.env.setenv(name, v, 1);
        std.testing.allocator.free(v);
    } else {
        _ = sys.env.unsetenv(name);
    };
    _ = sys.env.unsetenv(name);
    try std.testing.expect(!try Prompt.smallmRequested());
    for ([_]struct { raw: [:0]const u8, on: bool }{ .{ .raw = "", .on = false }, .{ .raw = "0", .on = false }, .{ .raw = "1", .on = true } }) |c| {
        try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv(name, c.raw, 1));
        try std.testing.expectEqual(c.on, try Prompt.smallmRequested());
    }
    try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv(name, "2", 1));
    try std.testing.expectError(error.InvalidEnvironment, Prompt.smallmRequested());
}
