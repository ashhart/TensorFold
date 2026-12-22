//! The CUDA module owns a single record's BF16 rows until the joint head drains.
const std = @import("std");
const linux = @import("builtin").os.tag == .linux;
const Handle = *anyopaque;
const Create = *const fn () callconv(.c) ?Handle;
const Drop = *const fn (Handle) callconv(.c) void;
const Bind = *const fn (Handle, [*]const u8, i64, u64, [*]const usize, c_int, c_int, c_int) callconv(.c) c_int;
const Forward = *const fn (Handle, [*]const u32, i64, *u64, ?*anyopaque) callconv(.c) c_int;
const ForwardVision = *const fn (Handle, [*]const u32, i64, *u64, ?*anyopaque, u64, c_int, [*]const i32, c_int, c_int) callconv(.c) c_int;
const Abi = *const fn () callconv(.c) u32;
const Configure = *const fn (Handle, u32) callconv(.c) c_int;
const Copies = *const fn (Handle) callconv(.c) u32;
const Split = *const fn (Handle, c_int, c_int, *const anyopaque, ?*anyopaque) callconv(.c) c_int;
const Share = *const fn (Handle, c_int, c_int) callconv(.c) c_int;
const Env = *const fn (Handle, *Environment) callconv(.c) c_int;
const Finish = *const fn (Handle) callconv(.c) c_int;

/// What decides a rank's arithmetic besides the code and weights (`clef_environment`): library versions and the GPU.
pub const Environment = extern struct {
    runtime: c_int = 0,
    driver: c_int = 0, // the driver's CUDA API level (13000 for any 580), on purpose: the kernels are SASS, never JIT
    cublas: c_int = 0,
    cublaslt: c_int = 0,
    major: c_int = 0,
    minor: c_int = 0,
    sms: c_int = 0,
    l2: c_int = 0,
    device: [64]u8 = @splat(0),
};

/// The rank split a library is bound for (`--tp`, `--rank`): the fast tier's experts keep only this rank's share.
pub const Ranks = struct { rank: u32 = 0, world: u32 = 1 };

/// The opt-in fast tier's switches as the library's bits; all off keeps the exact path.
pub fn fastBits() !u32 {
    const env = @import("sys").environment;
    var bits: u32 = 0;
    switch (try env.read(u64, "TF_CLEF_FAST_EXPERTS", 0)) {
        0 => {},
        1 => bits |= 1,
        else => bits |= 1 | 16,
    }
    if (try env.read(bool, "TF_CLEF_FAST_ATTENTION", false)) bits |= 2;
    if (try env.read(bool, "TF_CLEF_FAST_DELTA", false)) bits |= 4;
    if (try env.read(bool, "TF_CLEF_FAST_MIX", false)) bits |= 8;
    // Bit 5, the opt-in token split, takes the fast experts; without it a split is the exact gather-based one.
    if (bits & 1 != 0 and try env.read(bool, "TF_CLEF_FAST_TOKEN_SPLIT", false)) bits |= 32;
    return bits;
}

pub const Precision = struct {
    lib: std.DynLib,
    ctx: Handle,
    forward: Forward,
    forward_vision: ?ForwardVision = null,
    drop: Drop,
    clear: Drop,
    rows: u64 = 0,
    /// The fast tier's bits this library was configured with (0: exact); every rank of a split must hold the same.
    fast: u32 = 0,
    /// The ranks this library splits each record over (`split`); 1 alone.
    world: u32 = 1,

    // Admission and attachment share the engine's selected expert layout, even if files change during load.
    pub fn admission(cap: usize, tfp6: bool, sm: ?u32, is_linux: bool) !u64 {
        if (tfp6) return 0;
        if (!is_linux or sm != 121) return error.ClefBf16RequiresSparkBuild;
        return bytes(cap);
    }

    pub fn validateRoute(tfp6: bool, loaded_tfp6: bool, loaded_bf16: bool) !void {
        if (tfp6 != loaded_tfp6 or tfp6 == loaded_bf16) return error.UnexpectedClefExpertLayout;
    }

    /// The library's ABI must be 3 (the split's Gather callback takes an exchange op since the token split).
    pub fn admitAbi(abi: ?Abi) !void {
        const f = abi orelse return error.IncompatibleClefPrecision;
        if (f() != 3) return error.IncompatibleClefPrecision;
    }

    // Keep the scratch and auxiliary bounds in sync with the CUDA module.
    const max_aux_bytes: u64 = 256 << 20;
    pub fn bytes(cap: usize) !u64 {
        if (cap == 0 or cap > 8192) return error.UnsupportedClefCapacity;
        return max_aux_bytes + (96 << 20) + cap * ((192 + 4) << 10);
    }

    // The sparse index budget counts tokens, in 512 groups of four.
    fn validateModel(c: anytype) !void {
        if (c.layers != 40 or c.hidden != 2048 or c.vocab != 248320 or c.quant.mode != .bf16) return error.UnexpectedClefModel;
        if (c.experts != 256 or c.top_k != 8 or c.intermediate != 512) return error.UnexpectedClefModel;
        if (c.streams != 4 or c.lowrank != 256 or c.eps != 1e-6 or c.norm_weights != .hf_gamma) return error.UnexpectedClefModel;
        if (c.heads != 16 or c.kv_heads != 2 or c.head_dim != 256 or c.rotary != 64 or c.theta != 10000000) return error.UnexpectedClefModel;
        if (c.index_heads != 4 or c.index_dim != 128 or c.index_ratio != 4 or c.index_budget != 2048) return error.UnexpectedClefModel;
        if (c.key_heads != 16 or c.value_heads != 32 or c.key_dim != 128 or c.value_dim != 128 or c.conv != 4 or c.gate != .sigmoid) return error.UnexpectedClefModel;
        if (c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or c.ple_eos != 248044) return error.UnexpectedClefModel;
        if (c.ngram != 3 or c.ngram_heads != 8 or c.ngram_parts != 128) return error.UnexpectedClefModel;
        for (c.kinds[0..c.layers], 0..) |kind, i| {
            if ((kind == .indexed_attention) != (i % 4 == 3)) return error.UnexpectedClefModel;
        }
    }

    fn expertLayer(key: []const u8, end: usize) !usize {
        const prefix = "layers.";
        if (!std.mem.startsWith(u8, key, prefix) or end <= prefix.len or end > key.len) return error.InvalidExpertWeight;
        const digits = key[prefix.len..end];
        if (digits.len > 2 or (digits.len == 2 and digits[0] == '0')) return error.InvalidExpertWeight;
        for (digits) |d| if (!std.ascii.isDigit(d)) return error.InvalidExpertWeight;
        return std.fmt.parseInt(usize, digits, 10);
    }

    pub fn init(path: []const u8, e: anytype, ranks: Ranks) !Precision {
        if (!linux) return error.ClefBf16RequiresSparkBuild;
        if (!std.fs.path.isAbsolute(path)) return error.ExpectedAbsoluteClefPrecisionPath;
        const prefix = "model.language_model.";
        if (e.reader.lazy) return error.UnexpectedClefModel;
        try validateModel(&e.c);
        const experts = e.gpu.safetensors_moe orelse return error.NoBf16Experts;
        var lib = try std.DynLib.open(path);
        errdefer lib.close();
        try admitAbi(lib.lookup(Abi, "clef_precision_abi"));
        const create = lib.lookup(Create, "clef_create") orelse return error.IncompatibleClefPrecision;
        const bind = lib.lookup(Bind, "clef_bind") orelse return error.IncompatibleClefPrecision;
        const forward = lib.lookup(Forward, "clef_forward") orelse return error.IncompatibleClefPrecision;
        const drop = lib.lookup(Drop, "clef_drop") orelse return error.IncompatibleClefPrecision;
        const clear = lib.lookup(Drop, "clef_clear") orelse return error.IncompatibleClefPrecision;
        const ctx = create() orelse return error.OutOfMemory;
        errdefer drop(ctx);
        const fast = try fastBits();
        if (fast != 0) {
            const configure = lib.lookup(Configure, "clef_configure") orelse return error.IncompatibleClefPrecision;
            if (configure(ctx, fast) != 0) return error.PrecisionBindFailed;
            std.log.info("Clef-2 fast tier {x}: approximate, outside the exact receipts", .{fast});
            if (ranks.world > 1) {
                const share = lib.lookup(Share, "clef_share") orelse return error.IncompatibleClefPrecision;
                if (share(ctx, @intCast(ranks.rank), @intCast(ranks.world)) != 0) return error.PrecisionBindFailed;
            }
        }
        // A library that keeps its own copies of the routed experts lets the engine free its BF16 originals.
        const copies = if (lib.lookup(Copies, "clef_copies_experts")) |f| f(ctx) == 1 else false;

        var copied: u64 = 0;
        for (e.reader.header.keys()) |name| {
            if (!std.mem.startsWith(u8, name, prefix)) continue;
            const key = name[prefix.len..];
            const t = try e.reader.get(name);
            const dtype: c_int = switch (t.dtype) {
                .bf16 => 0,
                .f32 => 1,
                .i64 => 2,
                .i32 => 3,
                else => return error.UnsupportedClefDtype,
            };
            // Only transformed parameters need a separate copy of the original values.
            var location: c_int = 3;
            var ptr: u64 = @intFromPtr(t.bytes.ptr);
            if (std.mem.eql(u8, key, "embed_tokens.weight") or std.mem.indexOf(u8, key, "ngram_embedding.shard_") != null) {
                location = 0;
            } else if (std.mem.indexOf(u8, key, ".mlp.experts.")) |end| {
                const li = try expertLayer(key, end);
                if (li >= experts.layers.len or t.rank != 3 or t.dtype != .bf16) return error.InvalidExpertWeight;
                const l = experts.layers[li];
                const b = if (std.mem.endsWith(u8, key, "gate_up_proj")) l.up else if (std.mem.endsWith(u8, key, "down_proj")) l.down else return error.InvalidExpertWeight;
                if (t.bytes.len != b.len or l.view.format != .bf16) return error.InvalidExpertWeight;
                location = if (experts.row_major) 1 else 2;
                ptr = b.ptr;
            } else if (t.dtype == .bf16 and t.rank == 2 and std.mem.endsWith(u8, name, ".weight")) {
                if (e.model.weights.matrices.get(name[0 .. name.len - 7])) |mat| {
                    if (mat.params.format != .bf16 or mat.weight.len != t.bytes.len) return error.InvalidProjectionWeight;
                    location = 1;
                    ptr = mat.weight.ptr;
                }
            }
            if (t.rank == 0 or t.rank > 4 or t.bytes.len == 0) return error.InvalidPrecisionTensor;
            if (location == 3) {
                if (t.bytes.len > max_aux_bytes - copied) return error.UnexpectedClefWeightLayout;
                copied += t.bytes.len;
            }
            if (bind(ctx, key.ptr, @intCast(key.len), ptr, &t.shape, t.rank, dtype, location) != 0) return error.PrecisionBindFailed;
            if (copies) if (std.mem.indexOf(u8, key, ".mlp.experts.")) |end| {
                const l = &experts.layers[try expertLayer(key, end)];
                const b = if (std.mem.endsWith(u8, key, "gate_up_proj")) &l.up else &l.down;
                const d = b.d;
                b.free();
                b.* = .{ .d = d, .ptr = 0, .len = 0 };
            };
        }
        // Optional, so an ABI-3 library without it still loads: it faults the host tables in after binding.
        if (lib.lookup(Finish, "clef_finish_bind")) |finish| if (finish(ctx) != 0) return error.PrecisionBindFailed;
        return .{ .ctx = ctx, .lib = lib, .forward = forward, .drop = drop, .clear = clear, .fast = fast };
    }

    pub fn deinit(self: *Precision) void {
        self.drop(self.ctx);
        if (linux) self.lib.close();
        self.* = undefined;
    }
    /// Two or four ranks (`clef_ranks.zig`): each forward runs this rank's share and gathers rows through `gather`.
    pub fn split(self: *Precision, rank: u32, world: u32, gather: *const anyopaque, ctx: *anyopaque) !void {
        if (!linux) return error.ClefBf16RequiresSparkBuild;
        const f = self.lib.lookup(Split, "clef_split") orelse return error.IncompatibleClefPrecision;
        if (f(self.ctx, @intCast(rank), @intCast(world), gather, ctx) != 0) return error.PrecisionSplitFailed;
        self.world = world;
    }
    /// The library's CUDA runtime, driver, cuBLAS and cublasLt versions and its GPU, for the ranks' handshake.
    pub fn environment(self: *Precision) !Environment {
        if (!linux) return error.ClefBf16RequiresSparkBuild;
        const f = self.lib.lookup(Env, "clef_environment") orelse return error.IncompatibleClefPrecision;
        var e: Environment = .{};
        if (f(self.ctx, &e) != 0) return error.PrecisionEnvironmentFailed;
        return e;
    }
    pub fn release(self: *Precision) void {
        self.clear(self.ctx);
        self.rows = 0;
    }
    pub fn run(self: *Precision, ids: []const u32) !void {
        if (self.rows != 0) return error.BusyClefPrecision;
        // 1: refused alike on every rank before their exchanges part (bad ids, router scores); anything else failed.
        const status = self.forward(self.ctx, ids.ptr, @intCast(ids.len), &self.rows, null);
        if (status == 0 and self.rows != 0) return;
        // A split's failure is not drained (a wedged exchange never ends): the caller ends every rank instead.
        if (status == 1 or self.world == 1) self.release();
        return if (status == 1) error.ClefRecordRefused else error.PrecisionForwardFailed;
    }

    pub fn bindVision(self: *Precision) !void {
        if (!linux) return error.ClefBf16RequiresSparkBuild;
        self.forward_vision = self.lib.lookup(ForwardVision, "clef_forward_vision_v1") orelse return error.Clef2VisionLibraryRequired;
    }

    // The image tower packs all its rows side by side. Only the corresponding pad runs may consume them.
    fn visionRows(ids: []const u32, v: anytype) !c_int {
        if (ids.len > 8192 or v.spans.len == 0 or v.rows.ptr == 0 or v.rows.ptr % 2 != 0) return error.InvalidClefVision;
        if (v.frame_end >= ids.len or v.pos3.len != @as(usize, v.frame_end) * 3) return error.InvalidClefVision;
        const next = @as(i64, v.frame_end) + v.delta;
        if (next <= 0 or v.delta > 0) return error.InvalidClefVision;
        for (v.pos3) |x| if (x < 0 or x >= next) return error.InvalidClefVision;
        var used: usize = 0;
        var end: usize = 0;
        for (v.spans) |s| {
            if (s.at <= end or s.at >= ids.len or s.n == 0 or s.n >= ids.len - s.at or s.row != used) return error.InvalidClefVision;
            if (ids[s.at - 1] != 248053 or ids[s.at + s.n] != 248054) return error.InvalidClefVision;
            const pad = ids[s.at];
            if (pad != 248056 and pad != 248057) return error.InvalidClefVision;
            for (ids[s.at..][0..s.n]) |id| if (id != pad) return error.InvalidClefVision;
            end = s.at + s.n;
            used += s.n;
        }
        const pads = std.mem.countScalar(u32, ids, 248056) + std.mem.countScalar(u32, ids, 248057);
        if (end != v.frame_end or v.rows.len < used * 4096 or pads != used) return error.InvalidClefVision;
        return @intCast(used);
    }

    pub fn runVision(self: *Precision, ids: []const u32, v: anytype) !void {
        if (self.rows != 0) return error.BusyClefPrecision;
        const forward = self.forward_vision orelse return error.IncompatibleClefPrecision;
        const count = try visionRows(ids, v);
        errdefer self.release();
        if (forward(self.ctx, ids.ptr, @intCast(ids.len), &self.rows, null, v.rows.ptr, count, v.pos3.ptr, @intCast(v.frame_end), v.delta) != 0 or self.rows == 0)
            return error.PrecisionForwardFailed;
    }
};

test "Clef-2 excludes the Spark library loader on other operating systems" {
    if (!linux) try std.testing.expectError(error.ClefBf16RequiresSparkBuild, Precision.init("libclef_cuda.so", {}, .{}));
}

test "Clef-2 image rows match each framed pad run, their device buffer and their positions" {
    const Span = struct { at: u32, n: u32, row: u32 };
    var spans = [_]Span{ .{ .at = 1, .n = 4, .row = 0 }, .{ .at = 7, .n = 1, .row = 4 } };
    var ids = [_]u32{ 248053, 248056, 248056, 248056, 248056, 248054, 248053, 248056, 248054, 198 };
    var pos = [_]i32{ 0, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5 };
    var v: struct {
        rows: struct { ptr: u64, len: usize },
        spans: []const Span,
        pos3: []const i32,
        frame_end: u32,
        delta: i32,
    } = .{ .rows = .{ .ptr = 4096, .len = 5 * 4096 }, .spans = &spans, .pos3 = &pos, .frame_end = 8, .delta = -2 };
    try std.testing.expectEqual(@as(c_int, 5), try Precision.visionRows(&ids, v));
    const reject = std.testing.expectError;
    const invalid = error.InvalidClefVision;
    var stale: Precision = .{ .lib = undefined, .ctx = undefined, .forward = undefined, .drop = undefined, .clear = undefined };
    try std.testing.expect(stale.forward_vision == null);
    if (!linux) try reject(error.ClefBf16RequiresSparkBuild, stale.bindVision());
    try reject(error.IncompatibleClefPrecision, stale.runVision(&ids, v));
    stale.rows = 1;
    try reject(error.BusyClefPrecision, stale.runVision(&ids, v));
    ids[7] = 248057;
    try std.testing.expectEqual(@as(c_int, 5), try Precision.visionRows(&ids, v));
    ids[3] = 248057;
    try reject(invalid, Precision.visionRows(&ids, v));
    ids[3] = 248056;
    v.rows.len -= 1;
    try reject(invalid, Precision.visionRows(&ids, v));
    v.rows.len += 1;
    spans[1].row = 3;
    try reject(invalid, Precision.visionRows(&ids, v));
    spans[1].row = 4;
    spans[1].n = std.math.maxInt(u32);
    try reject(invalid, Precision.visionRows(&ids, v));
    spans[1].n = 1;
    ids[9] = 248056;
    try reject(invalid, Precision.visionRows(&ids, v));
    ids[9] = 248057;
    try reject(invalid, Precision.visionRows(&ids, v));
    ids[9] = 198;
    pos[23] = 6;
    try reject(invalid, Precision.visionRows(&ids, v));
    pos[23] = 5;
    v.pos3 = pos[0..23];
    try reject(invalid, Precision.visionRows(&ids, v));
}

test "Clef-2 admission covers fixed costs and per-token scratch through the largest record" {
    try std.testing.expectError(error.UnsupportedClefCapacity, Precision.bytes(0));
    try std.testing.expectEqual(@as(u64, (352 << 20) + (196 << 10)), try Precision.bytes(1));
    try std.testing.expectEqual(@as(u64, 1920 << 20), try Precision.bytes(8192));
    try std.testing.expectError(error.UnsupportedClefCapacity, Precision.bytes(8193));
    try std.testing.expectError(error.UnsupportedClefCapacity, Precision.bytes(std.math.maxInt(usize)));
}

test "Clef-2 expert names require a canonical layer number before the expert suffix" {
    const suffix = ".mlp.experts.gate_up_proj";
    try std.testing.expectEqual(@as(usize, 0), try Precision.expertLayer("layers.0" ++ suffix, "layers.0".len));
    try std.testing.expectEqual(@as(usize, 39), try Precision.expertLayer("layers.39" ++ suffix, "layers.39".len));
    inline for (.{ "x", "layers", "layers.", "blocks.1", "layers.01", "layers.+1", "layers.1a", "layers.111" }) |stem| {
        try std.testing.expectError(error.InvalidExpertWeight, Precision.expertLayer(stem ++ suffix, stem.len));
    }
    try std.testing.expectError(error.InvalidExpertWeight, Precision.expertLayer("layers.0", 9));
}

test "Clef-2 rejects incompatible geometry and same-shape changes to the computation" {
    // Keep the CUDA admission test runnable without loading the Qwen4 module or the GPU library.
    const Config = struct {
        layers: usize = 40,
        hidden: usize = 2048,
        vocab: usize = 248320,
        quant: struct { mode: enum { bf16, exl3 } = .bf16 } = .{},
        experts: usize = 256,
        top_k: usize = 8,
        intermediate: usize = 512,
        streams: usize = 4,
        lowrank: usize = 256,
        eps: f32 = 1e-6,
        norm_weights: enum { hf_gamma, scale } = .hf_gamma,
        heads: usize = 16,
        kv_heads: usize = 2,
        head_dim: usize = 256,
        rotary: usize = 64,
        theta: f64 = 10000000,
        index_heads: usize = 4,
        index_dim: usize = 128,
        index_ratio: usize = 4,
        index_budget: usize = 2048,
        key_heads: usize = 16,
        value_heads: usize = 32,
        key_dim: usize = 128,
        value_dim: usize = 128,
        conv: usize = 4,
        gate: enum { sigmoid, silu } = .sigmoid,
        ple_count: usize = 1,
        ple: [40]bool = @splat(false),
        ple_dim: usize = 2048,
        ple_conv: usize = 4,
        ple_eos: u32 = 248044,
        ngram: usize = 3,
        ngram_heads: usize = 8,
        ngram_parts: usize = 128,
        kinds: [40]enum { linear_attention, indexed_attention } = @splat(.linear_attention),
    };
    var valid: Config = .{};
    valid.ple[1] = true;
    for (0..10) |i| valid.kinds[4 * i + 3] = .indexed_attention;
    try Precision.validateModel(&valid);
    inline for (.{ "layers", "hidden", "top_k", "streams", "kv_heads", "rotary", "index_ratio", "index_budget", "key_heads", "ple_eos", "ngram_heads" }) |field| {
        var changed = valid;
        @field(changed, field) += 1;
        try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&changed));
    }
    var c = valid;
    c.eps = 1e-5;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    c.theta = 1000000;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    c.gate = .silu;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    c.norm_weights = .scale;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    c.quant.mode = .exl3;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    c.ple[1] = false;
    c.ple[2] = true;
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
    c = valid;
    std.mem.swap(@TypeOf(c.kinds[0]), &c.kinds[38], &c.kinds[39]);
    try std.testing.expectError(error.UnexpectedClefModel, Precision.validateModel(&c));
}

test "Clef BF16 never falls back to chunked decisions on an unqualified build or a changed layout" {
    const expect = std.testing;
    try expect.expectEqual(try Precision.bytes(8192), try Precision.admission(8192, false, 121, true));
    try expect.expectError(error.ClefBf16RequiresSparkBuild, Precision.admission(8192, false, null, true));
    try expect.expectError(error.ClefBf16RequiresSparkBuild, Precision.admission(8192, false, 120, true));
    try expect.expectError(error.ClefBf16RequiresSparkBuild, Precision.admission(8192, false, 121, false));
    try expect.expectEqual(@as(u64, 0), try Precision.admission(8192, true, null, true));
    try Precision.validateRoute(false, false, true);
    try Precision.validateRoute(true, true, false);
    try expect.expectError(error.UnexpectedClefExpertLayout, Precision.validateRoute(false, true, false));
    try expect.expectError(error.UnexpectedClefExpertLayout, Precision.validateRoute(true, false, true));
    try expect.expectError(error.UnexpectedClefExpertLayout, Precision.validateRoute(false, false, false));
    try expect.expectError(error.UnexpectedClefExpertLayout, Precision.validateRoute(true, true, true));
}

test "Clef-2 refuses a library of another ABI: 2 (before the Gather op), a newer one, or none" {
    const fake = struct {
        fn two() callconv(.c) u32 {
            return 2;
        }
        fn three() callconv(.c) u32 {
            return 3;
        }
        fn four() callconv(.c) u32 {
            return 4;
        }
    };
    try std.testing.expectError(error.IncompatibleClefPrecision, Precision.admitAbi(&fake.two));
    try std.testing.expectError(error.IncompatibleClefPrecision, Precision.admitAbi(&fake.four));
    try std.testing.expectError(error.IncompatibleClefPrecision, Precision.admitAbi(null));
    try Precision.admitAbi(&fake.three);
}
