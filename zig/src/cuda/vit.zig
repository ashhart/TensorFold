//! Vision and audio towers' shared glue (vit.cu), torch Linears through cuBLASLt, and full attention over their rows.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const cublaslt = @import("cublaslt.zig");
const memory = @import("memory.zig");

const Driver = @import("driver.zig").Driver;
const Allocator = std.mem.Allocator;
const Stream = stream_.Stream;
const Args = launch_.Args;
const Linear = cublaslt.Linear;

const threads = 256; // vit.cu's NT
/// The widest LayerNorm row: NT * MAXE.
pub const norm_most = 8 * threads;
const workspace_bytes = 32 << 20;

/// What tf_vit_pointwise applies to a Linear's output: nothing, torch's tanh GELU, its exact (erf) GELU, or relu^2.
pub const Act = enum(i32) { none = 0, gelu_tanh = 1, gelu = 2, relu2 = 3 };

pub const Kernels = struct {
    mod: module.Module,
    layer_norm_fn: module.Function,
    layer_norm_wide_fn: module.Function,
    g4_qkv_fn: module.Function,
    g4_gelu_fn: module.Function,
    g4_pool_fn: module.Function,
    pointwise_fn: module.Function,
    pointwise_gamma_fn: module.Function,
    bias_fn: module.Function,
    bias_act_fn: module.Function,
    unshuffle_fn: module.Function,
    cast_fn: module.Function,
    position_fn: module.Function,
    conv_cols_fn: module.Function,
    conv_flatten_fn: module.Function,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try module.Module.load(d, kernels.vit);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .layer_norm_fn = try mod.function("tf_vit_layer_norm"),
            .layer_norm_wide_fn = try mod.function("tf_vit_layer_norm_wide"),
            .g4_qkv_fn = try mod.function("tf_vit_g4_qkv"),
            .g4_gelu_fn = try mod.function("tf_vit_g4_gelu_mul"),
            .g4_pool_fn = try mod.function("tf_vit_g4_pool"),
            .pointwise_fn = try mod.function("tf_vit_pointwise"),
            .pointwise_gamma_fn = try mod.function("tf_vit_pointwise_gamma"),
            .bias_fn = try mod.function("tf_vit_bias"),
            .bias_act_fn = try mod.function("tf_vit_bias_act"),
            .unshuffle_fn = try mod.function("tf_vit_unshuffle"),
            .cast_fn = try mod.function("tf_vit_cast"),
            .position_fn = try mod.function("tf_vit_position_add"),
            .conv_cols_fn = try mod.function("tf_vit_conv_cols"),
            .conv_flatten_fn = try mod.function("tf_vit_conv_flatten"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    /// y = LayerNorm(x) * w + b over rows up to 2048 wide.
    pub fn layerNorm(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
        if (width > norm_most) return error.RowShape;
        var a: Args = .{};
        for ([_]u64{ x, w, b, y }) |p| a.add(p);
        a.add(int(width));
        a.add(eps);
        try go(k.layer_norm_fn, s, rows, 1, &a);
    }

    /// layerNorm over rows up to 8192 wide (tf_vit_layer_norm_wide: the same sums, 32 values a thread).
    pub fn layerNormWide(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
        if (width > 4 * norm_most) return error.RowShape;
        var a: Args = .{};
        for ([_]u64{ x, w, b, y }) |p| a.add(p);
        a.add(int(width));
        a.add(eps);
        try go(k.layer_norm_wide_fn, s, rows, 1, &a);
    }

    /// Gemma 4's tower: qkv [P, 3 H D] in place, q and k RMSNorm and 2D RoPE (cos, sin [P, D]), v weightless; D <= 96.
    pub fn g4Qkv(k: *const Kernels, s: Stream, qkv: u64, qw: u64, kw: u64, cs: u64, sn: u64, rows: usize, heads: usize, dim: usize, eps: f32) !void {
        if (!g4QkvShape(heads, dim)) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ qkv, qw, kw, cs, sn }) |p| a.add(p);
        for ([_]usize{ rows, heads, dim }) |n| a.add(int(n));
        a.add(eps);
        try launch_.launch(k.g4_qkv_fn, .{ .grid = .{ .x = @intCast(rows * heads * 3), .y = 1, .z = 1 }, .block = .{ .x = 32 } }, s, &a);
    }

    /// out [count] = bf16(bf16(gelu_tanh(gate)) up), torch's GeGLU on bf16 rows.
    pub fn g4GeluMul(k: *const Kernels, s: Stream, gate: u64, up: u64, out: u64, count: usize) !void {
        var a: Args = .{};
        for ([_]u64{ gate, up, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        try go(k.g4_gelu_fn, s, blocks(count, threads), 1, &a);
    }

    /// out [gh gw / 9, C]: x [gh, gw, C]'s 3 x 3 block means, times sqrt(C), standardized by bias and scale.
    pub fn g4Pool(k: *const Kernels, s: Stream, x: u64, b: u64, scale: u64, out: u64, gh: usize, gw: usize, c: usize) !void {
        if (gh % 3 != 0 or gw % 3 != 0) return error.RowShape;
        var a: Args = .{};
        for ([_]u64{ x, b, scale, out }) |p| a.add(p);
        a.add(int(gw));
        a.add(int(c));
        a.add(@as(f32, @floatCast(@sqrt(@as(f64, @floatFromInt(c))))));
        try go(k.g4_pool_fn, s, gh * gw / 9, 1, &a);
    }

    /// o [count] = x (a Linear's bf16 output) through `act`, then plus r when given; x or r may be o.
    pub fn pointwise(k: *const Kernels, s: Stream, x: u64, r: ?u64, o: u64, count: usize, act: Act) !void {
        var a: Args = .{};
        for ([_]u64{ x, r orelse 0, o }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        a.add(@backingInt(act));
        try go(k.pointwise_fn, s, blocks(count, threads), 1, &a);
    }

    /// pointwise with a layer scale: o = bf16(r + bf16(gamma[i % width] act(x))), gamma bf16 [width].
    pub fn pointwiseGamma(k: *const Kernels, s: Stream, x: u64, r: ?u64, o: u64, count: usize, act: Act, gamma: u64, width: usize) !void {
        if (width == 0) return error.RowShape;
        var a: Args = .{};
        for ([_]u64{ x, r orelse 0, o }) |p| a.add(p);
        a.add(@as(i64, @intCast(count)));
        a.add(@backingInt(act));
        a.add(gamma);
        a.add(int(width));
        try go(k.pointwise_gamma_fn, s, blocks(count, threads), 1, &a);
    }

    /// o [rows, n] = bf16(acc + b), acc f32.
    pub fn bias(k: *const Kernels, s: Stream, acc: u64, b: u64, o: u64, rows: usize, n: usize) !void {
        var a: Args = .{};
        for ([_]u64{ acc, b, o }) |p| a.add(p);
        a.add(int(n));
        try go(k.bias_fn, s, rows, blocks(n, threads), &a);
    }

    /// o [rows, n] = bf16(act(bf16(acc + b)) + r), acc f32; r may be o.
    pub fn biasAct(k: *const Kernels, s: Stream, acc: u64, b: u64, r: ?u64, o: u64, rows: usize, n: usize, act: Act) !void {
        var a: Args = .{};
        for ([_]u64{ acc, b, r orelse 0, o }) |p| a.add(p);
        a.add(int(n));
        a.add(@backingInt(act));
        try go(k.bias_act_fn, s, rows, blocks(n, threads), &a);
    }

    /// y [h/2 * w/2, 4c] = the projector's pixel unshuffle of x [h * w, c], an even grid.
    pub fn unshuffle(k: *const Kernels, s: Stream, x: u64, y: u64, h: usize, w: usize, c: usize) !void {
        if (h % 2 != 0 or w % 2 != 0) return error.RowShape;
        var a: Args = .{};
        a.add(x);
        a.add(y);
        a.add(int(w));
        a.add(int(c));
        try go(k.unshuffle_fn, s, h * w / 4, 1, &a);
    }

    /// y [count] = bf16(x), x f32, rounded to nearest even.
    pub fn cast(k: *const Kernels, s: Stream, x: u64, y: u64, count: usize) !void {
        var a: Args = .{};
        a.add(x);
        a.add(y);
        a.add(@as(i64, @intCast(count)));
        try go(k.cast_fn, s, blocks(count, threads), 1, &a);
    }

    /// y [n fo to, ld]: the 3x3 stride-2 pad-1 conv taps of x [n, fi, ti, c] (channels last), zero past 9 c columns.
    pub fn convCols(k: *const Kernels, s: Stream, x: u64, y: u64, n: usize, fi: usize, ti: usize, c: usize, ld: usize) !void {
        if (ld < 9 * c or fi == 0 or ti == 0) return error.RowShape;
        var a: Args = .{};
        a.add(x);
        a.add(y);
        for ([_]usize{ fi, ti, c, ld }) |v| a.add(int(v));
        try go(k.conv_cols_fn, s, n * ((fi - 1) / 2 + 1) * ((ti - 1) / 2 + 1), blocks(ld, threads), &a);
    }

    /// y [n t, c f] = x [n, f, t, c] with each row's (f, c) block transposed: torch's flatten of a [c, f] conv row.
    pub fn convFlatten(k: *const Kernels, s: Stream, x: u64, y: u64, n: usize, f: usize, t: usize, c: usize) !void {
        var a: Args = .{};
        a.add(x);
        a.add(y);
        for ([_]usize{ f, t, c }) |v| a.add(int(v));
        try go(k.conv_flatten_fn, s, n * t, 1, &a);
    }

    /// o [h * w, c] = bf16(x + bf16(the table [side * side, c] resized to the longer side's square, y < h, x < w)).
    pub fn positionAdd(k: *const Kernels, s: Stream, x: u64, table: u64, o: u64, h: usize, w: usize, side: usize, c: usize) !void {
        var a: Args = .{};
        for ([_]u64{ x, table, o }) |p| a.add(p);
        for ([_]usize{ w, @max(h, w), side, c }) |n| a.add(int(n));
        try go(k.position_fn, s, h * w, 1, &a);
    }
};

fn int(x: usize) i32 {
    return @intCast(x);
}

fn g4QkvShape(heads: usize, dim: usize) bool {
    return heads > 0 and dim > 0 and dim <= 96 and dim % 4 == 0;
}

test "tower QKV rejects zero heads and dimensions before a launch" {
    for ([_]usize{ 0, 1, 3, 4, 72, 96, 100 }) |dim| {
        try std.testing.expectEqual(dim > 0 and dim <= 96 and dim % 4 == 0, g4QkvShape(16, dim));
        try std.testing.expect(!g4QkvShape(0, dim));
    }
}

fn blocks(n: usize, by: usize) usize {
    return (n + by - 1) / by;
}

fn go(f: module.Function, s: Stream, x: usize, y: usize, a: *Args) !void {
    if (x == 0) return;
    try launch_.launch(f, .{ .grid = .{ .x = @intCast(x), .y = @intCast(y), .z = 1 }, .block = .{ .x = threads } }, s, a);
}

/// torch Linears through cuBLASLt: a plan kept a shape, one workspace.
pub const Gemms = struct {
    gpa: Allocator,
    lt: cublaslt.Library,
    workspace: memory.DeviceBuffer,
    plans: std.AutoHashMapUnmanaged([3]u64, Linear) = .empty,

    pub fn init(gpa: Allocator, d: *const Driver) !Gemms {
        var lt = try cublaslt.Library.open();
        errdefer lt.close();
        return .{ .gpa = gpa, .lt = lt, .workspace = try memory.DeviceBuffer.alloc(d, workspace_bytes) };
    }

    pub fn deinit(g: *Gemms) void {
        var it = g.plans.valueIterator();
        while (it.next()) |l| l.deinit();
        g.plans.deinit(g.gpa);
        g.workspace.free();
        g.lt.close();
    }

    /// y [rows, n] = x [rows, k] . w [n, k]^T, f32 accumulation, `out` rows.
    pub fn run(g: *Gemms, s: Stream, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize, out: cublaslt.DataType) !void {
        try (try g.plan(rows, n, k, out, .none)).run(x, w, y, g.workspace.ptr, workspace_bytes, s.handle);
    }

    /// Whether the shape's own algorithm carries the bias in cuBLASLt's epilogue; else `linear` sums through f32.
    pub fn fused(g: *Gemms, rows: usize, n: usize, k: usize) !bool {
        return (try g.plan(rows, n, k, .bf16, .bias)).epilogue == .bias;
    }

    fn plan(g: *Gemms, rows: usize, n: usize, k: usize, out: cublaslt.DataType, epilogue: cublaslt.Epilogue) !*const Linear {
        const key = [3]u64{ rows, n, k | @as(u64, @intCast(@backingInt(out))) << 40 | @as(u64, @backingInt(epilogue)) << 48 };
        const got = try g.plans.getOrPut(g.gpa, key);
        if (!got.found_existing) got.value_ptr.* = Linear.initEpilogue(&g.lt, rows, n, k, out, workspace_bytes, epilogue) catch |e| {
            g.plans.removeByPtr(got.key_ptr);
            return e;
        };
        return got.value_ptr;
    }
};

/// y [rows, n] = bf16(x . w^T + b), the bias in cuBLASLt's epilogue, or else through f32 `acc` and tf_vit_bias.
pub fn linear(g: *Gemms, k: *const Kernels, s: Stream, acc: u64, x: u64, w: u64, b: u64, y: u64, rows: usize, n: usize, kk: usize) !void {
    const p = try g.plan(rows, n, kk, .bf16, .bias);
    if (p.epilogue == .bias) return p.runBias(x, w, b, y, g.workspace.ptr, workspace_bytes, s.handle);
    try g.run(s, x, w, acc, rows, n, kk, .f32);
    try k.bias(s, acc, b, y, rows, n);
}

/// out = bf16(act(bf16(x . w^T + b)) + r); y holds the intermediate only when the GEMM fuses bias.
pub fn linearAct(g: *Gemms, k: *const Kernels, s: Stream, acc: u64, x: u64, w: u64, b: u64, y: u64, rows: usize, n: usize, kk: usize, r: ?u64, out: u64, act: Act) !void {
    const p = try g.plan(rows, n, kk, .bf16, .bias);
    if (p.epilogue == .bias) {
        try p.runBias(x, w, b, y, g.workspace.ptr, workspace_bytes, s.handle);
        return k.pointwise(s, y, r, out, rows * n, act);
    }
    try g.run(s, x, w, acc, rows, n, kk, .f32);
    try k.biasAct(s, acc, b, r, out, rows, n, act);
}

/// prefill_attention.cu's full_kernel<D, WARPS, slots>, or vision_kernel<D, WARPS> without slots: 16 rows a warp.
const Full = struct {
    dim: usize,
    warps: u32,
    slots: u32 = 0,

    fn sym(comptime f: Full) [:0]const u8 {
        const p = "_ZN20tf_prefill_attention";
        const t = "EEEvPK13__nv_bfloat16PS1_iif";
        if (f.slots == 0) return std.fmt.comptimePrint(p ++ "13vision_kernelILi{d}ELi{d}" ++ t, .{ f.dim, f.warps });
        return std.fmt.comptimePrint(p ++ "11full_kernelILi{d}ELi{d}ELi{d}" ++ t, .{ f.dim, f.warps, f.slots });
    }

    fn rows(f: Full) usize {
        return 16 * f.warps;
    }

    fn smem(f: Full) u32 {
        if (f.slots == 0) return 2 * 2 * 64 * @as(u32, @intCast(f.dim / 8 + 1)) * 16;
        return f.slots * 32 * 16 * 16; // 72 pads to 80
    }
};

/// Full attention by head dim: Qwen3-ASR's 64, SigLIP2's 72, RADIO's 80 (full_kernel's bits), MOSS-Image's 128.
const fulls = [_]Full{
    .{ .dim = 64, .warps = 8 }, // Qwen3-ASR's audio tower and GLM-5.3-Flash's image tower
    .{ .dim = 72, .warps = 8, .slots = 8 },
    .{ .dim = 80, .warps = 8 },
    .{ .dim = 128, .warps = 8 },
};

/// Every row of a picture over every key (no mask), a block a head and 128 rows.
pub const Attention = struct {
    mod: module.Module,
    fns: [fulls.len]module.Function,
    pattn_g1_fn: module.Function = undefined,
    pattn_g4_fn: module.Function = undefined,
    pattn_rect_g1_fn: module.Function = undefined,

    const pattn_smem: u32 = 8 * 32 * 16 * 16;

    pub fn load(d: *const Driver) !Attention {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try module.Module.load(d, kernels.prefill_attention);
        errdefer mod.unload();
        var a: Attention = .{
            .mod = mod,
            .fns = undefined,
            .pattn_g1_fn = try mod.function("_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi1ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"),
            .pattn_g4_fn = try mod.function("_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"),
            .pattn_rect_g1_fn = try mod.function("_ZN20tf_prefill_attention17pattn_rect_kernelILi128ELi8ELi1ELi4EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix"),
        };
        try a.pattn_g1_fn.allowDynamicShared(pattn_smem);
        try a.pattn_g4_fn.allowDynamicShared(pattn_smem);
        try a.pattn_rect_g1_fn.allowDynamicShared(pattn_smem / 2);
        inline for (fulls, &a.fns) |f, *fn_| {
            fn_.* = try mod.function(comptime f.sym());
            try fn_.allowDynamicShared(f.smem());
        }
        return a;
    }

    pub fn unload(a: *Attention) void {
        a.mod.unload();
    }

    /// q, k, v heads of qkv [rows, 3 H D] bf16 -> out [rows, H D] bf16, scaled by `scale`.
    pub fn full(a: *const Attention, s: Stream, qkv: u64, out: u64, rows: usize, heads: usize, dim: usize, scale: f32) !void {
        const i = for (fulls, 0..) |f, i| {
            if (f.dim == dim) break i;
        } else return error.UnsupportedShape;
        if (rows == 0) return;
        const f = fulls[i];
        var args: Args = .{};
        args.add(qkv);
        args.add(out);
        for ([_]usize{ rows, heads }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(scale);
        const grid: launch_.Dim3 = .{ .x = @intCast(blocks(rows, f.rows())), .y = @intCast(heads) };
        try launch_.launch(a.fns[i], .{ .grid = grid, .block = .{ .x = 32 * f.warps }, .shared = f.smem() }, s, &args);
    }

    /// Causal D=128 FlashAttention over contiguous keys/values [p0 + w, hk, 128], G=1 (hpc=1) or G=4 (hpc=4).
    pub fn pattnCausal(a: *const Attention, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, w: usize, heads: usize, kv_heads: usize, scale: f32) !void {
        if (w == 0) return;
        const g = heads / kv_heads;
        if (heads % kv_heads != 0 or (g != 1 and g != 4)) return error.UnsupportedShape;
        const f = if (g == 1) a.pattn_g1_fn else a.pattn_g4_fn;
        const hpc: usize = if (g == 1) 1 else 4;
        const row_tile: usize = 16 * (8 / hpc);
        var args: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |ptr| args.add(ptr);
        for ([_]usize{ p0, w, heads, kv_heads, g }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(scale);
        args.add(@as(u64, 0));
        args.add(@as(i64, 0));
        const grid: launch_.Dim3 = .{ .x = @intCast(blocks(w, row_tile)), .y = @intCast(kv_heads * (g / hpc)) };
        try launch_.launch(f, .{ .grid = grid, .block = .{ .x = 256 }, .shared = pattn_smem }, s, &args);
    }

    /// Non-causal rectangular D=128 FlashAttention: w queries attend over p0 + w contiguous keys/values (G=1).
    pub fn pattnRect(a: *const Attention, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, w: usize, heads: usize, scale: f32) !void {
        if (w == 0) return;
        var args: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |ptr| args.add(ptr);
        for ([_]usize{ p0, w, heads, heads, 1 }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(scale);
        args.add(@as(u64, 0));
        args.add(@as(i64, 0));
        const grid: launch_.Dim3 = .{ .x = @intCast(blocks(w, 128)), .y = @intCast(heads) };
        try launch_.launch(a.pattn_rect_g1_fn, .{ .grid = grid, .block = .{ .x = 256 }, .shared = pattn_smem / 2 }, s, &args);
    }
};
