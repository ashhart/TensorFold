//! Nanbeige4.3-3B on GB10: two passes over shared weights and independent paged KV slots.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const c = @import("config.zig");
const weights = @import("weights.zig");

const R = @This();
const P = *const dense.Pass(R);
const N = dense.Native(R);
pub const native = struct {
    pub const model_type = N.model_type;
    pub const formats = N.formats;
    pub const default_context = N.default_context;
    pub const max_segments = N.max_segments;
    pub const prompt_rows = N.prompt_rows;
    pub const window_rows = N.window_rows;
    pub const explains_open = N.explains_open;
    pub const takes_drafter = N.takes_drafter;
    pub const drafter_refusal = N.drafter_refusal;
    pub const reasoning = N.reasoning;
    pub const reasoning_optional = R.reasoning_optional;
    pub const Options = N.Options;
    pub const Loaded = N.Loaded;
    pub const Room = N.Room;
    pub const open = N.open;
    pub const textWeightBytes = N.textWeightBytes;
    pub const attach = N.attach;
    pub const fits = N.fits;
    pub const ledgerPool = N.ledgerPool;
    pub const explain = N.explain;

    const States = dense.backend.Dense(R).Snapshots;
    pub const snap_bytes = States.bytes;
    pub const snap_save = States.saveOpaque;
    pub const snap_restore = States.restoreOpaque;
    pub const snap_drop = States.dropOpaque;
    pub const kept_view = States.View;
};
pub const keeps_copied_prefixes = true;
pub const name = "Nanbeige4.3-3B";
pub const model_type = "nanbeige";
pub const formats: []const []const u8 = &.{"bf16"};
pub const default_context: i64 = c.context_limit;
pub const reasoning = true;
pub const reasoning_optional = true;
pub const Weights = weights.Weights;
pub const load = weights.load;
pub const weightBytes = weights.weightBytes;

pub fn admitDevice(ctx: *const cuda.Context, context: usize) !void {
    if (context > c.context_limit) return error.NanbeigeContext;
    if (try ctx.attribute(.compute_capability_major) != 12 or
        try ctx.attribute(.compute_capability_minor) != 1)
        return error.NanbeigeRequiresGB10;
}

pub const Kernels = struct {
    mod: cuda.Module,
    rope: cuda.Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(ctx.d, cuda.kernels.dots_mocr);
        errdefer mod.unload();
        return .{ .mod = mod, .rope = try mod.function("tf_dense_qkv_rope_128") };
    }

    pub fn deinit(k: *Kernels) void {
        k.mod.unload();
    }

    fn rotate(k: *const Kernels, p: P) !void {
        const x = p.m.s;
        var args: cuda.Args = .{};
        for ([_]u64{ x.acc, p.m.inv, x.pos, x.q, x.kv }) |v| args.add(v);
        args.add(@as(c_int, c.heads));
        args.add(@as(c_int, c.kv_heads));
        try cuda.launch.launch(k.rope, .{
            .grid = .{ .x = @intCast(p.rows), .y = c.heads + 2 * c.kv_heads, .z = 1 },
            .block = .{ .x = c.head_dim / 2 },
        }, p.s, &args);
    }
};

// The author's eager CPU rotary frequencies at the pinned revision, stored as IEEE FP32 words.
const inv_freq: [c.head_dim / 2]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var out: [c.head_dim / 2]f32 = undefined;
    var words = std.mem.tokenizeScalar(u8, @embedFile("rope_inv_freq.txt"), '\n');
    for (&out) |*value| value.* = @bitCast(std.fmt.parseInt(u32, words.next().?, 0) catch unreachable);
    if (words.next() != null) @compileError("too many Nanbeige rotary frequencies");
    break :blk out;
};

pub fn geometry(a: std.mem.Allocator, io: std.Io, dir: []const u8) !dense.Geometry {
    try c.read(a, io, dir);
    return .{
        .hidden = c.hidden,
        .layers = c.physical_layers * c.passes,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .eps = c.eps,
        .context = c.context_limit,
        .acc = c.q_width + 2 * c.kv_width,
        .wide = 2 * c.intermediate,
        .mid = c.intermediate,
        .theta = c.theta,
        .inv_freq = &inv_freq,
    };
}

pub fn embed(p: P) !void {
    try p.k.embed.bf16(p.s, p.m.s.ids, p.w.embed, p.m.s.h, p.rows, p.g.hidden);
    try p.tap("embedding", p.m.s.h, p.g.hidden);
}

pub fn layer(p: P, slot: usize) !void {
    const x = p.m.s;
    const physical = slot % c.physical_layers;
    const w = p.w.layers[physical];
    if (slot == c.physical_layers) {
        try p.norm(x.r, p.w.norm);
        try p.tap("pass0.final_norm", x.x, c.hidden);
        const d = p.m.d;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(x.h, x.x, p.rows * c.hidden * 2, p.s.handle), "cuMemcpyDtoDAsync");
    }
    try p.norm(if (physical == 0) null else x.r, w.ln1);
    try tapLayer(p, "input_norm", slot, x.x, c.hidden);
    try p.projectF32(w.qkv, x.x, x.acc);
    try p.own.rotate(p);
    try tapLayer(p, "q", slot, x.q, c.q_width);
    try tapLayer(p, "kv", slot, x.kv, 2 * c.kv_width);
    try p.attend(slot, x.q, x.kv, x.y);
    try tapLayer(p, "attention.context", slot, x.y, c.q_width);
    try p.project(w.o, x.y, x.r);
    try tapLayer(p, "attention.output", slot, x.r, c.hidden);
    try p.norm(x.r, w.ln2);
    try tapLayer(p, "post_attention_norm", slot, x.x, c.hidden);
    try p.project(w.gate_up, x.x, x.wide);
    try p.siluMul(x.wide, x.y, c.intermediate);
    try p.project(w.down, x.y, x.r);
    try tapLayer(p, "mlp", slot, x.r, c.hidden);
}

fn tapLayer(p: P, stage: []const u8, slot: usize, ptr: u64, width: usize) !void {
    if (p.taps == null) return;
    const l = slot % c.physical_layers;
    if (l != 0 and l != c.physical_layers - 1) return;
    var key: [64]u8 = undefined;
    const label = try std.fmt.bufPrint(&key, "pass{d}.layer{d}.{s}", .{ slot / c.physical_layers, l, stage });
    try p.tap(label, ptr, width);
}

pub fn final(p: P) !void {
    try p.norm(p.m.s.r, p.w.norm);
    try p.tap("pass1.final_norm", p.m.s.x, c.hidden);
}

pub fn head(w: *const Weights) cuda.qmmf.Weight {
    return w.head;
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NanbeigeRequiresGB10 => "Nanbeige4.3-3B on CUDA requires a GB10 (sm_121)",
        error.NanbeigeContext => "Nanbeige4.3-3B on CUDA supports --context up to 8192",
        error.NanbeigeRequiresBf16 => "Nanbeige4.3-3B on CUDA requires the publisher's BF16 text checkpoint",
        error.BadNanbeigeConfig, error.UnsupportedNanbeigeConfig => "expected the official Nanbeige4.3-3B two-pass config",
        error.NanbeigeExtraTensors, error.UnexpectedTensor, error.MissingTensor => "expected the 201 tensors of the official Nanbeige4.3-3B BF16 text checkpoint",
        else => null,
    };
}

test "Nanbeige opens the 48/8 GQA-6 shape with 44 logical slots and a BF16-only native manifest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const text = @embedFile("config_fixture.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const g = try geometry(a, io, dir);
    const shape = try dense.recipe.attentionShape(g);
    try std.testing.expectEqual(@as(usize, 44), g.layers);
    try std.testing.expectEqual(@as(usize, 8192), g.acc);
    try std.testing.expectEqual(@as(usize, 64), shape.rows);
    try std.testing.expectEqual(@as(usize, 24), shape.grid_y);
    try std.testing.expectEqual(@as(u32, 65536), shape.shared);
    try std.testing.expectEqual(@as(i64, 8192), native.default_context);
    try std.testing.expectError(error.NoSafetensors, weightBytes(a, io, dir));
    try std.testing.expect(native.reasoning and native.reasoning_optional);
    try std.testing.expectEqualStrings("bf16", native.formats[0]);
    const wrong_loops = try std.mem.replaceOwned(u8, a, text, "\"num_loops\": 2", "\"num_loops\": 1");
    defer a.free(wrong_loops);
    try std.testing.expectError(error.UnsupportedNanbeigeConfig, c.admit(a, wrong_loops));
}
