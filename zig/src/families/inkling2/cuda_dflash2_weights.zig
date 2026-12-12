//! Validated BF16 model.safetensors upload for Inkling2 Mini's external DFlash2 drafter.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("cuda_dflash2_config.zig");
pub const tensor_count = 6 + 15 * cfg.layers_n;

pub fn tensorCount(n_layers: usize) usize {
    return 6 + 15 * n_layers;
}

pub const Conv = struct { base: u64 = 0, proj: u64 = 0 };

pub const Layer = struct {
    in_norm: u64 = 0,
    post_norm: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    o_proj: u64 = 0,
    gate_proj: u64 = 0,
    up_proj: u64 = 0,
    down_proj: u64 = 0,
    attn_conv: Conv = .{},
    mlp_conv: Conv = .{},
};

pub const Weights = struct {
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    fc: u64 = 0,
    hidden_norm: u64 = 0,
    norm: u64 = 0,
    hidden_proj: u64 = 0,
    pred_cb: u64 = 0,
    succ_cb: u64 = 0,
    layers: [cfg.max_layers]Layer = @splat(.{}),
    n_layers: usize = cfg.layers_n,

    pub fn activeLayers(w: *const Weights) []const Layer {
        return w.layers[0..w.n_layers];
    }

    pub fn deinit(w: *Weights) void {
        w.arena.free();
        w.* = undefined;
    }

    fn alloc(w: *Weights, len: usize) !u64 {
        const at = std.mem.alignForward(usize, w.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > w.arena.len) return error.DFlash2WeightsOverflow;
        w.used = end;
        return w.arena.ptr + at;
    }

    fn put(w: *Weights, bytes: []const u8) !u64 {
        const ptr = try w.alloc(bytes.len);
        try w.arena.upload(ptr - w.arena.ptr, bytes);
        return ptr;
    }

    fn tensor(w: *Weights, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !u64 {
        var name: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&name, fmt, args);
        return w.put((try ck.expect(text, .bf16, dims)).bytes);
    }

    /// All drafter tensors occupy one arena, with each tensor's start 256-byte aligned.
    fn checkpointBytes(ck: *const core.Checkpoint) !usize {
        var total: usize = 0;
        for (ck.files.items) |file| for (file.names.values()) |entry| {
            const padded = std.mem.alignForward(usize, entry.end - entry.begin, 256);
            total = try std.math.add(usize, total, padded);
        };
        return total;
    }

    pub fn load(d: *const cuda.Driver, ck: *core.Checkpoint, n_layers: usize) !Weights {
        if (n_layers == 0 or n_layers > cfg.max_layers) return error.UnsupportedDFlash2Config;
        const total = try checkpointBytes(ck);
        var w: Weights = .{ .arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256)), .n_layers = n_layers };
        errdefer w.deinit();
        w.fc = try w.tensor(ck, "fc.weight", .{}, &.{ cfg.hidden, 4 * cfg.hidden });
        w.hidden_norm = try w.tensor(ck, "hidden_norm.weight", .{}, &.{cfg.hidden});
        w.norm = try w.tensor(ck, "norm.weight", .{}, &.{cfg.hidden});
        w.hidden_proj = try w.tensor(ck, "candidate_selector.hidden_projection.weight", .{}, &.{ cfg.rank, cfg.hidden });
        w.pred_cb = try w.tensor(ck, "candidate_selector.predecessor_codebook", .{}, &.{ cfg.padded_vocab, cfg.rank });
        w.succ_cb = try w.tensor(ck, "candidate_selector.successor_codebook", .{}, &.{ cfg.padded_vocab, cfg.rank });
        for (w.layers[0..n_layers], 0..) |*layer, i| {
            layer.in_norm = try w.tensor(ck, "layers.{d}.input_layernorm.weight", .{i}, &.{cfg.hidden});
            layer.post_norm = try w.tensor(ck, "layers.{d}.post_attention_layernorm.weight", .{i}, &.{cfg.hidden});
            layer.q_norm = try w.tensor(ck, "layers.{d}.self_attn.q_norm.weight", .{i}, &.{cfg.head_dim});
            layer.k_norm = try w.tensor(ck, "layers.{d}.self_attn.k_norm.weight", .{i}, &.{cfg.head_dim});
            layer.q_proj = try w.tensor(ck, "layers.{d}.self_attn.q_proj.weight", .{i}, &.{ cfg.query_width, cfg.hidden });
            layer.k_proj = try w.tensor(ck, "layers.{d}.self_attn.k_proj.weight", .{i}, &.{ cfg.kv_width, cfg.hidden });
            layer.v_proj = try w.tensor(ck, "layers.{d}.self_attn.v_proj.weight", .{i}, &.{ cfg.kv_width, cfg.hidden });
            layer.o_proj = try w.tensor(ck, "layers.{d}.self_attn.o_proj.weight", .{i}, &.{ cfg.hidden, cfg.query_width });
            layer.gate_proj = try w.tensor(ck, "layers.{d}.mlp.gate_proj.weight", .{i}, &.{ cfg.intermediate, cfg.hidden });
            layer.up_proj = try w.tensor(ck, "layers.{d}.mlp.up_proj.weight", .{i}, &.{ cfg.intermediate, cfg.hidden });
            layer.down_proj = try w.tensor(ck, "layers.{d}.mlp.down_proj.weight", .{i}, &.{ cfg.hidden, cfg.intermediate });
            layer.attn_conv.base = try w.tensor(ck, "layers.{d}.attention_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden });
            layer.attn_conv.proj = try w.tensor(ck, "layers.{d}.attention_conv.kernel_projection.weight", .{i}, &.{ cfg.dyn_width, cfg.hidden });
            layer.mlp_conv.base = try w.tensor(ck, "layers.{d}.mlp_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden });
            layer.mlp_conv.proj = try w.tensor(ck, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}, &.{ cfg.dyn_width, cfg.hidden });
        }
        if (ck.unused() != 0) return error.UnexpectedCheckpointTensors;
        return w;
    }
};

test "DFlash2 weight arena covers every uploaded tensor's alignment" {
    var w: Weights = .{ .arena = .{ .d = undefined, .ptr = 0x1000, .len = tensor_count * 256 } };
    for (0..tensor_count) |i| {
        const ptr = try w.alloc(1);
        try std.testing.expectEqual(@as(u64, 0x1000 + i * 256), ptr);
    }
    try std.testing.expectEqual(tensor_count * 256 - 255, w.used);
    try std.testing.expectError(error.DFlash2WeightsOverflow, w.alloc(256));
}

test "DFlash2 checkpoint sizing includes unscoped drafter tensors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var names: core.safetensors.Header = .empty;
    try names.put(arena.allocator(), "fc.weight", .{ .dtype = .bf16, .rank = 0, .shape = @splat(1), .begin = 0, .end = 1 });
    try names.put(arena.allocator(), "layers.0.input_layernorm.weight", .{ .dtype = .bf16, .rank = 0, .shape = @splat(1), .begin = 256, .end = 258 });
    var file: core.safetensors.File = undefined;
    file.names = names;
    var ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = std.testing.io };
    defer ck.files.deinit(std.testing.allocator);
    defer ck.used.deinit(std.testing.allocator);
    try ck.files.append(std.testing.allocator, file);
    try std.testing.expectEqual(@as(usize, 512), Weights.checkpointBytes(&ck));
}
