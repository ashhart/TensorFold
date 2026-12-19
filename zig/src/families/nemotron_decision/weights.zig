//! Nemotron Decision's BF16 weights on the GPU in one allocation: q|k|v and gate|up stacked, the head kept whole.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const Checkpoint = core.checkpoint.Checkpoint;

pub const Layer = struct {
    attn_norm: u64,
    mlp_norm: u64,
    qkv: u64, // [(heads + 2 kv_heads) dim, hidden]: q rows, k rows, v rows
    o: u64, // [hidden, heads dim]
    gate_up: u64, // [2 ffn, hidden]: gate rows, then up rows
    down: u64, // [hidden, ffn]
};

pub const Weights = struct {
    embed: u64,
    head: u64,
    norm: u64,
    layers: []Layer,
    memory: cuda.DeviceBuffer,

    /// `dir`'s shards on the device; every tensor read exactly once, leftovers refused.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: *const Config) !Weights {
        var ck = try Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        const h, const f = .{ c.hidden, c.ffn };
        const sizes = struct {
            fn bytes(n: usize) usize {
                return std.mem.alignForward(usize, 2 * n, 256);
            }
        };
        const per_layer = 2 * sizes.bytes(h) + sizes.bytes(c.qkv() * h) + sizes.bytes(h * c.heads * c.dim) + sizes.bytes(2 * f * h) + sizes.bytes(h * f);
        const total = 2 * sizes.bytes(c.vocab * h) + sizes.bytes(h) + c.layers * per_layer;
        var memory = try cuda.DeviceBuffer.alloc(d, total);
        errdefer memory.free();
        var at: usize = 0;
        const L = struct {
            ck: *Checkpoint,
            mem: *cuda.DeviceBuffer,
            at: *usize,
            /// The named tensors' bytes one after another at the next offset, each checked [rows_i, cols].
            fn put(s: @This(), names: []const []const u8, rows: []const usize, cols: usize) !u64 {
                const start = s.at.*;
                var off = start;
                for (names, rows) |name, r| {
                    const shape: []const usize = if (cols == 0) &.{r} else &.{ r, cols };
                    const t = try s.ck.expect(name, .bf16, shape);
                    try s.mem.upload(off, t.bytes);
                    off += t.bytes.len;
                }
                s.at.* = std.mem.alignForward(usize, off, 256);
                return s.mem.ptr + start;
            }
        };
        const l: L = .{ .ck = &ck, .mem = &memory, .at = &at };
        const embed = try l.put(&.{"model.embed_tokens.weight"}, &.{c.vocab}, h);
        const head = try l.put(&.{"lm_head.weight"}, &.{c.vocab}, h);
        const norm = try l.put(&.{"model.norm.weight"}, &.{h}, 0);
        const layers = try gpa.alloc(Layer, c.layers);
        errdefer gpa.free(layers);
        var buf: [6][96]u8 = undefined;
        for (layers, 0..) |*y, i| {
            var names: [6][]const u8 = undefined;
            const parts = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj", "input_layernorm" };
            for (parts, &names, &buf) |p, *n, *b| n.* = try std.fmt.bufPrint(b, "model.layers.{d}.{s}.weight", .{ i, p });
            var nb: [4][96]u8 = undefined;
            y.attn_norm = try l.put(&.{names[5]}, &.{h}, 0);
            y.mlp_norm = try l.put(&.{try std.fmt.bufPrint(&nb[0], "model.layers.{d}.post_attention_layernorm.weight", .{i})}, &.{h}, 0);
            y.qkv = try l.put(names[0..3], &.{ c.heads * c.dim, c.kv_heads * c.dim, c.kv_heads * c.dim }, h);
            y.o = try l.put(&.{try std.fmt.bufPrint(&nb[1], "model.layers.{d}.self_attn.o_proj.weight", .{i})}, &.{h}, c.heads * c.dim);
            y.gate_up = try l.put(names[3..5], &.{ f, f }, h);
            y.down = try l.put(&.{try std.fmt.bufPrint(&nb[2], "model.layers.{d}.mlp.down_proj.weight", .{i})}, &.{h}, f);
        }
        if (ck.unused() != 0) return error.UnreadNemotronDecisionTensors;
        ck.release();
        return .{ .embed = embed, .head = head, .norm = norm, .layers = layers, .memory = memory };
    }

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        w.memory.free();
        gpa.free(w.layers);
        w.* = undefined;
    }
};
