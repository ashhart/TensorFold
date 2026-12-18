//! Nemotron Decision's weights on the GPU: BF16 q|k|v and gate|up stacked, or a ModelOpt export's FP8 and NVFP4 parts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const quant = @import("quant.zig");
const packed_ = @import("weights_packed.zig");
const Checkpoint = core.checkpoint.Checkpoint;
const Algo = quant.Algo;

/// One GEMM of a projection: its rows (output columns `col`.. `col + n`) in one format and one weight scale.
pub const Part = struct {
    w: u64, // bf16 [n, k]; fp8 e4m3 [n, k]; nvfp4 e2m1 pairs [n, k / 2]
    sf: u64 = 0, // nvfp4: e4m3 block scales [n, k / 16] in cuBLASLt's 128x4 tiles
    scale: f32 = 1, // fp8 weight_scale, nvfp4 weight_scale_2
    n: usize,
    col: usize,
};

/// A projection's parts, all reading the same activations quantized once (their shared input_scale).
pub const Proj = struct {
    algo: Algo,
    in_scale: f32 = 1,
    k: usize,
    parts: [3]Part = undefined,
    count: usize = 0,

    pub fn width(p: Proj) usize {
        const last = p.parts[p.count - 1];
        return last.col + last.n;
    }
};

pub const Layer = struct { attn_norm: u64, mlp_norm: u64, qkv: Proj, o: Proj, gate_up: Proj, down: Proj };

pub const Weights = struct {
    embed: u64,
    head: u64,
    norm: u64,
    layers: []Layer,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: usize = 0,

    /// `dir`'s shards on the device; every tensor read exactly once, leftovers refused.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: *const Config) !Weights {
        var ck = try Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        var w: Weights = .{ .embed = 0, .head = 0, .norm = 0, .layers = &.{} };
        errdefer w.deinit(gpa);
        var up: Up = .{ .gpa = gpa, .d = d, .ck = &ck, .w = &w };
        const h, const f = .{ c.hidden, c.ffn };
        w.embed = try up.put(&.{"model.embed_tokens.weight"}, .bf16, &.{c.vocab}, h);
        w.head = try up.put(&.{"lm_head.weight"}, .bf16, &.{c.vocab}, h);
        w.norm = try up.put(&.{"model.norm.weight"}, .bf16, &.{h}, 0);
        w.layers = try gpa.alloc(Layer, c.layers);
        const hd = c.heads * c.dim;
        const kvd = c.kv_heads * c.dim;
        for (w.layers, 0..) |*y, i| {
            var nb: [2][96]u8 = undefined;
            y.attn_norm = try up.put(&.{try std.fmt.bufPrint(&nb[0], "model.layers.{d}.input_layernorm.weight", .{i})}, .bf16, &.{h}, 0);
            y.mlp_norm = try up.put(&.{try std.fmt.bufPrint(&nb[1], "model.layers.{d}.post_attention_layernorm.weight", .{i})}, .bf16, &.{h}, 0);
            const a = c.quant.algos[i];
            y.qkv = try up.proj(i, &.{ 0, 1, 2 }, a, &.{ hd, kvd, kvd }, h);
            y.o = try up.proj(i, &.{3}, a, &.{h}, hd);
            y.gate_up = try up.proj(i, &.{ 4, 5 }, a, &.{ f, f }, h);
            y.down = try up.proj(i, &.{6}, a, &.{h}, f);
        }
        if (ck.unused() != 0) return error.UnreadNemotronDecisionTensors;
        ck.release();
        return w;
    }

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(gpa);
        if (w.layers.len > 0) gpa.free(w.layers);
        w.* = undefined;
    }
};

const Up = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *Checkpoint,
    w: *Weights,

    /// A device buffer of `bytes` the weights own.
    pub fn alloc(u: Up, bytes: usize) !cuda.DeviceBuffer {
        try u.w.buffers.ensureUnusedCapacity(u.gpa, 1);
        const b = try cuda.DeviceBuffer.alloc(u.d, bytes);
        u.w.buffers.appendAssumeCapacity(b);
        u.w.bytes += bytes;
        return b;
    }

    /// The named tensors' rows one after another in a new buffer, each checked [rows_i, cols] (cols 0: a vector).
    fn put(u: Up, names: []const []const u8, dtype: core.safetensors.DType, rows: []const usize, cols: usize) !u64 {
        var total: usize = 0;
        var ts: [3]core.safetensors.Tensor = undefined;
        for (names, rows, ts[0..names.len]) |name, r, *t| {
            t.* = try u.ck.expect(name, dtype, if (cols == 0) &.{r} else &.{ r, cols });
            total += t.bytes.len;
        }
        const b = try u.alloc(total);
        var off: usize = 0;
        for (ts[0..names.len]) |t| {
            try b.upload(off, t.bytes);
            off += t.bytes.len;
        }
        return b.ptr;
    }

    /// Projection members `members` of layer `i` (rows `rows`, inputs `k`): one stacked bf16 part, or quantized parts.
    fn proj(u: Up, i: usize, members: []const usize, algos: [quant.projections.len]Algo, rows: []const usize, k: usize) !Proj {
        var names: [3][128]u8 = undefined;
        var ns: [3][]const u8 = undefined;
        const algo = algos[members[0]];
        for (members, 0..) |m, j| {
            if (algos[m] != algo) return error.MixedProjectionFormats;
            ns[j] = try std.fmt.bufPrint(&names[j], "model.layers.{d}.{s}", .{ i, quant.projections[m] });
        }
        if (algo == .bf16) {
            var full: [3][160]u8 = undefined;
            var fs: [3][]const u8 = undefined;
            for (ns[0..members.len], full[0..members.len], fs[0..members.len]) |n, *b, *x| x.* = try std.fmt.bufPrint(b, "{s}.weight", .{n});
            var total: usize = 0;
            for (rows) |r| total += r;
            var p: Proj = .{ .algo = .bf16, .k = k, .count = 1 };
            p.parts[0] = .{ .w = try u.put(fs[0..members.len], .bf16, rows, k), .n = total, .col = 0 };
            return p;
        }
        return packed_.proj(u, ns[0..members.len], algo, rows, k);
    }

    pub fn expect(u: Up, name: []const u8, dtype: core.safetensors.DType, shape: []const usize) !core.safetensors.Tensor {
        return u.ck.expect(name, dtype, shape);
    }
};
