//! Checkpoint ownership and admission for the native Hy4-flash model family.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const weights = @import("weights.zig");
const exl3_weights = @import("exl3_weights.zig");
const engram_rows = @import("engram_rows.zig");

pub const Attention = enum { target, draft };

pub const Loaded = struct {
    config: std.json.Parsed(config.Model),
    checkpoint: core.Checkpoint,
    bits: u8,
    experts: weights.ExpertFormat,
    /// The backbone's dense projections are EXL3 tuples; whatever has none is BF16.
    exl3_dense: bool = false,

    pub fn open(a: std.mem.Allocator, io: std.Io, directory: []const u8) !Loaded {
        const config_path = try std.fs.path.join(a, &.{ directory, "config.json" });
        defer a.free(config_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(64 << 20));
        defer a.free(text);
        const parsed = try config.parse(a, text);
        errdefer parsed.deinit();
        const bits: u8 = if (parsed.value.quantization) |q| blk: {
            if (q.group_size != 64 or !std.mem.eql(u8, q.mode, "affine") or (q.bits != 4 and q.bits != 6 and q.bits != 8))
                return error.UnsupportedHy4Affine;
            break :blk q.bits;
        } else 16;
        const is_fitq2 = try core.fitq.v2.isDir(io, directory);
        var checkpoint = if (is_fitq2)
            try core.checkpoint_host.fitq_model.open(a, io, directory)
        else
            try core.Checkpoint.openModel(a, io, directory);
        errdefer checkpoint.close();
        const experts: weights.ExpertFormat = if (is_fitq2)
            .fitq2
        else
            try expertFormat(&checkpoint, parsed.value.text_config, bits);
        var validation: Validation = .{ .checkpoint = &checkpoint };
        try weights.check(&validation, parsed.value, bits, experts);
        return .{ .config = parsed, .checkpoint = checkpoint, .bits = bits, .experts = experts, .exl3_dense = validation.dense };
    }

    pub fn close(self: *Loaded) void {
        self.checkpoint.close();
        self.config.deinit();
        self.* = undefined;
    }

    pub fn attentionTargetLayer(self: *const Loaded, kind: Attention, layer: u32) !u32 {
        const model = self.config.value;
        return switch (kind) {
            .target => if (layer < model.text_config.num_hidden_layers) layer else error.BadAttentionLayer,
            .draft => if (layer < model.dfly_target_kv_layers.len) model.dfly_target_kv_layers[layer] else return error.BadAttentionLayer,
        };
    }

    /// Return this layer's learned sink, even when its draft attention shares the target's KV.
    pub fn attentionSink(self: *Loaded, kind: Attention, layer: u32, output: []f32) ![]f32 {
        const layer_config = try self.attentionTargetLayer(kind, layer);
        const heads = self.config.value.text_config.headShape(layer_config).heads;
        if (output.len < heads) return error.ShortAttentionSinkBuffer;
        var buffer: [96]u8 = undefined;
        const prefix = switch (kind) {
            .target => "model.layers",
            .draft => "model.dfly_layers",
        };
        const name = try std.fmt.bufPrint(&buffer, "{s}.{d}.self_attn.learnable_sink_param", .{ prefix, layer });
        const result = output[0..heads];
        switch (kind) {
            .target => {
                const tensor = try self.checkpoint.expect(name, .f32, &.{heads});
                for (result, 0..) |*value, i| value.* = @bitCast(std.mem.readInt(u32, tensor.bytes[4 * i ..][0..4], .little));
            },
            .draft => {
                const tensor = try self.checkpoint.expect(name, .bf16, &.{heads});
                for (result, 0..) |*value, i| {
                    const raw = std.mem.readInt(u16, tensor.bytes[2 * i ..][0..2], .little);
                    value.* = @bitCast(@as(u32, raw) << 16);
                }
            },
        }
        return result;
    }
};

/// The first routed layer's first expert decides for the model; a layer stored the other way fails as it is read.
fn expertFormat(source: anytype, t: config.Text, bits: u8) !weights.ExpertFormat {
    const layer = std.mem.indexOfScalar(config.FeedForward, t.mlp_layer_types, .sparse) orelse return if (bits == 16) .bf16 else .affine;
    var name: [80]u8 = undefined;
    if (exl3_weights.hasLinear(source, try std.fmt.bufPrint(&name, "model.layers.{d}.mlp.experts.0.gate_proj", .{layer}))) return .exl3;
    return if (bits == 16) .bf16 else .affine;
}

const Validation = struct {
    checkpoint: *core.Checkpoint,
    /// A BF16 weight was found stored as an EXL3 tuple.
    dense: bool = false,

    pub fn expect(self: *Validation, name: []const u8, format: weights.DType, shape: []const usize) !void {
        if (format == .bf16 and shape.len == 2 and try self.trellis(name, shape)) return;
        const dtype: core.checkpoint_host.DType = switch (format) {
            inline else => |tag| @field(core.checkpoint_host.DType, @tagName(tag)),
        };
        _ = try self.checkpoint.expect(name, dtype, shape);
    }

    /// Whether a BF16 weight's place holds EXL3 instead: a dense tuple, or an n-gram table's rows.
    fn trellis(self: *Validation, name: []const u8, shape: []const usize) !bool {
        if (!std.mem.endsWith(u8, name, ".weight")) return false;
        const base = name[0 .. name.len - ".weight".len];
        if (!exl3_weights.hasLinear(self.checkpoint, base)) return false;
        if (std.mem.endsWith(u8, base, engram_rows.table_name)) {
            _ = try engram_rows.Trellis.read(self.checkpoint, base, shape[0], shape[1]);
        } else {
            _ = try exl3_weights.readLinear(self.checkpoint, base, shape[1], shape[0]);
            self.dense = true;
        }
        return true;
    }
};

const CudaOwnership = struct {
    checkpoint: *core.Checkpoint,

    pub fn expect(self: *CudaOwnership, name: []const u8, format: weights.DType, shape: []const usize) !void {
        _ = format;
        _ = shape;
        _ = try self.checkpoint.stored(name); // Exact-name ownership when present; no new admission requirement.
    }

    /// Own one auxiliary projection stored whole, as split affine parts, or as an EXL3 4-tuple.
    pub fn projection(self: *CudaOwnership, name: []const u8) !void {
        return self.own(name, false);
    }

    /// A vision projection also carries a `.bias` beside whichever encoding its weight uses.
    pub fn biasedProjection(self: *CudaOwnership, name: []const u8) !void {
        return self.own(name, true);
    }

    /// `name`'s present parts: a partial EXL3 tuple or a half-written affine triple is refused, not owned.
    fn own(self: *CudaOwnership, name: []const u8, bias: bool) !void {
        const exl3 = [_][]const u8{ ".trellis", ".suh", ".svh", ".mul1" };
        var buffer: [224]u8 = undefined;
        var present: usize = 0;
        for (exl3) |suffix| {
            if ((try self.checkpoint.stored(try self.full(&buffer, name, suffix))) != null) present += 1;
        }
        if (present != 0 and present != exl3.len) return error.UnusedHy4Tensors;
        if (present == exl3.len) {
            if (bias) _ = try self.checkpoint.stored(try self.full(&buffer, name, ".bias"));
            return;
        }
        const weight = try self.checkpoint.stored(try self.full(&buffer, name, ".weight"));
        const scales = (try self.checkpoint.stored(try self.full(&buffer, name, ".scales"))) != null;
        const biases = (try self.checkpoint.stored(try self.full(&buffer, name, ".biases"))) != null;
        if (scales != biases or (scales and weight == null)) return error.UnusedHy4Tensors;
        if (weight) |whole| {
            // A U32 weight is a packed affine table: without its scales and biases it decodes to nothing.
            if (whole.dtype == .u32 and !scales) return error.UnusedHy4Tensors;
            // Any other weight is stored whole (BF16/F32): stray affine parts beside it would go unowned.
            if (whole.dtype != .u32 and scales) return error.UnusedHy4Tensors;
        }
        if (bias and weight != null) _ = try self.checkpoint.stored(try self.full(&buffer, name, ".bias"));
    }

    /// `buffer` holding `base` and `suffix`; a name too long for the buffer is a refusal, not a truncation.
    fn full(self: *CudaOwnership, buffer: []u8, base: []const u8, suffix: []const u8) ![]const u8 {
        _ = self;
        return std.fmt.bufPrint(buffer, "{s}{s}", .{ base, suffix }) catch return error.UnusedHy4Tensors;
    }
};

/// Finish the CUDA target's checkpoint after its layers have been read.
pub fn finishCuda(ck: *core.Checkpoint, model: config.Model) !void {
    var ownership: CudaOwnership = .{ .checkpoint = ck };
    // The enumerator only names tensors: the CUDA target's ownership pass ignores dtype, geometry and bits.
    try weights.checkCudaAuxiliary(&ownership, model, 4);
    try refuseLeftovers(ck, error.UnusedHy4Tensors);
}

/// `ck` names `get` never took, refused with up to five named.
pub fn refuseLeftovers(ck: *const core.Checkpoint, comptime err: anyerror) !void {
    var n: usize = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |k| {
        if (ck.used.contains(k)) continue;
        if (n < 5 and !@import("builtin").is_test) std.log.err("unused checkpoint tensor {s}", .{k});
        n += 1;
    };
    if (n != 0) return err;
}
