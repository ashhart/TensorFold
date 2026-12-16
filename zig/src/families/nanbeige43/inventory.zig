//! Every tensor of an admitted checkpoint by name, dtype and shape, before any device memory: CUDA's and XPU's loaders.
const std = @import("std");
const core = @import("core");
const c = core.nanbeige43;

const Tensor = core.checkpoint_host.Tensor;
const pq = core.quant.pack_quantized;

/// One projection as stored: BF16 `.weight`, or its scheme's packed tensors.
pub const Projection = union(enum) {
    stored: Tensor,
    packed_int: pq.Host,

    /// The bytes it takes as stored (codes, scales and zero points for a packed one).
    pub fn storedBytes(p: Projection) usize {
        return switch (p) {
            .stored => |t| t.bytes.len,
            .packed_int => |h| h.codes.len + h.scales.len + h.zeros.len,
        };
    }
};

/// A layer's projections in this order; `shapes` holds each one's [outputs, inputs].
pub const projections = c.projections;
pub const shapes = [_][2]usize{
    .{ c.q_width, c.hidden },      .{ c.kv_width, c.hidden },     .{ c.kv_width, c.hidden },     .{ c.hidden, c.q_width },
    .{ c.intermediate, c.hidden }, .{ c.intermediate, c.hidden }, .{ c.hidden, c.intermediate },
};

pub const Source = struct {
    embed: Tensor,
    norm: Tensor,
    head: Tensor,
    norms: [c.physical_layers][2]Tensor,
    layers: [c.physical_layers][projections.len]Projection,

    /// Every tensor checked, and none left over; refusals name the tensor.
    pub fn inspect(ck: *core.Checkpoint, storage: *const c.Storage) !Source {
        var src: Source = undefined;
        src.embed = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, c.hidden });
        src.norm = try ck.expect("model.norm.weight", .bf16, &.{c.hidden});
        src.head = try ck.expect("lm_head.weight", .bf16, &.{ c.vocab, c.hidden });
        for (&src.norms, &src.layers, 0..) |*norms, *layer, i| {
            var name: [96]u8 = undefined;
            for (norms, [_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |*t, part| {
                t.* = try ck.expect(try std.fmt.bufPrint(&name, "model.layers.{d}.{s}.weight", .{ i, part }), .bf16, &.{c.hidden});
            }
            for (layer, projections, shapes) |*p, part, shape| {
                const module = try std.fmt.bufPrint(&name, "model.layers.{d}.{s}", .{ i, part });
                p.* = try projection(ck, storage, module, shape);
            }
        }
        if (ck.unused() != 0) return error.NanbeigeExtraTensors;
        return src;
    }

    /// Bytes of every tensor as stored.
    pub fn storedBytes(src: *const Source) u64 {
        var n: u64 = src.embed.bytes.len + src.norm.bytes.len + src.head.bytes.len;
        for (src.norms, src.layers) |norms, layer| {
            for (norms) |t| n += t.bytes.len;
            for (layer) |p| n += p.storedBytes();
        }
        return n;
    }
};

/// `module` as the config stores it: BF16 `.weight`, or its scheme's packed tensors checked by name, shape and dtype.
fn projection(ck: *core.Checkpoint, storage: *const c.Storage, module: []const u8, shape: [2]usize) !Projection {
    const scheme = storage.schemeOf(module) orelse {
        var name: [112]u8 = undefined;
        return .{ .stored = try ck.expect(try std.fmt.bufPrint(&name, "{s}.weight", .{module}), .bf16, &shape) };
    };
    var why: pq.Why = .{};
    return .{ .packed_int = pq.read(ck, module, scheme, shape[0], shape[1], &why) catch |err| {
        std.log.err("Nanbeige4.3-3B: {s}", .{why.text()});
        return err;
    } };
}
