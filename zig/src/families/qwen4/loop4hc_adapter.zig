//! Loop4-HC v3.0 sidecar tensor manifest: 76 Depth-AttnRes tensors, exact shapes, dtypes and SHA-256 pins.
const std = @import("std");
const config = @import("loop4hc_config.zig");
const Sha = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha.digest_length]u8;
pub const bf16_sha256 = "4911eb3d5a60cf3180ec8a47d392547c050e84a1395c139c289a198360e8c151";
pub const fp32_sha256 = "9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214";

pub const Precision = enum {
    /// Published 34.82 MB sidecar: 71 BF16 tensors plus 5 F32 logit biases (`anchor_logit_bias`, `self_logit_bias`).
    bf16_mixed,
    /// Published 69.64 MB sidecar: all 76 tensors stored in F32.
    fp32,
};

pub const TensorDType = enum { bf16, f32 };

pub const Error = error{
    MissingAdapterTensor,
    WrongAdapterTensor,
    UnexpectedAdapterTensor,
    BadLoopDigest,
    NonfiniteLoopWeight,
};

fn elemDType(p: Precision, keep_f32: bool) TensorDType {
    return if (p == .fp32 or keep_f32) .f32 else .bf16;
}

/// Emit all 76 expected Loop4-HC v3.0 tensors via `ctx.visit(name, dtype, shape)`.
pub fn expected(a: config.Adapter, p: Precision, ctx: anytype) !void {
    var buf: [128]u8 = undefined;
    const h = a.hc_count;
    const d = a.hidden_size;
    const s = a.streamDim();
    const m = a.maxExtraPasses();
    const q = a.query_dim;
    const main = elemDType(p, false);
    const bias = elemDType(p, true);

    const entry_specs = [_]struct { n: []const u8, dt: TensorDType, sh: []const usize }{
        .{ .n = "anchor_logit_bias", .dt = bias, .sh = &.{h} },
        .{ .n = "entry_a", .dt = main, .sh = &.{ a.entry_rank, 2 * s } },
        .{ .n = "entry_b", .dt = main, .sh = &.{ s, a.entry_rank } },
        .{ .n = "g_mix_base", .dt = main, .sh = &.{ h, d } },
        .{ .n = "g_mix_pass", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "g_mix_rem", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "g_open_base", .dt = main, .sh = &.{ h, d } },
        .{ .n = "g_open_pass", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "g_open_rem", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "k_proj", .dt = main, .sh = &.{ h, d, q } },
        .{ .n = "norm_a.weight", .dt = main, .sh = &.{ h, d } },
        .{ .n = "norm_s.weight", .dt = main, .sh = &.{ h, d } },
        .{ .n = "q_pass_emb", .dt = main, .sh = &.{ m, h, q } },
        .{ .n = "q_proj", .dt = main, .sh = &.{ h, d, q } },
        .{ .n = "q_rem_emb", .dt = main, .sh = &.{ m, h, q } },
        .{ .n = "slot_bias", .dt = main, .sh = &.{ m, h } },
    };
    for (entry_specs) |sp| {
        try ctx.visit(try std.fmt.bufPrint(&buf, "workspace_entry.{s}", .{sp.n}), sp.dt, sp.sh);
    }

    const mixer_specs = [_]struct { n: []const u8, dt: TensorDType, sh: []const usize }{
        .{ .n = "g_state_base", .dt = main, .sh = &.{ h, d } },
        .{ .n = "g_state_pass", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "g_state_rem", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "gamma_base", .dt = main, .sh = &.{ h, d } },
        .{ .n = "gamma_pass", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "gamma_rem", .dt = main, .sh = &.{ m, h, d } },
        .{ .n = "k_proj", .dt = main, .sh = &.{ h, d, q } },
        .{ .n = "mix_a", .dt = main, .sh = &.{ a.mixer_rank, s } },
        .{ .n = "mix_b", .dt = main, .sh = &.{ s, a.mixer_rank } },
        .{ .n = "norm.weight", .dt = main, .sh = &.{ h, d } },
        .{ .n = "q_pass_emb", .dt = main, .sh = &.{ m, h, q } },
        .{ .n = "q_proj", .dt = main, .sh = &.{ h, d, q } },
        .{ .n = "q_rem_emb", .dt = main, .sh = &.{ m, h, q } },
        .{ .n = "self_logit_bias", .dt = bias, .sh = &.{h} },
        .{ .n = "slot_bias", .dt = main, .sh = &.{ m, h } },
    };
    for (a.mixer_layers) |layer| {
        for (mixer_specs) |sp| {
            try ctx.visit(try std.fmt.bufPrint(&buf, "cross_pass_mixers.{d}.{s}", .{ layer, sp.n }), sp.dt, sp.sh);
        }
    }
}

pub fn count(a: config.Adapter) usize {
    const C = struct {
        n: usize = 0,
        fn visit(self: *@This(), _: []const u8, _: TensorDType, _: []const usize) !void {
            self.n += 1;
        }
    };
    var c: C = .{};
    expected(a, .fp32, &c) catch unreachable;
    return c.n;
}

/// Exact payload byte size of all 76 tensors (excluding the JSON header prefix).
pub fn payloadBytes(a: config.Adapter, p: Precision) u64 {
    const C = struct {
        bytes: u64 = 0,
        fn visit(self: *@This(), _: []const u8, dt: TensorDType, shape: []const usize) !void {
            var elems: u64 = 1;
            for (shape) |dim| elems *= @as(u64, dim);
            const width: u64 = if (dt == .f32) 4 else 2;
            self.bytes += elems * width;
        }
    };
    var c: C = .{};
    expected(a, p, &c) catch unreachable;
    return c.bytes;
}

/// Validate a parsed safetensors header (`get(name)` and `count()`): exact names, dtypes, ranks, shapes and count.
pub fn check(a: config.Adapter, p: Precision, header: anytype) Error!void {
    const C = struct {
        h: @TypeOf(header),
        fn visit(self: *@This(), name: []const u8, dt: TensorDType, shape: []const usize) Error!void {
            const e = self.h.get(name) orelse return error.MissingAdapterTensor;
            const want_tag = @tagName(dt);
            if (!std.mem.eql(u8, @tagName(e.dtype), want_tag) or e.rank != shape.len) return error.WrongAdapterTensor;
            for (shape, 0..) |dim, i| if (e.shape[i] != dim) return error.WrongAdapterTensor;
        }
    };
    var c: C = .{ .h = header };
    expected(a, p, &c) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
        else => |e| return e,
    };
    if (header.count() != count(a)) return error.UnexpectedAdapterTensor;
}

pub fn digest(bytes: []const u8) Digest {
    var out: Digest = undefined;
    Sha.hash(bytes, &out, .{});
    return out;
}

pub fn parseDigest(hex: []const u8) Error!Digest {
    if (hex.len != Sha.digest_length * 2) return error.BadLoopDigest;
    var out: Digest = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch return error.BadLoopDigest;
    return out;
}

/// Reject any non-finite value in an F32 weight payload before admitting an adapter.
pub fn checkFiniteF32(words: []const f32) Error!void {
    for (words) |w| if (!std.math.isFinite(w)) return error.NonfiniteLoopWeight;
}
