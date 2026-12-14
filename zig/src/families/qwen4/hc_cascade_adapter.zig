//! Canonical 200-tensor safetensors contract for standalone HC-Cascade v4.0 Qwen4-35B-A3B adapters.
const std = @import("std");
const cfg = @import("hc_cascade_config.zig");

pub const Precision = enum {
    fp32,
    bf16_mixed,
    mixed,
};

pub const TensorDType = enum {
    f32,
    bf16,

    pub fn byteSize(self: TensorDType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

pub const Digest = [32]u8;

/// Published SHA-256 of `hc_cascade_v40_qwen4_35b_fp32.safetensors` (72,830,640 bytes).
pub const fp32_sha256: Digest = .{
    0xb2, 0xdb, 0x28, 0x4e, 0xe9, 0xb6, 0xd1, 0x41, 0xd3, 0x1f, 0xdb, 0x73, 0x6d, 0xf7, 0xf5, 0x49,
    0x8f, 0x96, 0xa9, 0x06, 0x13, 0x65, 0xa9, 0xe4, 0xf2, 0xcd, 0xba, 0x25, 0xa9, 0x0b, 0x4d, 0x17,
};

/// Published SHA-256 of `hc_cascade_v40_qwen4_35b_bf16.safetensors` (36,687,520 bytes).
pub const bf16_sha256: Digest = .{
    0x71, 0x14, 0x28, 0x88, 0xb8, 0xcc, 0x0e, 0xb5, 0xd1, 0x58, 0x62, 0x1e, 0x70, 0x0d, 0x70, 0xfb,
    0x7d, 0x57, 0x0a, 0xec, 0x02, 0x6c, 0x3b, 0x1d, 0x8a, 0xc4, 0xeb, 0xde, 0x83, 0xc0, 0x5e, 0x66,
};

pub const Error = error{
    UnexpectedTensorCount,
    MissingTensor,
    UnexpectedDType,
    UnexpectedShape,
    NonfiniteCascadeWeight,
};

pub const HeaderEntry = struct {
    dtype: ?TensorDType,
    shape: [4]usize,
    rank: usize,
};

/// Canonical tensor count: 2 per router-refiner layer + 9 per Hop-2 cascade layer (200 for Qwen4-35B-A3B).
pub fn count(adp: cfg.Adapter) usize {
    return 2 * adp.routerRefineCount() + 9 * adp.hop2Count();
}

/// Emit every canonical HC-Cascade v4.0 tensor name, dtype (for `fp32` or `bf16_mixed`), and shape in order.
pub fn expected(adp: cfg.Adapter, prec: Precision, visitor: anytype) !void {
    try adp.validate();
    const s = adp.streamDim();
    const d = adp.hidden_size;
    const e = adp.num_experts;
    const lanes = adp.hop2_target_lanes_len;
    const w_dt: TensorDType = if (prec == .fp32) .f32 else .bf16;
    var name_buf: [128]u8 = undefined;

    for (adp.router_refine_start..adp.router_refine_end) |lid| {
        const dn = try std.fmt.bufPrint(&name_buf, "router_refiners.{d}.down_proj.weight", .{lid});
        try visitor.visit(dn, w_dt, &[_]usize{ adp.router_refine_rank, s });
        const un = try std.fmt.bufPrint(&name_buf, "router_refiners.{d}.up_proj.weight", .{lid});
        try visitor.visit(un, w_dt, &[_]usize{ e, adp.router_refine_rank });
    }
    for (adp.hop2_start..adp.hop2_end) |lid| {
        const ugw = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.u_gate_w", .{lid});
        try visitor.visit(ugw, .f32, &[_]usize{s});
        const ugb = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.u_gate_b", .{lid});
        try visitor.visit(ugb, .f32, &[_]usize{1});
        const qd = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.query_down", .{lid});
        try visitor.visit(qd, w_dt, &[_]usize{ adp.hop2_query_rank, s });
        const qu = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.query_up", .{lid});
        try visitor.visit(qu, w_dt, &[_]usize{ d, adp.hop2_query_rank });
        const rdd = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.router_delta_down", .{lid});
        try visitor.visit(rdd, w_dt, &[_]usize{ adp.hop2_router_rank, d });
        const rdu = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.router_delta_up", .{lid});
        try visitor.visit(rdu, w_dt, &[_]usize{ e, adp.hop2_router_rank });
        const gh = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.g_hop2", .{lid});
        try visitor.visit(gh, w_dt, &[_]usize{ lanes, d });
        const od = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.out_down", .{lid});
        try visitor.visit(od, w_dt, &[_]usize{ adp.hop2_out_rank, d });
        const ou = try std.fmt.bufPrint(&name_buf, "hop2_cascades.{d}.out_up", .{lid});
        try visitor.visit(ou, w_dt, &[_]usize{ lanes * d, adp.hop2_out_rank });
    }
}

/// Exact payload byte size of all canonical tensors for the given adapter and precision.
pub fn payloadBytes(adp: cfg.Adapter, prec: Precision) !usize {
    const Counter = struct {
        bytes: usize = 0,
        pub fn visit(self: *@This(), _: []const u8, dt: TensorDType, shape: []const usize) !void {
            var elems: usize = 1;
            for (shape) |dim| elems = try std.math.mul(usize, elems, dim);
            self.bytes = try std.math.add(usize, self.bytes, try std.math.mul(usize, elems, dt.byteSize()));
        }
    };
    var c: Counter = .{};
    try expected(adp, prec, &c);
    return c.bytes;
}

/// Total parameter count across all canonical tensors.
pub fn paramCount(adp: cfg.Adapter) !usize {
    const Counter = struct {
        params: usize = 0,
        pub fn visit(self: *@This(), _: []const u8, _: TensorDType, shape: []const usize) !void {
            var elems: usize = 1;
            for (shape) |dim| elems = try std.math.mul(usize, elems, dim);
            self.params = try std.math.add(usize, self.params, elems);
        }
    };
    var c: Counter = .{};
    try expected(adp, .fp32, &c);
    return c.params;
}

/// Verify exact tensor count, names, shapes, and F32/BF16 dtypes, returning detected precision.
pub fn check(adp: cfg.Adapter, total_entries: usize, lookup: anytype) !Precision {
    try adp.validate();
    if (total_entries != count(adp)) return error.UnexpectedTensorCount;
    const Checker = struct {
        lookup: @TypeOf(lookup),
        all_f32: bool = true,
        matches_bf16_mixed: bool = true,

        pub fn visit(self: *@This(), name: []const u8, mixed_dt: TensorDType, shape: []const usize) !void {
            const e: HeaderEntry = self.lookup.get(name) orelse return error.MissingTensor;
            const dt = e.dtype orelse return error.UnexpectedDType;
            if (e.rank != shape.len) return error.UnexpectedShape;
            for (shape, 0..) |dim, i| {
                if (e.shape[i] != dim) return error.UnexpectedShape;
            }
            if (dt != .f32) self.all_f32 = false;
            if (dt != mixed_dt) self.matches_bf16_mixed = false;
        }
    };
    var ch: Checker = .{ .lookup = lookup };
    try expected(adp, .bf16_mixed, &ch);
    if (ch.all_f32) return .fp32;
    if (ch.matches_bf16_mixed) return .bf16_mixed;
    return .mixed;
}

pub fn digest(bytes: []const u8) Digest {
    var out: Digest = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

pub fn checkFiniteF32(values: []const f32) Error!void {
    for (values) |v| {
        if (!std.math.isFinite(v)) return error.NonfiniteCascadeWeight;
    }
}
