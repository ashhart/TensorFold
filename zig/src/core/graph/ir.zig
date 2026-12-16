//! Declarative Block-Graph IR: typed transformer/hybrid ops, tensor descriptors, and deterministic graph builder.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const DType = enum(u8) {
    f32,
    bf16,
    fp8,
    palette16,
    tfq5,
    nvfp4,

    pub fn byteSize(d: DType, elems: usize) usize {
        return switch (d) {
            .f32 => elems * 4,
            .bf16 => elems * 2,
            .fp8 => elems,
            .palette16 => (elems * 3 + 1) / 2,
            .tfq5 => (elems * 5 + 7) / 8,
            .nvfp4 => (elems + 1) / 2,
        };
    }
};

pub const TensorId = u16;
pub const NodeId = u16;

/// Value produced by a graph input, weight binding, or op output.
pub const Tensor = struct {
    id: TensorId,
    name: []const u8,
    rows: u32,
    cols: u32,
    dtype: DType,
    is_weight: bool = false,
    is_input: bool = false,
    is_output: bool = false,

    pub fn elemCount(t: Tensor) usize {
        return @as(usize, t.rows) * @as(usize, t.cols);
    }

    pub fn byteCount(t: Tensor) usize {
        return t.dtype.byteSize(t.elemCount());
    }
};

pub const Op = union(enum) {
    rms_norm: struct { x: TensorId, w: TensorId, eps: f64 },
    add: struct { a: TensorId, b: TensorId },
    add_rms_norm: struct { a: TensorId, b: TensorId, w: TensorId, eps: f64 },
    linear: struct { x: TensorId, w: TensorId, out_cols: u32 },
    silu_mul: struct { gate: TensorId, up: TensorId },
    /// Rotates each head's halves; `pos` is row 0's position and row r sits at `pos + r`.
    rope_apply: struct { x: TensorId, head_dim: u32, pos: u32, theta: f64 },
    /// Softmax attention per query row and head (GQA kv heads); `causal` row r sees keys 0 ..= r + key rows - q rows.
    attn_dot: struct { q: TensorId, k: TensorId, v: TensorId, head_dim: u32, scale: f64, causal: bool },
    kda_decay_step: struct { state: TensorId, k: TensorId, v: TensorId, decay: f64 },
};

pub const Node = struct {
    id: NodeId,
    name: []const u8,
    op: Op,
    out: TensorId,
    aux_out: ?TensorId = null,
};

/// Immutable-after-build computation graph for one model block or whole layer stack.
pub const Graph = struct {
    gpa: Allocator,
    arch: []const u8,
    tensors: std.ArrayList(Tensor) = .empty,
    nodes: std.ArrayList(Node) = .empty,

    pub fn init(gpa: Allocator, arch: []const u8) Graph {
        return .{ .gpa = gpa, .arch = arch };
    }

    pub fn deinit(g: *Graph) void {
        g.tensors.deinit(g.gpa);
        g.nodes.deinit(g.gpa);
        g.* = undefined;
    }

    pub fn addInput(g: *Graph, name: []const u8, rows: u32, cols: u32, dtype: DType) !TensorId {
        return g.addTensor(.{ .id = @intCast(g.tensors.items.len), .name = name, .rows = rows, .cols = cols, .dtype = dtype, .is_input = true });
    }

    pub fn addWeight(g: *Graph, name: []const u8, rows: u32, cols: u32, dtype: DType) !TensorId {
        return g.addTensor(.{ .id = @intCast(g.tensors.items.len), .name = name, .rows = rows, .cols = cols, .dtype = dtype, .is_weight = true });
    }

    pub fn markOutput(g: *Graph, tid: TensorId) void {
        g.tensors.items[tid].is_output = true;
    }

    pub fn addOp(g: *Graph, name: []const u8, op: Op, out_rows: u32, out_cols: u32, dtype: DType) !TensorId {
        const out_id = try g.addTensor(.{ .id = @intCast(g.tensors.items.len), .name = name, .rows = out_rows, .cols = out_cols, .dtype = dtype });
        try g.nodes.append(g.gpa, .{ .id = @intCast(g.nodes.items.len), .name = name, .op = op, .out = out_id });
        return out_id;
    }

    /// Adds a fused op producing two outputs (e.g. add_rms_norm writing updated residual and normalized activation).
    pub fn addDualOp(g: *Graph, name: []const u8, op: Op, rows: u32, cols: u32, dtype: DType) !struct { primary: TensorId, aux: TensorId } {
        const p = try g.addTensor(.{ .id = @intCast(g.tensors.items.len), .name = name, .rows = rows, .cols = cols, .dtype = dtype });
        const aux = try g.addTensor(.{ .id = @intCast(g.tensors.items.len), .name = name, .rows = rows, .cols = cols, .dtype = dtype });
        try g.nodes.append(g.gpa, .{ .id = @intCast(g.nodes.items.len), .name = name, .op = op, .out = p, .aux_out = aux });
        return .{ .primary = p, .aux = aux };
    }

    fn addTensor(g: *Graph, t: Tensor) !TensorId {
        try g.tensors.append(g.gpa, t);
        return t.id;
    }

    /// SHA-256 of a canonical encoding: arch, each tensor's shape/dtype/role, each node's op, operands and outputs.
    pub fn digest(g: *const Graph) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(digest_domain);
        putInt(&h, u32, digest_version);
        putInt(&h, u64, g.arch.len);
        h.update(g.arch);
        putInt(&h, u64, g.tensors.items.len);
        for (g.tensors.items) |t| {
            putInt(&h, u32, t.rows);
            putInt(&h, u32, t.cols);
            const roles: u8 = @as(u8, @intFromBool(t.is_weight)) | @as(u8, @intFromBool(t.is_input)) << 1 | @as(u8, @intFromBool(t.is_output)) << 2;
            h.update(&.{ @backingInt(t.dtype), roles });
        }
        putInt(&h, u64, g.nodes.items.len);
        for (g.nodes.items) |n| {
            h.update(&.{@backingInt(n.op)});
            putInt(&h, TensorId, n.out);
            if (n.aux_out) |ax| {
                h.update(&.{1});
                putInt(&h, TensorId, ax);
            } else h.update(&.{0});
            switch (n.op) {
                inline else => |payload| putPayload(&h, payload),
            }
        }
        return h.finalResult();
    }
};

/// Bump when the canonical encoding below changes, so cached genomes keyed by an older digest never match.
pub const digest_version: u32 = 1;
const digest_domain = "TF-BLOCK-GRAPH-DIGEST";

fn putInt(h: *std.crypto.hash.sha2.Sha256, comptime T: type, v: T) void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    h.update(&b);
}

/// Encodes every payload field in declaration order; f64 keeps its exact bits, so -0.0 and NaN payloads stay distinct.
fn putPayload(h: *std.crypto.hash.sha2.Sha256, payload: anytype) void {
    const info = @typeInfo(@TypeOf(payload)).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        const v = @field(payload, name);
        switch (T) {
            TensorId, u32 => putInt(h, T, v),
            f64 => putInt(h, u64, @bitCast(v)),
            bool => h.update(&.{@intFromBool(v)}),
            else => @compileError("graph digest cannot encode op field " ++ name),
        }
    }
}
