//! Graph digest: every input edge, output binding and op parameter is part of the key, labels are not.
const std = @import("std");
const ir = @import("ir.zig");
const recipes = @import("recipes.zig");
const testing = std.testing;

fn sameDigest(x: *const ir.Graph, y: *const ir.Graph) bool {
    return std.mem.eql(u8, &x.digest(), &y.digest());
}

/// out = add(input0, rhs) over three 1x1 f32 tensors under one arch string.
fn addGraph(a: std.mem.Allocator, rhs: ir.TensorId) !ir.Graph {
    var g = ir.Graph.init(a, "toy");
    errdefer g.deinit();
    const in0 = try g.addInput("input0", 1, 1, .f32);
    const in1 = try g.addInput("input1", 1, 1, .f32);
    std.debug.assert(in0 == 0 and in1 == 1);
    g.markOutput(try g.addOp("out", .{ .add = .{ .a = in0, .b = rhs } }, 1, 1, .f32));
    return g;
}

test "graph digest: add(input0, input1) and add(input0, input0) get different keys" {
    var x = try addGraph(testing.allocator, 1);
    defer x.deinit();
    var y = try addGraph(testing.allocator, 0);
    defer y.deinit();
    try testing.expect(!sameDigest(&x, &y));
}

/// One node per op kind, every 4x4 f32, so any operand can point at any other tensor without changing a shape.
fn everyOpGraph(a: std.mem.Allocator) !ir.Graph {
    var g = ir.Graph.init(a, "every-op");
    errdefer g.deinit();
    const x = try g.addInput("x", 4, 4, .f32);
    const y = try g.addInput("y", 4, 4, .f32);
    const w = try g.addWeight("w", 4, 4, .f32);
    const n = try g.addOp("norm", .{ .rms_norm = .{ .x = x, .w = w, .eps = 1e-6 } }, 4, 4, .f32);
    const s = try g.addOp("sum", .{ .add = .{ .a = n, .b = y } }, 4, 4, .f32);
    const f = try g.addDualOp("fused", .{ .add_rms_norm = .{ .a = s, .b = x, .w = w, .eps = 1e-5 } }, 4, 4, .f32);
    const l = try g.addOp("lin", .{ .linear = .{ .x = f.primary, .w = w, .out_cols = 4 } }, 4, 4, .f32);
    const m = try g.addOp("mul", .{ .silu_mul = .{ .gate = l, .up = f.aux } }, 4, 4, .f32);
    const r = try g.addOp("rope", .{ .rope_apply = .{ .x = m, .head_dim = 2, .pos = 7, .theta = 10000.0 } }, 4, 4, .f32);
    const at = try g.addOp("attn", .{ .attn_dot = .{ .q = r, .k = m, .v = l, .head_dim = 2, .scale = 0.5, .causal = true } }, 4, 4, .f32);
    g.markOutput(try g.addOp("kda", .{ .kda_decay_step = .{ .state = at, .k = x, .v = y, .decay = 0.9 } }, 4, 4, .f32));
    return g;
}

fn changed(comptime T: type, v: T, tensor_count: usize) T {
    return switch (T) {
        ir.TensorId => @intCast((v + 1) % tensor_count),
        u32 => v +% 1,
        f64 => std.math.nextAfter(f64, v, std.math.inf(f64)),
        bool => !v,
        else => @compileError("no mutation for " ++ @typeName(T)),
    };
}

/// Changes each payload field, output and aux output of every node in turn; each change must move the key.
fn sweep(g: *ir.Graph) !usize {
    const base = g.digest();
    const nt = g.tensors.items.len;
    var fields: usize = 0;
    for (g.nodes.items) |*node| {
        switch (node.op) {
            inline else => |*payload| {
                const info = @typeInfo(@TypeOf(payload.*)).@"struct";
                inline for (info.field_names, info.field_types) |name, T| {
                    const saved = @field(payload.*, name);
                    @field(payload.*, name) = changed(T, saved, nt);
                    try testing.expect(!std.mem.eql(u8, &base, &g.digest()));
                    @field(payload.*, name) = saved;
                    fields += 1;
                }
            },
        }
        const out = node.out;
        node.out = changed(ir.TensorId, out, nt);
        try testing.expect(!std.mem.eql(u8, &base, &g.digest()));
        node.out = out;
        const aux = node.aux_out;
        node.aux_out = if (aux) |ax| changed(ir.TensorId, ax, nt) else node.out;
        try testing.expect(!std.mem.eql(u8, &base, &g.digest()));
        if (aux != null) {
            node.aux_out = null;
            try testing.expect(!std.mem.eql(u8, &base, &g.digest()));
        }
        node.aux_out = aux;
        try testing.expectEqualSlices(u8, &base, &g.digest());
    }
    return fields;
}

test "graph digest: changing any single operand, parameter or output binding changes the key" {
    var g = try everyOpGraph(testing.allocator);
    defer g.deinit();
    var seen: std.EnumSet(std.meta.Tag(ir.Op)) = .empty;
    for (g.nodes.items) |node| seen.insert(node.op);
    try testing.expectEqual(seen.count(), @TypeOf(seen).len);
    var want: usize = 0;
    inline for (@typeInfo(ir.Op).@"union".field_types) |T| want += @typeInfo(T).@"struct".field_names.len;
    try testing.expectEqual(want, try sweep(&g));
    for ([_]bool{ false, true }) |fused| {
        var layer = try recipes.buildLlamaLayer(testing.allocator, .{ .rows = 2, .hidden = 8, .inter = 16, .head_dim = 4 }, fused);
        defer layer.graph.deinit();
        try testing.expect(try sweep(&layer.graph) > 0);
    }
}

test "graph digest: recipe parameters alone move the key under a fixed arch, shapes and op tags" {
    const a = testing.allocator;
    const dims: recipes.LlamaDims = .{ .rows = 2, .hidden = 8, .inter = 16, .head_dim = 4 };
    var base = try recipes.buildLlamaLayer(a, dims, false);
    defer base.graph.deinit();
    var variants = [_]recipes.LlamaDims{ dims, dims, dims, dims };
    variants[0].pos = 4;
    variants[1].eps = 1e-5;
    variants[2].theta = 10000.0;
    // variants[3] keeps every parameter, so it is the equal-key control.
    for (variants, 0..) |d, i| {
        var other = try recipes.buildLlamaLayer(a, d, false);
        defer other.graph.deinit();
        try testing.expectEqual(i != 3, !sameDigest(&base.graph, &other.graph));
    }
    var fused = try recipes.buildLlamaLayer(a, dims, true);
    defer fused.graph.deinit();
    fused.graph.arch = base.graph.arch;
    try testing.expect(!sameDigest(&base.graph, &fused.graph));
}

test "graph digest: rebuilt graphs agree and tensor or node labels do not enter the key" {
    var x = try everyOpGraph(testing.allocator);
    defer x.deinit();
    var y = try everyOpGraph(testing.allocator);
    defer y.deinit();
    try testing.expect(sameDigest(&x, &y));
    for (y.tensors.items) |*t| t.name = "renamed";
    for (y.nodes.items) |*n| n.name = "renamed";
    try testing.expect(sameDigest(&x, &y));
    y.arch = "every-op2";
    try testing.expect(!sameDigest(&x, &y));
}

fn le(list: *std.ArrayList(u8), comptime T: type, v: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try list.appendSlice(testing.allocator, &b);
}

test "graph digest: the canonical encoding is pinned byte for byte" {
    const a = testing.allocator;
    var g = ir.Graph.init(a, "pin");
    defer g.deinit();
    const x = try g.addInput("x", 1, 2, .f32);
    const w = try g.addWeight("w", 1, 2, .bf16);
    const s = try g.addOp("s", .{ .add = .{ .a = x, .b = x } }, 1, 2, .f32);
    g.markOutput(try g.addOp("o", .{ .attn_dot = .{ .q = s, .k = x, .v = w, .head_dim = 2, .scale = 0.5, .causal = true } }, 1, 2, .f32));

    var enc: std.ArrayList(u8) = .empty;
    defer enc.deinit(a);
    try enc.appendSlice(a, "TF-BLOCK-GRAPH-DIGEST");
    try le(&enc, u32, 1);
    try le(&enc, u64, 3);
    try enc.appendSlice(a, "pin");
    try le(&enc, u64, 4);
    const tensors = [_][2]u8{ .{ 0, 2 }, .{ 1, 1 }, .{ 0, 0 }, .{ 0, 4 } };
    for (tensors) |dtype_roles| {
        try le(&enc, u32, 1);
        try le(&enc, u32, 2);
        try enc.appendSlice(a, &dtype_roles);
    }
    try le(&enc, u64, 2);
    try enc.appendSlice(a, &.{ 1, 2, 0, 0, 0, 0, 0, 0 });
    try enc.appendSlice(a, &.{ 6, 3, 0, 0, 2, 0, 0, 0, 1, 0, 2, 0, 0, 0 });
    try le(&enc, u64, @bitCast(@as(f64, 0.5)));
    try enc.append(a, 1);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(enc.items, &want, .{});
    try testing.expectEqualSlices(u8, &want, &g.digest());
    try testing.expectEqual(@as(u32, 1), ir.digest_version);
}
