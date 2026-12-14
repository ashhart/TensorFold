//! Read-only adapter from Python's mapped checkpoint to the host binary64 TFQ5 reference matvec.
const std = @import("std");
const tf = @import("tfq5");
const geometry = @import("moe_geometry");
const Layer = struct {
    shard: tf.Tfp5Shard,
    projections: [geometry.experts][3]*align(1) const tf.Tfp5TensorMeta,
};
var layers: []?Layer = &.{};
var hidden_size: usize = 0;
var intermediate_size: usize = 0;

export fn configure(count: usize, experts: usize, top: usize, hidden: usize, intermediate: usize) c_int {
    if (count == 0 or experts != geometry.experts or top != geometry.top or hidden == 0 or intermediate != geometry.intermediate) return 1;
    const fresh = std.heap.page_allocator.alloc(?Layer, count) catch return 1;
    @memset(fresh, null);
    if (layers.len != 0) std.heap.page_allocator.free(layers);
    layers = fresh;
    hidden_size = hidden;
    intermediate_size = intermediate;
    return 0;
}
var lut: []align(1) const u16 = &.{};

export fn setTables(data: [*]const u8, len: usize) c_int {
    const tables = tf.validatePwV5Tables(data[0..len]) catch return 1;
    lut = tables.lut_fp16;
    return 0;
}
export fn setLayer(layer: usize, data: [*]const u8, len: usize) c_int {
    if (layer >= layers.len) return 1;
    const shard = tf.validateTfp5Shard(data[0..len]) catch return 1;
    var result: Layer = .{ .shard = shard, .projections = undefined };
    var seen: [geometry.experts][3]bool = @splat(@splat(false));
    for (shard.metas) |*m| {
        const key = tf.mixed.parseMoeTensorName(m.nameSlice()) orelse return 1;
        const index: usize = switch (key.proj) {
            .gate => 0,
            .up => 1,
            .down => 2,
        };
        if (key.expert >= seen.len or seen[key.expert][index] or m.isMixed()) return 1;
        if (m.r != (if (index == 2) hidden_size else intermediate_size) or m.c != (if (index == 2) intermediate_size else hidden_size)) return 1;
        seen[key.expert][index] = true;
        result.projections[key.expert][index] = m;
    }
    for (seen) |slots| for (slots) |exists| {
        if (!exists) return 1;
    };
    layers[layer] = result;
    return 0;
}
export fn project(layer: usize, expert: usize, index: usize, x: [*]const f32, n: usize, y: [*]f64, width: usize) c_int {
    if (lut.len == 0 or layer >= layers.len or expert >= geometry.experts or index >= 3) return 1;
    const l = &(layers[layer] orelse return 1);
    const m = l.projections[expert][index];
    if (m.c != n or m.r != width) return 1;
    tf.matvecRef(l.shard.tensorWords(m), l.shard.tensorScales(m), m.r, m.c, m.rate_x2, lut, l.shard.tensorSu(m), l.shard.tensorSv(m), x[0..n], y[0..width]) catch return 1;
    return 0;
}
