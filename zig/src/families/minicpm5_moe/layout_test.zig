//! The release index's 228 tensors and total_size against the layout the config implies, byte for byte.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");
const release = @import("config_test.zig").release;

pub const release_index = @embedFile("fixtures/model.safetensors.index.json");

pub fn releaseConfig(a: std.mem.Allocator) !cfg.Config {
    var why: []const u8 = "";
    return (try cfg.parse(a, release, &why)) orelse error.TestUnexpectedRefusal;
}

test "layout: the TFQ-4.50 non-expert file holds exactly the tensors the config implies, and its total_size" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try releaseConfig(a);
    const want = try names.list(a, c, .tfq);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, release_index, .{});
    const map = v.object.get("weight_map").?.object;
    try std.testing.expectEqual(@as(usize, 228), want.len);
    try std.testing.expectEqual(map.count(), want.len);
    for (want) |t| try std.testing.expectEqualStrings("model-nonmoe-00001-of-00001.safetensors", map.get(t.name).?.string);
    // 228 BF16 tensors plus 27 float32 correction biases: the release's own metadata.total_size
    try std.testing.expectEqual(@as(u64, 2656162688), names.totalBytes(want));
    try std.testing.expectEqual(@as(i64, 2656162688), v.object.get("metadata").?.object.get("total_size").?.integer);
}

test "layout: gated q_proj rows and the router's float32 bias are what make total_size add up" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try releaseConfig(a);
    const gated = names.totalBytes(try names.list(a, c, .tfq));
    c.gated = false;
    try std.testing.expectEqual(gated - 28 * 4096 * 2048 * 2, names.totalBytes(try names.list(a, c, .tfq)));
    c = try releaseConfig(a);
    var as_bf16: u64 = 0;
    for (try names.list(a, c, .tfq)) |t| as_bf16 += if (t.dtype == .f32) t.bytes() / 2 else t.bytes();
    try std.testing.expectEqual(gated - 27 * 160 * 2, as_bf16);
}

test "layout: the BF16 layout adds each MoE layer's 160 experts and its shared MLP under the dense names" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try releaseConfig(a);
    const full = try names.list(a, c, .bf16);
    try std.testing.expectEqual(@as(usize, 228 + 27 * (160 * 3 + 3)), full.len);
    var expert_bytes: u64 = 0;
    for (full) |t| if (std.mem.indexOf(u8, t.name, ".mlp.experts.") != null or std.mem.indexOf(u8, t.name, ".mlp.shared_experts.") != null) {
        expert_bytes += t.bytes();
    };
    try std.testing.expectEqual(names.expertParams(c) * 27 * 2, expert_bytes);
    try std.testing.expectEqual(@as(u64, 3 * 2048 * (160 * 512 + 512)), names.expertParams(c));
    const find = struct {
        fn f(list: []const names.Tensor, name: []const u8) ?names.Tensor {
            for (list) |t| if (std.mem.eql(u8, t.name, name)) return t;
            return null;
        }
    }.f;
    const e = find(full, "model.layers.27.mlp.experts.159.down_proj.weight").?;
    try std.testing.expectEqual(@as(u64, 2048), e.rows);
    try std.testing.expectEqual(@as(u64, 512), e.cols);
    const s = find(full, "model.layers.1.mlp.shared_experts.gate_proj.weight").?;
    try std.testing.expectEqual(@as(u64, 512), s.rows);
    try std.testing.expect(find(full, "model.layers.0.mlp.experts.0.gate_proj.weight") == null);
    try std.testing.expect(find(full, "model.layers.0.mlp.gate_proj.weight") != null);
    try std.testing.expectEqual(@as(u32, 483), names.sidecarTensors(c));
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("moe_L01.tffp6", try names.sidecarName(&buf, 1));
    try std.testing.expectEqualStrings("moe_L27.tffp6", try names.sidecarName(&buf, 27));
}
