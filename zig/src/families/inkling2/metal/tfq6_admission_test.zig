//! A TFQ pack of `moe_L*.tffp6` experts and `nonmoe-*` safetensors at Model.load's pre-device admission, no GPU.
const std = @import("std");
const cfg = @import("../config.zig");
const names = @import("../names.zig");
const plan = @import("../plan.zig");
const admission = @import("admission.zig");
const tfq5 = @import("tfq3_format").tfq5;
const tfq6 = @import("tfq3_format").tfq6;
const flat = @import("../mini_base_test.zig").buildFlatBaseJson;
const t = std.testing;

const instruct_json = @embedFile("../fixtures/mini_config.json");
const affine = "\"quantization\": {\"mode\": \"affine\", \"bits\": 4, \"group_size\": 64},";
const w13 = "model.llm.layers.0.mlp.experts.w13_weight";

const Names = struct {
    a: std.mem.Allocator,
    list: std.ArrayList([]const u8) = .empty,

    pub fn put(n: *Names, name: []const u8, _: anytype, _: []const u64) !void {
        try n.list.append(n.a, try n.a.dupe(u8, name));
    }
};

/// The tensor names the instruct checkpoint holds when its layers store experts as `prec` says.
fn checkpointNames(a: std.mem.Allocator, prec: *const [24]plan.Precision) ![]const []const u8 {
    var why: cfg.Why = .{};
    const config = try cfg.parse(a, instruct_json, &why);
    var sink: Names = .{ .a = a };
    try names.all(&config, prec, .model, &sink);
    return sink.list.items;
}

/// The pack's nonmoe shard, one BF16 element per tensor, and the index that maps every name to it.
fn nonmoe(a: std.mem.Allocator, dir: std.Io.Dir, tensors: []const []const u8) !void {
    const shard = "nonmoe-00001-of-00001.safetensors";
    var hdr: std.ArrayList(u8) = .empty;
    var index: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    for (tensors, 0..) |n, i| {
        if (i > 0) try hdr.append(a, ',');
        if (i > 0) try index.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ n, 2 * i, 2 * i + 2 });
        try index.print(a, "\"{s}\":\"{s}\"", .{ n, shard });
    }
    try hdr.append(a, '}');
    try index.appendSlice(a, "}}");
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, hdr.items.len, .little);
    const data = try a.alloc(u8, 2 * tensors.len);
    @memset(data, 0);
    try dir.writeFile(t.io, .{ .sub_path = shard, .data = try std.mem.concat(a, u8, &.{ &len, hdr.items, data }) });
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

/// Layer `layer`'s sidecar: a valid header for 128 experts' gate, up and down, and a zeroed tensor table.
fn sidecar(a: std.mem.Allocator, dir: std.Io.Dir, layer: usize) !void {
    const tensors: u32 = 3 * 128;
    const bytes = try a.alloc(u8, @sizeOf(tfq6.Tfp6Header) + tensors * @sizeOf(tfq6.Tfp6TensorMeta));
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], tfq6.magic_tfp6, .little);
    std.mem.writeInt(u32, bytes[4..8], tfq6.format_version, .little);
    std.mem.writeInt(u32, bytes[8..12], tensors, .little);
    std.mem.writeInt(u64, bytes[16..24], @sizeOf(tfq6.Tfp6Header), .little);
    try dir.writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp6", .{layer}), .data = bytes });
}

/// Layer `layer`'s `.tffp5` expert file: the header words Model.load's layout probe reads.
fn tfq5Layer(a: std.mem.Allocator, dir: std.Io.Dir, layer: usize) !void {
    var bytes: [16]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], tfq5.magic_tfp5, .little);
    std.mem.writeInt(u32, bytes[4..8], tfq5.format_version, .little);
    std.mem.writeInt(u32, bytes[8..12], 1, .little);
    try dir.writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp5", .{layer}), .data = &bytes });
}

fn pathOf(a: std.mem.Allocator, tmp: *const t.TmpDir) ![]const u8 {
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

/// Admits `dir` and checks every layer's expert format against `want`.
fn expectAdmitted(dir: []const u8, want: *const [24]plan.Precision) !void {
    var adm = try admission.admitDir(t.allocator, t.io, dir);
    defer adm.deinit(t.allocator);
    try t.expectEqualSlices(plan.Precision, want, &adm.layout.precisions);
}

test "inkling2 mini TFQ admission: a nonmoe + moe_L*.tffp6 pack is refused before Model.load looks for w13_weight" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prec: [24]plan.Precision = @splat(.tfq5);
    const tensors = try checkpointNames(a, &prec);
    for (tensors) |n| try t.expect(!std.mem.eql(u8, n, w13));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pathOf(a, &tmp);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = instruct_json });
    try nonmoe(a, tmp.dir, tensors);
    for (0..24) |i| try sidecar(a, tmp.dir, i);
    try t.expectError(error.TfqExpertSidecarsUnsupported, admission.admitDir(t.allocator, t.io, dir));
    try tmp.dir.deleteFile(t.io, "moe_L23.tffp6");
    try t.expectError(error.TfqExpertSidecarMissing, admission.admitDir(t.allocator, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L23.tffp6", .data = "short" });
    try t.expectError(error.InvalidTfqExpertSidecar, admission.admitDir(t.allocator, t.io, dir));
}

test "inkling2 mini TFQ admission: NVFP4/MXFP8 experts keep their layout beside unused, partial or malformed .tffp6" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prec: [24]plan.Precision = undefined;
    for (&prec, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    const tensors = try checkpointNames(a, &prec);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pathOf(a, &tmp);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = instruct_json });
    try nonmoe(a, tmp.dir, tensors);
    try expectAdmitted(dir, &prec);
    for (0..24) |i| try sidecar(a, tmp.dir, i);
    try expectAdmitted(dir, &prec);
    for (1..24) |i| try tmp.dir.deleteFile(t.io, try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp6", .{i}));
    try expectAdmitted(dir, &prec);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = "short" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L21.tffp6", .data = "not a sidecar header" });
    try expectAdmitted(dir, &prec);
    var partial: std.ArrayList([]const u8) = .empty;
    for (tensors) |n| if (!std.mem.startsWith(u8, n, "model.llm.layers.21.mlp.experts.")) try partial.append(a, n);
    try nonmoe(a, tmp.dir, partial.items);
    try t.expectError(error.InvalidTfqExpertSidecar, admission.admitDir(t.allocator, t.io, dir));
    try sidecar(a, tmp.dir, 21);
    try t.expectError(error.TfqExpertSidecarsUnsupported, admission.admitDir(t.allocator, t.io, dir));
}

test "inkling2 mini TFQ admission: .tffp5 experts keep their layout beside unused .tffp6; layers left to .tffp6 refuse" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prec: [24]plan.Precision = @splat(.tfq5);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pathOf(a, &tmp);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = instruct_json });
    try nonmoe(a, tmp.dir, try checkpointNames(a, &prec));
    for (0..24) |i| try tfq5Layer(a, tmp.dir, i);
    try expectAdmitted(dir, &prec);
    for (0..24) |i| try sidecar(a, tmp.dir, i);
    try expectAdmitted(dir, &prec);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L03.tffp6", .data = "short" });
    try tmp.dir.deleteFile(t.io, "moe_L04.tffp6");
    try expectAdmitted(dir, &prec);
    for (12..24) |i| try tmp.dir.deleteFile(t.io, try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp5", .{i}));
    try t.expectError(error.TfqExpertSidecarsUnsupported, admission.admitDir(t.allocator, t.io, dir));
    try tmp.dir.deleteFile(t.io, "moe_L20.tffp6");
    try t.expectError(error.TfqExpertSidecarMissing, admission.admitDir(t.allocator, t.io, dir));
    for (12..24) |i| try tfq5Layer(a, tmp.dir, i);
    try expectAdmitted(dir, &prec);
}

test "inkling2 mini TFQ admission: an MLX affine pack never reads .tffp6 files" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try flat(a, "inkling2_loop", "\"eos_token_id\": [199999],", "\"vision_config\": null,", affine);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pathOf(a, &tmp);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = json });
    try nonmoe(a, tmp.dir, &.{ "model.language_model.embed_tokens.weight", "lm_head.weight" });
    for (0..24) |i| try sidecar(a, tmp.dir, i);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L05.tffp6", .data = "short" });
    var adm = try admission.admitDir(t.allocator, t.io, dir);
    defer adm.deinit(t.allocator);
    try t.expectEqual(cfg.Quant.mlx_affine4, adm.config.quant);
}
