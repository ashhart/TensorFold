//! TFQ `moe_L*.tffp6` expert sidecars: header checks, layer count and the detector's refusal, on host.
const std = @import("std");
const tfq6 = @import("tfq3_format").tfq6;
const cfg = @import("config.zig");
const names = @import("names.zig");
const plan = @import("plan.zig");
const sidecars = @import("tfq6_sidecars.zig");
const st = @import("core").safetensors;
const t = std.testing;

/// A sidecar header for `tensors` tensors, its tensor table zeroed; `cut` drops that many bytes from the end.
pub fn write(dir: std.Io.Dir, layer: usize, magic: u32, tensors: u32, cut: usize) !void {
    const table = @as(usize, tensors) * @sizeOf(tfq6.Tfp6TensorMeta);
    const bytes = try t.allocator.alloc(u8, @sizeOf(tfq6.Tfp6Header) + table);
    defer t.allocator.free(bytes);
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], magic, .little);
    std.mem.writeInt(u32, bytes[4..8], tfq6.format_version, .little);
    std.mem.writeInt(u32, bytes[8..12], tensors, .little);
    std.mem.writeInt(u32, bytes[12..16], tfq6.flag_a8_hadamard, .little);
    std.mem.writeInt(u64, bytes[16..24], @sizeOf(tfq6.Tfp6Header), .little);
    var buf: [32]u8 = undefined;
    try dir.writeFile(t.io, .{ .sub_path = try sidecars.name(&buf, layer), .data = bytes[0 .. bytes.len - cut] });
}

const every: [24]bool = @splat(true);

fn expectWhy(err: anyerror, text: []const u8, dir: []const u8, need: []const bool) !void {
    var why: cfg.Why = .{};
    try t.expectError(err, sidecars.check(t.allocator, t.io, dir, need, 128, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), text) != null);
    try t.expect(std.mem.indexOf(u8, why.text(), "TFP") == null);
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, why.text(), at, "TFQ")) |i| : (at = i + 3) {
        try t.expect(i + 3 == why.text().len or !std.ascii.isDigit(why.text()[i + 3]));
    }
}

test "inkling2 TFQ sidecars: a complete pack is refused by name, an incomplete or malformed one names its file" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var why: cfg.Why = .{};
    try sidecars.check(t.allocator, t.io, dir, &every, 128, &why);
    for (0..24) |i| try write(tmp.dir, i, tfq6.magic_tfp6, 3 * 128, 0);
    try expectWhy(error.TfqExpertSidecarsUnsupported, "routed experts in 24 moe_L*.tffp6 sidecars; " ++ sidecars.unsupported, dir, &every);
    try tmp.dir.deleteFile(t.io, "moe_L05.tffp6");
    try expectWhy(error.TfqExpertSidecarMissing, "moe_L05.tffp6 is missing (23 of 24 layers without other experts", dir, &every);
    try write(tmp.dir, 5, tfq6.magic_tfp6 + 1, 3 * 128, 0);
    try expectWhy(error.InvalidTfqExpertSidecar, "moe_L05.tffp6 is not a TFQ expert sidecar", dir, &every);
    var rest = every;
    rest[5] = false;
    try expectWhy(error.TfqExpertSidecarsUnsupported, "routed experts in 23 moe_L*.tffp6 sidecars", dir, &rest);
    @memset(rest[0..12], false);
    try tmp.dir.deleteFile(t.io, "moe_L13.tffp6");
    try expectWhy(error.TfqExpertSidecarMissing, "moe_L13.tffp6 is missing (11 of 12 layers", dir, &rest);
    try sidecars.check(t.allocator, t.io, dir, &@as([24]bool, @splat(false)), 128, &why);
    try write(tmp.dir, 13, tfq6.magic_tfp6, 3 * 128, 0);
    try write(tmp.dir, 5, tfq6.magic_tfp6, 2 * 128, 0);
    try expectWhy(error.InvalidTfqExpertSidecar, "holds 256 tensors, not gate, up and down for each of 128", dir, &every);
    try write(tmp.dir, 5, tfq6.magic_tfp6, 3 * 128, 1);
    try expectWhy(error.InvalidTfqExpertSidecar, "moe_L05.tffp6's tensor table at byte 64 runs past its", dir, &every);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L05.tffp6", .data = "short" });
    try expectWhy(error.InvalidTfqExpertSidecar, "moe_L05.tffp6 is 5 bytes, shorter than a TFQ sidecar header", dir, &every);
    try write(tmp.dir, 5, tfq6.magic_tfp6, 3 * 128, 0);
    try expectWhy(error.TfqExpertSidecarsUnsupported, "24 moe_L*.tffp6 sidecars", dir, &every);
}

test "inkling2 TFQ sidecars: the expert detector names a .tffp6 sidecar layer tfq6, refused by name downstream" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prec: [2]plan.Precision = undefined;
    const empty: st.Header = .empty;
    try t.expectError(error.NoExperts, names.precisionsWithDir(t.allocator, t.io, empty, 2, dir, &prec));
    try write(tmp.dir, 0, tfq6.magic_tfp6, 3 * 128, 0);
    try t.expect(sidecars.present(t.allocator, t.io, dir, 0) and !sidecars.present(t.allocator, t.io, dir, 1));
    // Detection names the layer .tfq6; an engine without tfq6 kernels refuses it by name downstream.
    try names.precisionsWithDir(t.allocator, t.io, empty, 1, dir, prec[0..1]);
    try t.expectEqual(plan.Precision.tfq6, prec[0]);
    var w13: st.Header = .empty;
    for (0..2) |i| {
        const key = try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp.experts.w13_weight", .{i});
        try w13.put(a, key, .{ .dtype = .u8, .rank = 0, .shape = @splat(0), .begin = 0, .end = 0 });
    }
    try names.precisionsWithDir(t.allocator, t.io, w13, 2, dir, &prec);
    try t.expectEqual([2]plan.Precision{ .nvfp4, .nvfp4 }, prec);
}
