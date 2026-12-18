//! Inkling 2 Mini TFQ routed-expert sidecars (`moe_L{NN}.tffp6`): header checks and their refusal on every engine.
const std = @import("std");
const tfq6 = @import("tfq3_format").tfq6;
const Why = @import("config.zig").Why;

/// The refusal of a complete pack, on every backend: no engine has kernels for these experts.
pub const unsupported = "no native Inkling 2 Mini engine runs .tffp6 expert sidecars yet: " ++
    "they read NVFP4/MXFP8 safetensors experts and .tffp5 or .tffpw TFQ experts";

/// Layer `layer`'s sidecar file name, as the pack writes it.
pub fn name(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

/// Whether `dir` holds layer `layer`'s sidecar.
pub fn present(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) bool {
    var buf: [32]u8 = undefined;
    const path = std.fs.path.join(gpa, &.{ dir, name(&buf, layer) catch return false }) catch return false;
    defer gpa.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Validates one sidecar's header and tensor table bounds; false when the file does not exist.
fn header(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize, experts: u32, why: *Why) !bool {
    var buf: [32]u8 = undefined;
    const file = try name(&buf, layer);
    const path = try std.fs.path.join(gpa, &.{ dir, file });
    defer gpa.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => |e| return e,
    };
    defer f.close(io);
    const size = try f.length(io);
    var h: [@sizeOf(tfq6.Tfp6Header)]u8 = undefined;
    if (try f.readPositionalAll(io, &h, 0) != h.len) {
        why.set("{s} is {d} bytes, shorter than a TFQ sidecar header", .{ file, size });
        return error.InvalidTfqExpertSidecar;
    }
    const magic = std.mem.readInt(u32, h[0..4], .little);
    const version = std.mem.readInt(u32, h[4..8], .little);
    const flags = std.mem.readInt(u32, h[12..16], .little);
    if (magic != tfq6.magic_tfp6 or version != tfq6.format_version or (flags & ~tfq6.valid_hdr_flags) != 0) {
        why.set("{s} is not a TFQ expert sidecar (magic 0x{x:0>8}, version {d}, flags 0x{x})", .{ file, magic, version, flags });
        return error.InvalidTfqExpertSidecar;
    }
    const tensors = std.mem.readInt(u32, h[8..12], .little);
    if (tensors != @as(u64, experts) * 3) {
        why.set("{s} holds {d} tensors, not gate, up and down for each of {d} routed experts", .{ file, tensors, experts });
        return error.InvalidTfqExpertSidecar;
    }
    const meta = std.mem.readInt(u64, h[16..24], .little);
    const table = @as(u64, tensors) * @sizeOf(tfq6.Tfp6TensorMeta);
    if (meta < h.len or meta > size or table > size - meta) {
        why.set("{s}'s tensor table at byte {d} runs past its {d} bytes", .{ file, meta, size });
        return error.InvalidTfqExpertSidecar;
    }
    return true;
}

/// Nothing when no layer of `need` has a sidecar; else a refusal of the layers in `need`, its reason in `why`.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, need: []const bool, experts: u32, why: *Why) !void {
    var found: u32 = 0;
    var needed: u32 = 0;
    var missing: ?u32 = null;
    for (need, 0..) |n, i| {
        if (!n) continue;
        needed += 1;
        if (try header(gpa, io, dir, i, experts, why)) {
            found += 1;
        } else if (missing == null) missing = @intCast(i);
    }
    if (found == 0) return;
    if (missing) |i| {
        var buf: [32]u8 = undefined;
        why.set("this TFQ pack is incomplete: {s} is missing ({d} of {d} layers without other experts have .tffp6 sidecars)", .{ try name(&buf, i), found, needed });
        return error.TfqExpertSidecarMissing;
    }
    why.set("this TFQ pack keeps its routed experts in {d} moe_L*.tffp6 sidecars; {s}", .{ found, unsupported });
    return error.TfqExpertSidecarsUnsupported;
}
