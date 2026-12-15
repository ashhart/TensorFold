//! TFQ-4.50's per-layer expert sidecars at admission: one moe_LNN.tffp6 per MoE layer, none for a dense layer.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");

const format = @import("tfq3_format").tfq6;

/// The container's own flags, ordering and extents: tensor records, scales, vectors, then words inside `size` bytes.
pub fn fits(h: format.Tfp6Header, size: u64) bool {
    return problem(h, size) == null;
}

/// The first section of `h` that a `size`-byte file cannot hold, as the core shard validator checks it, or null.
pub fn problem(h: format.Tfp6Header, size: u64) ?[]const u8 {
    const a = format.align_16k;
    if (h.flags & ~format.valid_hdr_flags != 0) return "its header flags name no TFQ v6 feature";
    if (h.off_scales % a != 0 or h.off_su_sv % a != 0 or h.off_weights % a != 0) return "a section starts off a 16 KiB boundary";
    if (h.off_meta < @sizeOf(format.Tfp6Header)) return "its tensor records start inside the header";
    const records = std.math.mul(u64, h.num_tensors, @sizeOf(format.Tfp6TensorMeta)) catch unreachable; // u32 x 128
    if (!within(h.off_meta, records, h.off_scales)) return "its tensor records run past the scales";
    const scales = std.math.mul(u64, h.total_scale_halfs, 2) catch return "its scale count overflows";
    if (!within(h.off_scales, scales, h.off_su_sv)) return "its scales run past the vectors";
    if (h.off_su_sv > h.off_weights) return "its vectors start past the weight words";
    const words = std.math.mul(u64, h.total_weight_words, 4) catch return "its weight word count overflows";
    if (!within(h.off_weights, words, size)) return "its weight words run past the end of the file";
    return null;
}

fn within(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

/// The sidecars' total bytes, or null with `why` naming the first missing, stray or malformed one.
pub fn check(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: cfg.Config, why: *[]const u8) !?u64 {
    var total: u64 = 0;
    for (0..c.layers) |layer| {
        var buf: [32]u8 = undefined;
        const name = try names.sidecarName(&buf, layer);
        const path = try std.fs.path.join(a, &.{ dir, name });
        const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch |e| {
            if (e == error.FileNotFound and !c.isMoe(layer)) continue;
            why.* = try std.fmt.allocPrint(a, "{s}: {t} (layer {d} routes to experts)", .{ name, e, layer });
            return null;
        };
        defer f.close(io);
        if (!c.isMoe(layer)) {
            why.* = try std.fmt.allocPrint(a, "{s} is present, but layer {d} is dense (first_k_dense_replace {d})", .{ name, layer, c.dense_layers });
            return null;
        }
        const size = try f.length(io);
        var head: [@sizeOf(format.Tfp6Header)]u8 = @splat(0);
        const got = if (size >= head.len) try f.readPositionalAll(io, &head, 0) else 0;
        const h = std.mem.bytesToValue(format.Tfp6Header, &head);
        if (got != head.len or size % format.align_16k != 0 or h.magic != format.magic_tfp6 or h.version != format.format_version) {
            why.* = try std.fmt.allocPrint(a, "{s} is not a TFQ v6 sidecar (16 KiB-aligned, magic TFP6, version 6)", .{name});
            return null;
        }
        if (problem(h, size)) |what| {
            why.* = try std.fmt.allocPrint(a, "{s} is not a whole TFQ v6 sidecar: {s} ({d} bytes)", .{ name, what, size });
            return null;
        }
        if (h.num_tensors != names.sidecarTensors(c)) {
            why.* = try std.fmt.allocPrint(a, "{s} holds {d} tensors; {d} routed experts and {d} shared need {d}", .{ name, h.num_tensors, c.experts, @min(c.shared, 1), names.sidecarTensors(c) });
            return null;
        }
        total += size;
    }
    if (try firstTffp6(a, io, dir, c)) |name| {
        why.* = try std.fmt.allocPrint(a, "{s} names no layer of this {d}-layer model", .{ name, c.layers });
        return null;
    }
    return total;
}

/// The first .tffp6 file in `dir`, if any: a BF16 checkpoint stores none.
pub fn stray(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return firstTffp6(a, io, dir, null);
}

/// The first .tffp6 that is not some layer's sidecar name (with `c`), or any .tffp6 (without it).
fn firstTffp6(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: ?cfg.Config) !?[]const u8 {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return null;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (!std.mem.endsWith(u8, e.name, ".tffp6")) continue;
        const known = if (c) |cc| for (0..cc.layers) |layer| {
            var buf: [32]u8 = undefined;
            if (std.mem.eql(u8, e.name, try names.sidecarName(&buf, layer))) break true;
        } else false else false;
        if (!known) return try a.dupe(u8, e.name);
    }
    return null;
}

/// One sidecar's routed eNNN and shared projections bound and checked: the container, every XXH64 and each shape.
pub fn bind(a: std.mem.Allocator, bytes: []const u8, c: cfg.Config) !@import("tfq3_format").tfq6_moe_layout.Layer {
    return @import("tfq3_format").tfq6_moe_layout.read(a, bytes, .{
        .experts = c.experts,
        .hidden = c.hidden,
        .intermediate = c.moe_inter,
        .shared_intermediate = if (c.shared > 0) c.sharedInter() else null,
    });
}
