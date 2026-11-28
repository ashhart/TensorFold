//! Upload a validated TFPW expert layer's rank-local rows and columns without changing stored weights.
const std = @import("std");
const tf = @import("tfq3.zig");
const fmt = @import("tfq3_format.zig");
const part = @import("tfq3_partition.zig");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

pub fn load(a: std.mem.Allocator, io: std.Io, d: *const Driver, path: []const u8, tables: u64, cut: part.Cut, experts: u32, layer: u32) !tf.OwnedMoeLayer {
    _ = try part.Cut.init(cut.dims, cut.whole_inter, cut.first, cut.count);
    if (tables == 0) return error.MissingTfq3Tables;
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const len = std.math.cast(usize, stat.size) orelse return error.InvalidTfq3Shard;
    var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const bytes = map.memory;
    const parsed = try fmt.validateTfpw(bytes, experts, @intCast(cut.dims), @intCast(cut.whole_inter), layer);
    if (parsed.has_tfq4) return error.UnsupportedTfq4Partition;
    const h = parsed.header;
    const source_w = bytes[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.stream_words)) * 4];
    const source_s = bytes[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.scale_halfs)) * 2];
    var words: usize = 0;
    for (parsed.metas) |m| words = try std.math.add(usize, words, try cut.wordCount(m.b_bits));
    const scales = try std.math.mul(usize, experts, try cut.scaleCount());
    var wb = try DeviceBuffer.alloc(d, try std.math.mul(usize, words, 4));
    errdefer wb.free();
    var sb = try DeviceBuffer.alloc(d, try std.math.mul(usize, scales, 2));
    errdefer sb.free();
    const metas = try a.alloc(fmt.TfpwExpertMeta, experts);
    defer a.free(metas);
    var wo: usize = 0;
    var so: usize = 0;
    for (parsed.metas, metas) |m, *dest| {
        const one = try part.repack(a, cut, m, source_w, source_s);
        defer one.deinit(a);
        dest.* = one.meta;
        inline for (.{ "gate", "up", "down" }) |name| {
            @field(dest.*, name ++ "_word_off") = try std.math.add(u64, @field(dest.*, name ++ "_word_off"), wo);
            const sc = std.math.cast(u32, so) orelse return error.InvalidTfq3Shard;
            @field(dest.*, name ++ "_sc_off") = try std.math.add(u32, @field(dest.*, name ++ "_sc_off"), sc);
        }
        if (dest.reserved[1] != 0) dest.reserved[0] = try std.math.add(u32, dest.reserved[0], std.math.cast(u32, wo) orelse return error.InvalidTfq3Shard);
        try wb.upload(wo * 4, one.words);
        try sb.upload(so * 2, one.scales);
        wo += one.words.len / 4;
        so += one.scales.len / 2;
    }
    if (wo != words or so != scales) return error.InvalidTfq3Shard;
    var mb = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(metas));
    errdefer mb.free();
    return .{ .layer = .{
        .weights = wb.ptr,
        .scales = sb.ptr,
        .metas = mb.ptr,
        .tables = tables,
        .experts = experts,
        .dims = @intCast(cut.dims),
        .inter = @intCast(cut.count),
        .inter_offset = @intCast(cut.first),
    }, .w_buf = wb, .s_buf = sb, .m_buf = mb };
}
