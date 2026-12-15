const std = @import("std");
const st = @import("core").safetensors;
const shards = @import("../tfp6_shards.zig");
const names = @import("../names.zig");

pub fn selected(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, files: []const [:0]const u8, layers: u32) !bool {
    if (!try shards.scan(gpa, io, dir, layers)) return false;
    for (files) |path| {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const size = std.math.cast(usize, try f.length(io)) orelse return error.BadSafetensors;
        var prefix: [8]u8 = undefined;
        if (try f.readPositionalAll(io, &prefix, 0) != 8) return error.BadSafetensors;
        const hlen = try st.headerSize(std.mem.readInt(u64, &prefix, .little), size);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const json = try arena.allocator().alloc(u8, hlen);
        if (try f.readPositionalAll(io, json, 8) != hlen) return error.BadSafetensors;
        const header = try st.parseHeader(arena.allocator(), json, size - 8 - hlen);
        try names.rejectTfq6Ambiguity(header, layers);
    }
    return true;
}
