//! Checked Metal UTQ store allocation sizing matching `store.zig` (`StoreFor.loadPlan`).

const std = @import("std");
const utq = @import("core").utq;

fn alignUp16(v: usize) !usize {
    const added = std.math.add(usize, v, 15) catch return error.Overflow;
    return added & ~@as(usize, 15);
}

/// Checked Metal store buffer bytes matching `StoreFor.loadPlan` (realigned copy or buffered payload upper bound).
pub fn planBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, cp: *const utq.plan.CheckpointPlan) !usize {
    var total: usize = utq.luts.canonical_blob.len;
    const root = try std.Io.Dir.cwd().realPathFileAlloc(io, dir, a);
    defer a.free(root);
    const vals = cp.trellis.values();
    for (cp.shards) |rel| {
        var data_start: ?usize = null;
        var needs_realign = false;
        var cursor: usize = 0;
        for (vals) |e| {
            if (e.kind == .embedding or !std.mem.eql(u8, e.shard_rel, rel)) continue;
            const ds = std.math.cast(usize, e.data_start) orelse return error.Overflow;
            if (data_start) |prev| {
                if (prev != ds) return error.InvalidDataOffsets;
            } else data_start = ds;
            const rw = std.math.sub(u64, e.words_off, e.data_start) catch return error.InvalidDataOffsets;
            const rs = std.math.sub(u64, e.scales_off, e.data_start) catch return error.InvalidDataOffsets;
            const rg = std.math.sub(u64, e.signs_off, e.data_start) catch return error.InvalidDataOffsets;
            if ((rw & 3) != 0 or (rs & 3) != 0 or (rg & 3) != 0) needs_realign = true;
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.words_bytes) orelse return error.Overflow));
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.scales_bytes) orelse return error.Overflow));
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.signs_bytes) orelse return error.Overflow));
        }
        const ds = data_start orelse continue;
        if (needs_realign) {
            total = try std.math.add(usize, total, @max(cursor, 16));
        } else {
            const path = try utq.paths.resolveContainedRegularFile(a, io, root, dir, rel);
            defer a.free(path);
            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer file.close(io);
            const file_len = std.math.cast(usize, (try file.stat(io)).size) orelse return error.Overflow;
            if (ds > file_len) return error.InvalidDataOffsets;
            total = try std.math.add(usize, total, @max(file_len - ds, 16));
        }
    }
    return total;
}
