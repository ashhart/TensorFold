const std = @import("std");
const config = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const LayerKeep = struct {
    sublayer_id: i32, // >= 0 for target block ffn_sub_idx, -1 for mtp_layers.0
    keep_ids: []u16,
};

pub const ExpertKeepMap = struct {
    gpa: Allocator,
    entries: []LayerKeep,

    pub fn load(gpa: Allocator, path: []const u8) !ExpertKeepMap {
        const data = try config.readFileAlloc(gpa, path);
        defer gpa.free(data);

        if (data.len < 12 or !std.mem.eql(u8, data[0..8], "TFEMAP01")) return error.InvalidExpertMap;
        const num_layers = std.mem.readInt(u32, data[8..12], .little);
        var entries = try gpa.alloc(LayerKeep, num_layers);
        errdefer gpa.free(entries);

        var off: usize = 12;
        var built: usize = 0;
        errdefer {
            for (entries[0..built]) |e| gpa.free(e.keep_ids);
        }
        for (0..num_layers) |i| {
            if (off + 8 > data.len) return error.InvalidExpertMap;
            const sub_id = std.mem.readInt(i32, data[off..][0..4], .little);
            const kcnt = std.mem.readInt(u32, data[off + 4 ..][0..4], .little);
            off += 8;
            if (kcnt < 10 or kcnt > 512 or off + @as(usize, kcnt) * 2 > data.len) return error.InvalidExpertMap;
            const ids = try gpa.alloc(u16, kcnt);
            for (0..kcnt) |j| {
                ids[j] = std.mem.readInt(u16, data[off + j * 2 ..][0..2], .little);
            }
            off += @as(usize, kcnt) * 2;
            entries[i] = .{ .sublayer_id = sub_id, .keep_ids = ids };
            built += 1;
        }
        return .{ .gpa = gpa, .entries = entries };
    }

    pub fn deinit(self: *ExpertKeepMap) void {
        for (self.entries) |e| self.gpa.free(e.keep_ids);
        self.gpa.free(self.entries);
        self.* = undefined;
    }

    pub fn get(self: *const ExpertKeepMap, sublayer_id: i32) ?[]const u16 {
        for (self.entries) |e| {
            if (e.sublayer_id == sublayer_id) return e.keep_ids;
        }
        return null;
    }
};
