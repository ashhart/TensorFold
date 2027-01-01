//! Per-engine bounded processor transport buffers, allocated on the first active request.
const std = @import("std");
const cuda = @import("cuda");
const rep = @import("cuda_repetition.zig");

pub const Processor = struct { bits: u64, factors: u64, words: u32 };

pub const Device = struct {
    table: rep.Table = .{},
    masks: ?cuda.DeviceBuffer = null,
    factors: ?cuda.DeviceBuffer = null,
    stage: ?cuda.copy_source.Buffer = null,
    words: usize = 0,

    pub fn deinit(p: *Device) void {
        if (p.stage) |*st| st.free();
        if (p.masks) |*b| b.free();
        if (p.factors) |*b| b.free();
        p.* = .{};
    }

    pub fn prepare(p: *Device, d: *const cuda.Driver, stream: cuda.Stream, table: rep.Table, words: usize) !void {
        if (table.len == 0) {
            p.table = table;
            return;
        }
        if (p.masks == null) {
            var masks = try cuda.DeviceBuffer.alloc(d, rep.max_rows * words * 4);
            errdefer masks.free();
            var factors = try cuda.DeviceBuffer.alloc(d, rep.max_rows * 4);
            errdefer factors.free();
            const stage = try cuda.copy_source.Buffer.alloc(d, rep.max_rows * 4);
            p.masks = masks;
            p.factors = factors;
            p.stage = stage;
            p.words = words;
        }
        if (words != p.words or table.len > rep.max_rows or table.len * words * 4 > p.masks.?.len) return error.BadProcessorTable;
        const st = &p.stage.?;
        try st.wait();
        const dst = st.slice(f32)[0..table.len];
        for (table.rows[0..table.len], dst) |r, *o| o.* = r.factor;
        try st.copyTo(p.factors.?, 0, std.mem.sliceAsBytes(dst), stream);
        p.table = table;
    }

    pub fn view(p: *const Device, at: usize) Processor {
        std.debug.assert(at < p.table.len);
        return .{ .bits = p.masks.?.ptr + at * p.words * 4, .factors = p.factors.?.ptr + at * 4, .words = @intCast(p.words) };
    }

    pub fn find(p: *const Device, slot: u32, first: u64, rows: usize) !?Processor {
        const at = (try p.table.find(slot, first, rows)) orelse return null;
        return p.view(at);
    }
};
