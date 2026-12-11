//! Core-packed Qwen4 unit bytes become immutable projection templates; only row membership is chosen on the GPU.
const std = @import("std");
const core = @import("core");
const ex = core.exlr8;
const source = @import("exlr8_experts.zig");
pub const hidden = 2048;
pub const intermediate = 512;
pub const units = 4;
pub const top = 8;
pub const window = 16;
pub const Job = ex.job.Job;
pub const Descriptor = extern struct { gu: [2 * units]Job, down: [hidden / 128]Job, suh: u32, sv: u32 };
pub const Layer = struct {
    pack: ex.pack.Pack,
    descriptors: []Descriptor,
    signs: u32,
    pub fn init(a: std.mem.Allocator, s: anytype, layer: usize) !Layer {
        var out: Layer = .{ .pack = ex.pack.Pack.init(a), .descriptors = try a.alloc(Descriptor, s.experts), .signs = undefined };
        errdefer out.deinit(a);
        const signs = s.signs(layer);
        out.signs = @intCast(out.pack.signs.items.len);
        try out.pack.signs.appendSlice(a, signs.input);
        try out.pack.signs.appendSlice(a, signs.output);
        for (out.descriptors, 0..) |*d, e| {
            var halves: [3][units]ex.pack.Half = undefined;
            var tiles: [3][units]usize = undefined;
            for ([_]source.Proj{ .gate, .up, .down }, 0..) |proj, p| for (0..units) |u| {
                const h = s.half(layer, e, proj, u);
                halves[p][u] = try out.pack.half(h);
                tiles[p][u] = (try h.spec()).tileBytes();
            };
            for (0..2) |p| for (0..units) |u| {
                const h = halves[p][u];
                const base: u32 = @intCast(out.pack.bases.items.len);
                for (0..hidden / 128) |b| try out.pack.bases.append(a, h.at + b * 64 * tiles[p][u]);
                d.gu[p * units + u] = .{ .k = h.k, .blocks = hidden / 128, .base = base, .in_scale = h.block, .out_scale = h.chan, .y_col = @intCast(u * 128) };
            };
            d.suh = @intCast(out.pack.halves.items.len);
            d.sv = halves[2][0].block;
            for (halves[2]) |h| {
                var chan: [128]f16 = undefined;
                @memcpy(&chan, out.pack.halves.items[h.chan..][0..128]);
                try out.pack.halves.appendSlice(a, &chan);
            }
            for (0..hidden / 128) |block| {
                const base: u32 = @intCast(out.pack.bases.items.len);
                for (0..units) |u| {
                    const h = halves[2][u];
                    if (h.k != halves[2][0].k) return error.Qwen4Exlr8DownWidth;
                    try out.pack.bases.append(a, h.at + block * 64 * tiles[2][u]);
                }
                d.down[block] = .{ .k = halves[2][0].k, .blocks = units, .base = base, .raw = 1, .y_col = @intCast(block * 128) };
            }
        }
        return out;
    }
    pub fn deinit(l: *Layer, a: std.mem.Allocator) void {
        l.pack.deinit();
        a.free(l.descriptors);
    }
    pub fn bytes(l: *const Layer) usize {
        return l.pack.bytes.items.len + l.pack.halves.items.len * 2 + l.pack.signs.items.len + l.pack.bases.items.len * 8 + l.descriptors.len * @sizeOf(Descriptor);
    }
};
/// The same member and descriptor selections as the small backend job-building kernel.
pub fn jobs(descriptors: []const Descriptor, picks: []const i32, rows: usize, gu: []Job, down: []Job, members: []u32, suh: []u32, sv: []u32) !void {
    const slots = rows * top;
    if (rows == 0 or rows > window or picks.len != slots or gu.len != slots * 2 * units or down.len != slots * (hidden / 128) or members.len != 2 * slots or suh.len != slots or sv.len != slots) return error.Qwen4Exlr8Rows;
    for (picks, 0..) |id, slot| {
        if (id < 0 or id >= descriptors.len) return error.Qwen4Exlr8Expert;
        const d = descriptors[@intCast(id)];
        const row = slot / top;
        members[slot] = @intCast((row << 16) | slot);
        members[slots + slot] = @intCast((slot << 16) | slot);
        suh[slot] = d.suh;
        sv[slot] = d.sv;
        for (d.gu, 0..) |t, i| {
            var j = t;
            j.members = @intCast(slot);
            j.count = 1;
            if (i >= units) j.y_col += @intCast(slots * intermediate);
            gu[slot * 2 * units + i] = j;
        }
        for (d.down, 0..) |t, i| {
            var j = t;
            j.members = @intCast(slots + slot);
            j.count = 1;
            down[slot * (hidden / 128) + i] = j;
        }
    }
}
