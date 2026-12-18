//! Whole-tile draft vocabulary spans preserve the borrowed target head's arithmetic and map columns back to token IDs.
const std = @import("std");
const mtl = @import("metal");
const projection = @import("core").dflash_projection;
pub const policy = @import("pruned_vocab.zig");
pub const spans = policy.stock;
pub const width = policy.stock_width;
const options = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
pub const Head = struct {
    allocator: std.mem.Allocator,
    linear: projection.Linear,
    ids: ?mtl.Buffer = null,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    pub fn init(a: std.mem.Allocator, device: mtl.Device, source: projection.Linear) !Head {
        return initWithCap(a, device, source, 0);
    }
    pub fn initWithCap(a: std.mem.Allocator, device: mtl.Device, source: projection.Linear, cap: u32) !Head {
        var head = Head{ .allocator = a, .linear = source };
        errdefer head.deinit();
        const can_pack = source.exl3 == null and source.sn == null and source.tile == 32 and source.group != 0 and source.k % source.group == 0 and source.runs.len == 0;
        var requested = if (can_pack) cap else 0;
        if (comptime projection.Exlr8Weight != void) if (source.exlr8) |stored| {
            if (stored == .bf16) requested = cap;
        };
        const plan = policy.select(source.n, requested) orelse return head;
        const selected_width = plan.width;
        if (comptime projection.Exlr8Weight != void) if (source.exlr8) |stored| {
            if (stored != .bf16) return error.BadDraftHead;
            const matrix = stored.bf16;
            const row = @as(usize, matrix.k) * 2;
            const words = try head.allocate(device, selected_width * row);
            var destination: usize = 0;
            for (plan.spans) |span| {
                const bytes = @as(usize, span[1] - span[0]) * row;
                const first = matrix.off + @as(usize, span[0]) * row;
                @memcpy(words.contents()[destination * row ..][0..bytes], matrix.buf.contents()[first..][0..bytes]);
                destination += span[1] - span[0];
            }
            head.linear.n = selected_width;
            head.linear.words = .{ .buffer = words };
            head.linear.pairs = .{ .buffer = words };
            head.linear.exlr8 = .{ .bf16 = .{ .buf = words, .n = selected_width, .k = matrix.k } };
            try head.makeIds(device, plan);
            return head;
        };
        if (source.exl3 != null or source.sn != null) return head;
        if (source.tile != 32 or source.group == 0 or source.k % source.group != 0 or source.runs.len > 0) return error.BadDraftHead;
        const k: usize = source.k;
        const row = k * source.bits / 8; // whole 32-row tiles in the lane layout, rows in the raw one
        const input_words = if (source.raw) |raw| raw.w else source.words.buffer;
        const input_offset = if (source.raw) |raw| raw.w_off else source.words.offset;
        const groups = k / source.group;
        const words = try head.allocate(device, selected_width * row);
        var destination: usize = 0;
        for (plan.spans) |span| {
            const rows = span[1] - span[0];
            const first = input_offset + @as(usize, span[0]) * row;
            @memcpy(words.contents()[destination * row ..][0 .. @as(usize, rows) * row], input_words.contents()[first..][0 .. @as(usize, rows) * row]);
            destination += rows;
        }
        head.linear.n = selected_width;
        head.linear.words = .{ .buffer = words };
        if (source.raw) |raw| {
            const scales = try head.allocate(device, selected_width * groups * 2);
            const biases = try head.allocate(device, selected_width * groups * 2);
            destination = 0;
            for (plan.spans) |span| {
                const bytes = @as(usize, span[1] - span[0]) * groups * 2;
                const first = @as(usize, span[0]) * groups * 2;
                @memcpy(scales.contents()[destination * groups * 2 ..][0..bytes], raw.scales.contents()[raw.s_off + first ..][0..bytes]);
                @memcpy(biases.contents()[destination * groups * 2 ..][0..bytes], raw.biases.contents()[raw.b_off + first ..][0..bytes]);
                destination += span[1] - span[0];
            }
            var selected = raw;
            selected.w = words;
            selected.scales = scales;
            selected.biases = biases;
            selected.w_off = 0;
            selected.s_off = 0;
            selected.b_off = 0;
            selected.n = selected_width;
            try selected.validate();
            head.linear.raw = selected;
            head.linear.pairs = .{ .buffer = scales };
        } else {
            const pairs = try head.allocate(device, selected_width * groups * 4);
            for (0..groups) |g| {
                destination = 0;
                for (plan.spans) |span| {
                    const bytes = @as(usize, span[1] - span[0]) * 4;
                    const first = source.pairs.offset + (g * source.n + span[0]) * 4;
                    @memcpy(pairs.contents()[(g * selected_width + destination) * 4 ..][0..bytes], source.pairs.buffer.contents()[first..][0..bytes]);
                    destination += span[1] - span[0];
                }
            }
            head.linear.pairs = .{ .buffer = pairs };
        }
        try head.makeIds(device, plan);
        return head;
    }
    fn makeIds(head: *Head, device: mtl.Device, plan: policy.Plan) !void {
        const selected_width = plan.width;
        head.ids = try head.allocate(device, selected_width * 4);
        const ids = head.ids.?.slice(u32, selected_width);
        var destination: usize = 0;
        for (plan.spans) |span| for (span[0]..span[1]) |id| {
            ids[destination] = @intCast(id);
            destination += 1;
        };
    }
    fn allocate(h: *Head, device: mtl.Device, bytes: usize) !mtl.Buffer {
        const buffer = try device.buffer(bytes, options);
        h.owned.append(h.allocator, buffer) catch |err| {
            buffer.deinit();
            return err;
        };
        return buffer;
    }
    pub fn deinit(h: *Head) void {
        for (h.owned.items) |buffer| buffer.deinit();
        h.owned.deinit(h.allocator);
    }
};
test "draft vocabulary includes both stock spans and excludes their gap" {
    try std.testing.expectEqual(width, spans[0][1] - spans[0][0] + spans[1][1] - spans[1][0]);
    for (spans) |span| {
        try std.testing.expect(span[0] < span[1]);
        try std.testing.expectEqual(@as(u32, 0), span[0] % 32);
        try std.testing.expectEqual(@as(u32, 0), span[1] % 32);
    }
}
