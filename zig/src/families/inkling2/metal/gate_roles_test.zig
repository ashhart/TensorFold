//! The three-role scalar gate has the original ABI arithmetic and exactly the three separate launches' bytes.
const std = @import("std");
const mtl = @import("metal");
const host = @import("loop.zig");
const shader = @import("inkling2_metal").loop;
const p = host.plan;
const t = std.testing;

const role_symbol = "tf_inkling2_loop_gates_roles";
const fake_buffer: mtl.Buffer = .{ .id = @ptrFromInt(1) };

/// A no-Objective-C encoder: launch helpers instantiate on it just as they do on Metal's encoder.
const Recorder = struct {
    buffers: [19]usize = @splat(0),
    rows: u32 = 0,
    args_slot: usize = 0,
    launches: usize = 0,
    groups: mtl.Size = .{ .width = 0 },
    threads: mtl.Size = .{ .width = 0 },

    pub fn setPipeline(_: *Recorder, _: mtl.Pipeline) void {}
    pub fn setBuffer(self: *Recorder, _: mtl.Buffer, off: usize, slot: usize) void {
        self.buffers[slot] = off;
    }
    pub fn setValue(self: *Recorder, value: anytype, slot: usize) void {
        const bytes = std.mem.asBytes(&value);
        std.debug.assert(bytes.len == @sizeOf(host.RowsArgs));
        self.rows = std.mem.bytesToValue(u32, bytes);
        self.args_slot = slot;
    }
    pub fn dispatchGroups(self: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        self.launches += 1;
        self.groups = groups;
        self.threads = threads;
    }
};

fn recordingGates() [3]host.Gate {
    var items: [3]host.Gate = undefined;
    for (&items, 0..) |*g, role| {
        const base = (role + 1) * 0x10000;
        g.* = .{
            .h = .{ .buf = fake_buffer, .off = base + 0x1000 },
            .m = .{ .buf = fake_buffer, .off = base + 0x2000 },
            .down = .{ .buf = fake_buffer, .off = base + 0x3000 },
            .forget = .{ .buf = fake_buffer, .off = base + 0x4000 },
            .gain = .{ .buf = fake_buffer, .off = base + 0x5000 },
            .out = .{ .buf = fake_buffer, .off = base + 0x6000 },
        };
    }
    return items;
}

test "three-role source has 19 bound values and calls only the shared gate body" {
    const start = std.mem.indexOf(u8, shader, "kernel void " ++ role_symbol ++ "(") orelse return error.MissingRoleEntry;
    const end = std.mem.indexOfPos(u8, shader, start, ") {") orelse return error.MissingRoleDeclaration;
    const declaration = shader[start..end];
    var text: [32]u8 = undefined;
    for (0..19) |slot| {
        const bound = try std.fmt.bufPrint(&text, "buffer({d})", .{slot});
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, declaration, bound));
    }
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, declaration, "buffer(19)"));
    try t.expectEqual(@as(usize, 4), @sizeOf(host.RowsArgs));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "inline void ink_loop_gates("));
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, shader, "ink_loop_gates("));
    try t.expect(std.mem.indexOf(u8, shader[start..], "const uint row = tg.x, role = tg.z;") != null);
}

test "old and fused gate helpers accept a recording encoder and bind their explicit ABIs" {
    var pipes: host.Pipelines = undefined;
    pipes.gates = .{ .id = @ptrFromInt(1) };
    pipes.gates_roles = .{ .id = @ptrFromInt(2) };
    const items = recordingGates();
    var rec: Recorder = .{};
    host.gatesDecode(&pipes, &rec, &items, false);
    try t.expectEqual(@as(usize, 3), rec.launches);
    try t.expectEqual(@as(usize, 6), rec.args_slot);
    try t.expectEqual(mtl.Size.of(1, 1, 1), rec.groups);

    rec = .{};
    host.gatesDecode(&pipes, &rec, &items, true);
    try t.expectEqual(@as(usize, 1), rec.launches);
    try t.expectEqual(@as(u32, 1), rec.rows);
    try t.expectEqual(@as(usize, 18), rec.args_slot);
    try t.expectEqual(mtl.Size.of(1, 1, 3), rec.groups);
    try t.expectEqual(mtl.Size.of(256, 1, 1), rec.threads);
    const expected = [19]usize{
        items[0].h.off,      items[1].h.off,      items[2].h.off,
        items[0].m.off,      items[1].m.off,      items[2].m.off,
        items[0].down.off,   items[1].down.off,   items[2].down.off,
        items[0].forget.off, items[1].forget.off, items[2].forget.off,
        items[0].gain.off,   items[1].gain.off,   items[2].gain.off,
        items[0].out.off,    items[1].out.off,    items[2].out.off,
        0,
    };
    try t.expectEqualSlices(usize, &expected, &rec.buffers);
}

const Owned = struct {
    buffers: [21]mtl.Buffer = undefined,
    count: usize = 0,

    fn buffer(self: *Owned, device: mtl.Device, bytes: usize) !mtl.Buffer {
        const b = try device.buffer(bytes, mtl.ResourceOptions.shared);
        self.buffers[self.count] = b;
        self.count += 1;
        return b;
    }
    fn deinit(self: *Owned) void {
        for (self.buffers[0..self.count]) |b| b.deinit();
    }
};

fn bf16(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}
fn fillF32(buffer: mtl.Buffer, random: std.Random) void {
    for (buffer.slice(f32, p.hidden)) |*v| v.* = random.float(f32) * 0.5 - 0.25;
}
fn fillBf16(buffer: mtl.Buffer, n: usize, random: std.Random) void {
    for (buffer.slice(u16, n)) |*v| v.* = bf16(random.float(f32) * 0.125 - 0.0625);
}

/// Count nonfinite witnesses without modifying either path's output bytes.
fn countNaNs(words: []const u32) usize {
    var nans: usize = 0;
    for (words) |word| {
        if (word & 0x7f800000 == 0x7f800000 and word & 0x007fffff != 0) nans += 1;
    }
    return nans;
}

test "three original gate launches and one role launch are byte-identical on device" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try host.Pipelines.loadSource(device, shader);
    defer pipes.deinit();

    const down_count = p.rank * 2 * p.hidden;
    const projection_count = p.hidden * p.rank;
    const poison: u32 = 0xa5a5a5a5;
    var owned: Owned = .{};
    defer owned.deinit();
    var fused: [3]host.Gate = undefined;
    var separate: [3]host.Gate = undefined;
    var refs: [3]mtl.Buffer = undefined;
    var prng = std.Random.DefaultPrng.init(0x8d3a21c097b465ef);
    const random = prng.random();
    for (0..3) |role| {
        const h = try owned.buffer(device, p.hidden * 4);
        const m = try owned.buffer(device, p.hidden * 4);
        const down = try owned.buffer(device, down_count * 2);
        const forget = try owned.buffer(device, (projection_count + p.rank) * 2);
        const gain = try owned.buffer(device, projection_count * 2);
        refs[role] = try owned.buffer(device, p.hidden * 4);
        const actual = try owned.buffer(device, p.hidden * 4);
        fillF32(h, random);
        fillF32(m, random);
        fillBf16(down, down_count, random);
        fillBf16(forget, projection_count + p.rank, random);
        fillBf16(gain, projection_count, random);
        // One negative NaN per role gives each byte comparison a nonfinite witness without poisoning its whole row.
        forget.slice(u16, projection_count)[((role * 701 + 13) * p.rank + role * 17 + 3)] = 0xffc1;
        @memset(refs[role].slice(u32, p.hidden), poison);
        @memset(actual.slice(u32, p.hidden), poison);
        fused[role] = .{
            .h = .{ .buf = h },
            .m = .{ .buf = m },
            .down = .{ .buf = down },
            .forget = .{ .buf = forget },
            .gain = .{ .buf = gain },
            .out = .{ .buf = actual },
        };
        separate[role] = fused[role];
        separate[role].out = .{ .buf = refs[role] };
    }

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    host.gatesDecode(&pipes, e, &separate, false);
    host.gatesDecode(&pipes, e, &fused, true);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;

    for (refs, fused) |reference, item| {
        const want = reference.slice(u32, p.hidden);
        const got = item.out.buf.slice(u32, p.hidden);
        for (want, got) |a, b| {
            try t.expect(a != poison and b != poison); // every element was written
        }
        try t.expectEqual(@as(usize, 1), countNaNs(want));
        try t.expectEqual(@as(usize, 1), countNaNs(got));
        try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
    }

    // Shift role K's forget matrix by one row: the fused launch must fail the same byte oracle.
    fused[1].forget.off = p.rank * 2;
    const control_cb = queue.commandBuffer();
    const control_e = control_cb.compute(.serial);
    host.gatesRoles(&pipes, control_e, &fused, 1);
    control_e.end();
    control_cb.commit();
    control_cb.wait();
    if (control_cb.failure() != null) return error.GpuFailed;
    const want = refs[1].slice(u32, p.hidden);
    const got = fused[1].out.buf.slice(u32, p.hidden);
    try t.expectEqual(@as(usize, 1), countNaNs(want));
    try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
}
