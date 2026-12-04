//! Loads Inkling 2 Mini's text weights on one Intel GPU and reports the device memory they take (no timing claims).
const std = @import("std");
const xpu = @import("xpu");
const xw = @import("inkling2_weights");

/// The card as the loader takes it: Level Zero allocations and uploads over the xpu package.
const Card = struct {
    pub const Context = xpu.Context;
    pub const Stream = xpu.Stream;
    pub const Memory = xpu.DeviceBuffer;
    const State = struct { free: u64, size: u64 };

    pub fn alloc(ctx: *const Context, len: usize) !Memory {
        return xpu.DeviceBuffer.alloc(ctx, len);
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.ptr);
    }

    pub fn upload(_: *const Context, s: Stream, m: Memory, offset: usize, bytes: []const u8) !void {
        try m.upload(s, offset, bytes);
    }

    pub fn free(_: *const Context, m: *Memory) void {
        m.free();
    }

    /// Bytes of on-board memory free and in all, as the card reports them.
    pub fn memory(ctx: *const Context) !State {
        const m = try @constCast(&ctx.gpu).memory();
        return .{ .free = m.free, .size = m.size };
    }
};

const X = xw.Xpu(Card);

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const dir = args.next() orelse return error.Usage;
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;

    var drv = try xpu.Driver.open();
    defer drv.close();
    var ctx = try xpu.Context.init(&drv, ordinal);
    defer ctx.deinit();
    const stream = try xpu.Stream.init(&ctx);
    const before = try Card.memory(&ctx);
    std.debug.print("device {s}: {d} MiB free of {d} MiB\n", .{ ctx.name(), before.free >> 20, before.size >> 20 });

    var c = try xw.readConfig(gpa, io, dir);
    var ck = try xw.open(gpa, io, dir, .{});
    defer ck.close();
    const p = try xw.planOf(gpa, &ck, &c);
    var t0: std.Io.Timestamp = std.Io.Clock.awake.now(io);
    _ = &t0;
    var loaded = try X.load(gpa, .{ .ctx = &ctx, .stream = stream }, &ck, &c, p);
    defer loaded.deinit();
    const after = try Card.memory(&ctx);
    std.debug.print("loaded: arena {d} MiB ({d} bytes of tensors), {d} layers, {d} joined weights\n", .{ loaded.arena >> 20, loaded.text.bytes, c.text.layers, loaded.attn.len });
    std.debug.print("device memory: {d} MiB in use before, {d} MiB after, {d} MiB taken\n", .{ (before.size - before.free) >> 20, (after.size - after.free) >> 20, (before.free -| after.free) >> 20 });
    std.debug.print("attn[0] n_tiles {d} attn[5] n_tiles {d} wo tiles at {x} head tiles at {x}\n", .{ loaded.attn[0].n_tiles, loaded.attn[5].n_tiles, loaded.wo_tiles, loaded.head_tiles });
}
