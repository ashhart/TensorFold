//! tf-inkling2-forward-xpu: Inkling 2's forward on one card. `smoke DIR` runs tokens one at a time with no experts.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("xpu_contract_images");
const r = @import("inkling2_run");
const dev = @import("inkling2_forward_dev.zig");

const F = r.forward.Forward(dev);
const X = r.weights.Xpu(dev.Card);
const S = r.state.State(dev.Pool);

/// Device memory handed out in order and kept until `deinit`.
const Bump = struct {
    ctx: *const xpu.Context,
    bufs: std.ArrayList(xpu.DeviceBuffer) = .empty,
    gpa: std.mem.Allocator,

    pub fn alloc(b: *Bump, bytes: usize) !?*anyopaque {
        const m = try xpu.DeviceBuffer.alloc(b.ctx, @max(bytes, 256));
        try b.bufs.append(b.gpa, m);
        return m.ptr;
    }

    fn deinit(b: *Bump) void {
        for (b.bufs.items) |*m| m.free();
        b.bufs.deinit(b.gpa);
    }
};

/// No experts: the routed rows are zero. Only the launches and the glue are exercised.
const Zero = struct {
    stream: xpu.Stream,
    bytes: usize,
    fn run(ctx: *anyopaque, _: u32, _: r.forward.Ptr, _: r.forward.Ptr, rows: u32, eo: r.forward.Ptr) anyerror!void {
        const self: *Zero = @ptrCast(@alignCast(ctx));
        try self.stream.fill8(eo, 0, rows * self.bytes);
    }
};

fn imagesFor(tiny: bool) F.Images {
    if (tiny) return .{
        .glue = &images.inkling2_glue_tiny,
        .loop = &images.inkling2_loop,
        .attention = .{ &images.inkling2_attention_tiny_global, &images.inkling2_attention_tiny_sliding },
        .proj_p = &images.inkling2_proj_p,
    };
    return .{ .glue = &images.inkling2_glue, .loop = &images.inkling2_loop, .attention = .{ &images.inkling2, &images.inkling2 }, .proj_p = &images.inkling2_proj_p };
}

/// Device bytes kept free past the weights and the slots, and the slots the smoke opens.
const headroom: u64 = 1 << 30;
const wanted_slots: u32 = 2;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const mode = args.next() orelse return error.Usage;
    const dir = args.next() orelse return error.Usage;
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;
    if (!std.mem.eql(u8, mode, "smoke")) return error.Usage;

    var drv = try xpu.Driver.open();
    defer drv.close();
    var ctx = try xpu.Context.init(&drv, ordinal);
    defer ctx.deinit();
    const stream = try xpu.Stream.init(&ctx);
    std.debug.print("device {s}\n", .{ctx.name()});
    var c = try r.weights.readConfig(gpa, io, dir);
    var ck = try r.weights.open(gpa, io, dir, .{});
    defer ck.close();
    const p = try r.weights.planOf(gpa, &ck, &c);
    var loaded = try X.load(gpa, .{ .ctx = &ctx, .stream = stream }, &ck, &c, p);
    defer loaded.deinit();
    const t = c.text;
    const tiny = (try r.glue.Geometry.fromText(t)).variant().? == .tiny;
    var k = try F.load(&ctx, imagesFor(tiny), t, true);
    defer F.unload(&k);
    const context: u32 = 1024;
    const rows: u32 = 64;
    const shape = try r.state.Shape.init(&t, &loaded.text.p, context);
    const mem = try ctx.gpu.memory();
    const fit = shape.slotsFit(mem.size, loaded.arena, headroom);
    const slots = @min(wanted_slots, fit);
    std.debug.print("slots: {d} fit, {d} opened\n", .{ fit, slots });
    if (slots == 0) return error.NoRoomForASlot;
    var pool = try S.init(gpa, .{ .ctx = &ctx, .stream = stream }, shape, slots);
    defer pool.deinit();
    var view = try r.forward_state.view(gpa, &pool);
    defer view.deinit();
    var bump: Bump = .{ .ctx = &ctx, .gpa = gpa };
    defer bump.deinit();
    const stride = r.attention.slotsFor(view.state.global, context);
    var x = try r.forward.Scratch.init(&bump, t, .{ .rows = rows, .entries = @as(usize, rows) * t.local.q * stride });
    try F.stackNorms(stream, loaded, &x, &bump);
    var zero: Zero = .{ .stream = stream, .bytes = @as(usize, t.topk) * t.hidden * 2 };
    const ex: r.forward.Experts = .{ .ctx = &zero, .run = Zero.run };
    const tokens = [_]u32{ 17, 301, 4096, 9 };
    for (tokens, 0..) |tok, i| {
        const chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(i), .tokens = &.{tok} }};
        try F.run(&k, stream, loaded, &view.state, &x, ex, &chain, .{ .heads = 1 });
        try stream.synchronize();
        var id: i32 = 0;
        var val: f32 = 0;
        try stream.copy(&id, x.top_id, 4);
        try stream.copy(&val, x.top_v, 4);
        try stream.synchronize();
        std.debug.print("token {d} at {d}: top id {d} value {d}\n", .{ tok, i, id, val });
    }
}
