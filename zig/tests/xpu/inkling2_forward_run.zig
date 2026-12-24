//! tf-inkling2-forward-xpu: Inkling 2's forward on a card: `smoke DIR`, `bar DIR REF PROMPT`, `trace DIR REF PROMPT`.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("xpu_contract_images");
const r = @import("inkling2_run");
const dev = @import("inkling2_forward_dev.zig");
const bar = @import("inkling2_forward_bar.zig");

const F = r.forward.Forward(dev);
const X = r.weights.Xpu(dev.Card);
const S = r.state.State(dev.Pool);
const ER = r.experts_run.Run(dev);

/// Device memory handed out in order and kept until `deinit`.
const Bump = struct {
    ctx: *const xpu.Context,
    bufs: std.ArrayList(xpu.DeviceBuffer) = .empty,
    gpa: std.mem.Allocator,

    pub fn alloc(b: *Bump, bytes: usize) !?*anyopaque {
        var m = try xpu.DeviceBuffer.alloc(b.ctx, @max(bytes, 256));
        errdefer m.free();
        try b.bufs.append(b.gpa, m);
        return m.ptr;
    }

    fn deinit(b: *Bump) void {
        for (b.bufs.items) |*m| m.free();
        b.bufs.deinit(b.gpa);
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
    const is_trace = std.mem.eql(u8, mode, "trace");
    const is_time = std.mem.eql(u8, mode, "time");
    const is_bar = is_trace or is_time or std.mem.eql(u8, mode, "bar");
    if (!is_bar and !std.mem.eql(u8, mode, "smoke")) return error.Usage;
    const ref = if (is_bar) args.next() orelse return error.Usage else "";
    const prompt = if (is_bar) args.next() orelse return error.Usage else "";
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;

    var drv = try xpu.Driver.open();
    defer drv.close();
    var ctx = try xpu.Context.init(&drv, ordinal);
    defer ctx.deinit();
    var stream = try xpu.Stream.init(&ctx);
    defer stream.deinit();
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
    var bump: Bump = .{ .ctx = &ctx, .gpa = gpa };
    defer bump.deinit();
    var exr = try ER.init(gpa, &ctx, stream, &images.experts, t, loaded, &bump);
    defer exr.deinit();
    const prompt_image = r.experts_config.promptImage(try r.experts_config.geometry(t)) orelse return error.NoPromptImage;
    var names: [6][]const u8 = undefined;
    for (&names, [_][]const u8{ "gu_p", "dn_p", "gu_s", "dn_s", "gu_m", "dn_m" }) |*nm, kind| nm.* = try std.fmt.allocPrint(gpa, "inkling2_exp_p_{s}_{s}", .{ prompt_image, kind });
    defer for (names) |nm| gpa.free(nm);
    var blobs: [6][]const u8 = undefined;
    for (&blobs, names) |*b, nm| b.* = for (images.ngen_names, images.ngen_blobs) |n, blob| {
        if (std.mem.eql(u8, n, nm)) break blob;
    } else return error.NoPromptImage;
    try exr.openPrompt(&ctx, blobs, 64, &bump);
    const ex = exr.experts();

    var ids: []i32 = &.{};
    if (is_bar) ids = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(ids);
    const context: u32 = if (is_bar) @intCast(std.mem.alignForward(usize, ids.len + 64, 256)) else 1024;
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
    const stride = @max(r.attention.slotsFor(view.state.global, context), r.attention.slotsFor(view.state.sliding, context));
    var x = try r.forward.Scratch.init(&bump, t, .{ .rows = rows, .entries = @as(usize, rows) * t.local.q * stride });
    try F.stackNorms(stream, loaded, &x, &bump);
    const rg: bar.Rig(F, S, @TypeOf(loaded)) = .{ .gpa = gpa, .stream = stream, .loaded = loaded, .k = &k, .x = &x, .ex = ex, .pool = &pool, .state = &view.state, .rows = rows, .hidden = t.hidden, .slots = slots };
    if (is_time) return bar.timing(rg, F, io, ids);
    if (is_trace) return bar.trace(rg, io, ref, prompt, ids);
    if (is_bar) return bar.run(rg, io, ref, prompt, ids);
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
