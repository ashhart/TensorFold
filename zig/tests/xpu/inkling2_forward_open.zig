//! The Inkling 2 forward's setup on a card, shared by the drivers: weights, kernels, experts, state slots and scratch.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("xpu_contract_images");
const r = @import("inkling2_run");
pub const dev = @import("inkling2_forward_dev.zig");

pub const F = r.forward.Forward(dev);
pub const X = r.weights.Xpu(dev.Card);
pub const S = r.state.State(dev.Pool);
pub const ER = r.experts_run.Run(dev);

/// Device memory handed out in order and kept until `deinit`.
pub const Bump = struct {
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

fn imagesFor(tiny: bool) F.Images {
    if (tiny) return .{
        .glue = &images.inkling2_glue_tiny,
        .loop = &images.inkling2_loop,
        .attention = .{ &images.inkling2_attention_tiny_global, &images.inkling2_attention_tiny_sliding },
        .proj_p = &images.inkling2_proj_p,
    };
    return .{ .glue = &images.inkling2_glue, .loop = &images.inkling2_loop, .attention = .{ &images.inkling2, &images.inkling2 }, .proj_p = &images.inkling2_proj_p };
}

/// Device bytes kept free past the weights and the slots.
const headroom: u64 = 1 << 30;

const Ck = @typeInfo(@typeInfo(@TypeOf(r.weights.open)).@"fn".return_type.?).error_union.payload;

/// One model on one card; it holds pointers into itself, so it stays where `open` made it.
pub const Opened = struct {
    gpa: std.mem.Allocator,
    drv: xpu.Driver,
    ctx: xpu.Context,
    stream: xpu.Stream,
    ck: Ck,
    c: r.config.Config,
    loaded: X.Loaded,
    kern: F.Kernels,
    bump: Bump,
    exr: ER,
    pool: S,
    view: r.forward_state.Owned,
    x: r.forward.Scratch,
    rows: u32,
    slots: u32,
    made: u8 = 0,

    /// Opens `dir` with up to `wanted` state slots of `context` tokens and scratch for calls of `rows` rows.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ordinal: ?u32, context: u32, wanted: u32, rows: u32) !*Opened {
        const o = try gpa.create(Opened);
        o.gpa = gpa;
        o.made = 0;
        errdefer o.deinit();
        o.drv = try xpu.Driver.open();
        o.made = 1;
        o.ctx = try xpu.Context.init(&o.drv, ordinal);
        o.made = 2;
        o.stream = try xpu.Stream.init(&o.ctx);
        std.debug.print("device {s}\n", .{o.ctx.name()});
        o.c = try r.weights.readConfig(gpa, io, dir);
        o.ck = try r.weights.open(gpa, io, dir, .{});
        o.made = 3;
        const p = try r.weights.planOf(gpa, &o.ck, &o.c);
        o.loaded = try X.load(gpa, .{ .ctx = &o.ctx, .stream = o.stream }, &o.ck, &o.c, p);
        o.made = 4;
        const t = o.c.text;
        const tiny = (try r.glue.Geometry.fromText(t)).variant().? == .tiny;
        o.kern = try F.load(&o.ctx, imagesFor(tiny), t, true);
        o.made = 5;
        o.bump = .{ .ctx = &o.ctx, .gpa = gpa };
        o.made = 6;
        o.exr = try ER.init(gpa, &o.ctx, o.stream, &images.experts, t, o.loaded, &o.bump);
        o.made = 7;
        var names: [6][]const u8 = undefined;
        var made: usize = 0;
        defer for (names[0..made]) |nm| gpa.free(nm);
        var blobs: [6][]const u8 = undefined;
        for (&names, &blobs, [_][]const u8{ "gu_p", "dn_p", "gu_s", "dn_s", "gu_m", "dn_m" }) |*nm, *b, kind| {
            nm.* = try std.fmt.allocPrint(gpa, "inkling2_exp_p_{s}_{s}", .{ if (t.hidden == 2304) "mini" else "ckpt", kind });
            made += 1;
            b.* = for (images.ngen_names, images.ngen_blobs) |n, blob| {
                if (std.mem.eql(u8, n, nm.*)) break blob;
            } else return error.NoPromptImage;
        }
        try o.exr.openPrompt(&o.ctx, blobs, rows, &o.bump);
        o.rows = rows;
        const shape = try r.state.Shape.init(&t, &o.loaded.text.p, context);
        const mem = try o.ctx.gpu.memory();
        const fit = shape.slotsFit(mem.size, o.loaded.arena, headroom);
        o.slots = @min(wanted, fit);
        std.debug.print("slots: {d} fit, {d} opened\n", .{ fit, o.slots });
        if (o.slots == 0) return error.NoRoomForASlot;
        o.pool = try S.init(gpa, .{ .ctx = &o.ctx, .stream = o.stream }, shape, o.slots);
        o.made = 8;
        o.view = try r.forward_state.view(gpa, &o.pool);
        o.made = 9;
        const stride = @max(r.attention.slotsFor(o.view.state.global, context), r.attention.slotsFor(o.view.state.sliding, context));
        o.x = try r.forward.Scratch.init(&o.bump, t, .{ .rows = rows, .entries = @as(usize, rows) * t.local.q * stride });
        try F.stackNorms(o.stream, o.loaded, &o.x, &o.bump);
        return o;
    }

    pub fn experts(o: *Opened) r.forward.Experts {
        return o.exr.experts();
    }

    pub fn deinit(o: *Opened) void {
        const n = o.made;
        if (n >= 9) o.view.deinit();
        if (n >= 8) o.pool.deinit();
        if (n >= 7) o.exr.deinit();
        if (n >= 6) o.bump.deinit();
        if (n >= 5) F.unload(&o.kern);
        if (n >= 4) o.loaded.deinit();
        if (n >= 3) o.ck.close();
        if (n >= 2) o.ctx.deinit();
        if (n >= 1) o.drv.close();
        o.gpa.destroy(o);
    }
};
