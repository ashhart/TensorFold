//! The Inkling 2 forward's setup on a card, shared by the drivers and the lane host.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("xpu_inkling2_images");
const forward = @import("xpu_forward.zig");
const forward_state = @import("xpu_forward_state.zig");
const weights = @import("xpu_weights.zig");
const state = @import("xpu_state.zig");
const attention = @import("xpu_attention.zig");
const glue = @import("xpu_glue.zig");
const config = @import("config.zig");
const experts_run = @import("xpu_experts_run.zig");
const xcfg = @import("xpu_experts_config.zig");
const vision_tower = @import("xpu_vision_tower.zig");
pub const dev = @import("xpu_dev.zig");

pub const F = forward.Forward(dev);
pub const Backend = @import("xpu_backend.zig").Backend(dev, X.Loaded);
pub const X = weights.Xpu(dev.Card);
pub const S = state.State(dev.Pool);
pub const ER = experts_run.Run(dev);

/// Device memory handed out in order and kept until `deinit`.
pub const Bump = struct {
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

/// Device bytes kept free past the weights and the slots.
const headroom: u64 = 1 << 30;

const Ck = @typeInfo(@typeInfo(@TypeOf(weights.open)).@"fn".return_type.?).error_union.payload;

/// One model on one card; it holds pointers into itself, so it stays where `open` made it.
pub const Opened = struct {
    gpa: std.mem.Allocator,
    drv: xpu.Driver,
    ctx: xpu.Context,
    stream: xpu.Stream,
    ck: Ck,
    c: config.Config,
    loaded: X.Loaded,
    kern: F.Kernels,
    bump: Bump,
    exr: ER,
    pool: S,
    view: forward_state.Owned,
    x: forward.Scratch,
    rows: u32,
    slots: u32,
    streams: u32, // the slots live streams may take; the others keep prompt states
    spare: u32, // the slots kept for prompt states: slots = streams + spare + 1 (one slot stays free for scoring)
    tower: ?*vision_tower.Tower = null, // the image tower, when the open asked for it
    made: u8 = 0,
    stream_ok: bool = false,

    /// Opens `dir`: `wanted` stream slots, `cache_bytes` of kept states, `rows`-row scratch, the tower if `vision`.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ordinal: ?u32, context: u32, wanted: u32, rows: u32, cache_bytes: u64, vision: bool) !*Opened {
        const o = try gpa.create(Opened);
        o.gpa = gpa;
        o.stream_ok = false;
        o.made = 0;
        o.tower = null;
        errdefer o.deinit();
        o.drv = try xpu.Driver.open();
        o.made = 1;
        o.ctx = try xpu.Context.init(&o.drv, ordinal);
        o.made = 2;
        o.stream = try xpu.Stream.init(&o.ctx);
        o.stream_ok = true;
        o.c = try weights.readConfig(gpa, io, dir);
        o.ck = try weights.open(gpa, io, dir, .{ .vision = vision });
        o.made = 3;
        // the tower reads its tensors before the text loader checks that none is left over
        if (vision) o.tower = try vision_tower.Tower.load(gpa, &o.ctx, o.stream, &o.ck, o.c.vision);
        const p = try weights.planOf(gpa, &o.ck, &o.c);
        o.loaded = try X.load(gpa, .{ .ctx = &o.ctx, .stream = o.stream }, &o.ck, &o.c, p);
        o.made = 4;
        const t = o.c.text;
        const tiny = (try glue.Geometry.fromText(t)).variant().? == .tiny;
        o.kern = try F.load(&o.ctx, imagesFor(tiny), t, true);
        o.made = 5;
        o.bump = .{ .ctx = &o.ctx, .gpa = gpa };
        o.made = 6;
        o.exr = try ER.init(gpa, &o.ctx, o.stream, &images.experts, t, o.loaded, &o.bump);
        o.made = 7;
        const prompt_image = xcfg.promptImage(try xcfg.geometry(t)) orelse return error.NoPromptImage;
        var names: [6][]const u8 = undefined;
        var made: usize = 0;
        defer for (names[0..made]) |nm| gpa.free(nm);
        var blobs: [6][]const u8 = undefined;
        for (&names, &blobs, [_][]const u8{ "gu_p", "dn_p", "gu_s", "dn_s", "gu_m", "dn_m" }) |*nm, *b, kind| {
            nm.* = try std.fmt.allocPrint(gpa, "inkling2_exp_p_{s}_{s}", .{ prompt_image, kind });
            made += 1;
            b.* = for (images.ngen_names, images.ngen_blobs) |n, blob| {
                if (std.mem.eql(u8, n, nm.*)) break blob;
            } else return error.NoPromptImage;
        }
        try o.exr.openPrompt(&o.ctx, blobs, rows, &o.bump);
        o.rows = rows;
        const shape = try state.Shape.init(&t, &o.loaded.text.p, context);
        const mem = try o.ctx.gpu.memory();
        const fit = shape.slotsFit(mem.size, o.loaded.arena, headroom);
        // past the streams and the kept states, one slot stays free for scoring (scoreIds takes a slot of its own)
        const cap: u32 = @intCast(@min(fit, state.max_slots));
        if (cap < 2) return error.NoRoomForASlot;
        o.streams = @min(wanted, cap - 1);
        if (o.streams == 0) return error.NoRoomForASlot;
        const spare: u32 = @intCast(@min(cache_bytes / shape.slotBytes(), cap - 1 - o.streams));
        o.spare = spare;
        o.slots = o.streams + spare + 1;
        o.pool = try S.init(gpa, .{ .ctx = &o.ctx, .stream = o.stream }, shape, o.slots);
        o.made = 8;
        o.view = try forward_state.view(gpa, &o.pool);
        o.made = 9;
        const stride = @max(attention.slotsFor(o.view.state.global, context), attention.slotsFor(o.view.state.sliding, context));
        o.x = try forward.Scratch.init(&o.bump, t, .{ .rows = rows, .entries = @as(usize, rows) * t.local.q * stride });
        try F.stackNorms(o.stream, o.loaded, &o.x, &o.bump);
        return o;
    }

    pub fn experts(o: *Opened) forward.Experts {
        return o.exr.experts();
    }

    /// Drains the stream before the first free; a failed drain keeps everything, since queued work may still read it.
    pub fn deinit(o: *Opened) void {
        if (o.stream_ok and !o.stream.drained()) {
            std.log.warn("xpu: inkling2 stream did not drain: device memory, modules and context are kept", .{});
            return;
        }
        const n = o.made;
        if (o.tower) |t| t.deinit();
        if (n >= 9) o.view.deinit();
        if (n >= 8) o.pool.deinit();
        if (n >= 7) o.exr.deinit();
        if (n >= 6) o.bump.deinit();
        if (n >= 5) F.unload(&o.kern);
        if (n >= 4) o.loaded.deinit();
        if (n >= 3) o.ck.close();
        if (o.stream_ok) o.stream.deinit();
        if (n >= 2) o.ctx.deinit();
        if (n >= 1) o.drv.close();
        o.gpa.destroy(o);
    }
};
