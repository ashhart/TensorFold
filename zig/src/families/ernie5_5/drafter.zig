//! ERNIE 5.5's bundled DSpark as the lane core's drafter: a context a stream, its taps absorbed, a block's drafts held.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const model = @import("model.zig");
const dspark = @import("dspark.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;

pub const Entry = struct {
    ctx: dspark.Context,
    held: [model.window_rows]u32 = undefined,
    count: usize = 0,
    reach: [model.window_rows]f64 = undefined, // each held draft's chance of landing, the drafts before it included
    greedy: bool = false, // the held block's stream draws greedy (a sampled one gives no chances)
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    x: dspark.Draft,
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
    step_ms: f64 = 0, // a hold's ms over the block's drafts (time): the depth rule prices a block as all of them
    chances: bool = false, // the confidence head prices greedy verify rows (TF_ERNIE55_CONFIDENCE)

    /// A hold on a window of random taps, in ms: the median of 5 after a first (as ernie5_5-dspark times it).
    pub fn time(out: *Drafter, io: std.Io) !f64 {
        const m = out.x.m;
        const c = &m.w.config;
        const host = try out.gpa.alloc(u16, dspark.window * @as(usize, c.dspark.taps_n) * c.hidden);
        defer out.gpa.free(host);
        var prng = std.Random.DefaultPrng.init(0x686f_6c64);
        for (host) |*h| h.* = core.bf16_round.bits(prng.random().float(f32) * 2 - 1);
        var taps = try cuda.DeviceBuffer.fromHost(m.d, std.mem.sliceAsBytes(host));
        defer taps.free();
        var ctx = try dspark.Context.init(m.d, out.x.w.layers.len, out.x.rows);
        defer ctx.deinit();
        try out.x.absorb(&ctx, taps.ptr, 0, dspark.window);
        var held: [model.window_rows]u32 = undefined;
        var ms: [6]f64 = undefined;
        for (&ms) |*t| {
            try m.waiter.synchronize(m.s);
            const t0 = std.Io.Clock.awake.now(io);
            try out.x.block(&ctx, 1, held[0..out.x.rows]);
            try m.waiter.synchronize(m.s);
            t.* = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
        }
        std.mem.sort(f64, ms[1..], {}, std.sort.asc(f64));
        return ms[3];
    }

    /// The draft on `m`, whose weights hold it (weights.loadDraft); the target's taps come through the lane core.
    pub fn init(gpa: std.mem.Allocator, m: *model.Model, chances: bool) !*Drafter {
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        out.* = .{ .gpa = gpa, .x = try dspark.Draft.init(gpa, m, chances) };
        out.chances = out.x.conf.len > 0;
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.x.m.s.synchronize() catch {};
        var it = out.entries.valueIterator();
        while (it.next()) |e| {
            e.*.ctx.deinit();
            out.gpa.destroy(e.*);
        }
        out.entries.deinit(out.gpa);
        out.x.deinit();
        out.gpa.destroy(out);
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = out, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .chances = chancesFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        const d = &cast(ptr).x.m.w.config.dspark;
        return d.taps[0..d.taps_n];
    }

    /// A stream's device bytes: its context, and the target's copy of a window's taps (backend's lane `tap`).
    pub fn streamBytes(out: *const Drafter) usize {
        const c = &out.x.m.w.config;
        const ctx = out.x.w.layers.len * (dspark.window + out.x.rows) * @as(usize, c.hca.head_dim) * 2;
        return ctx + model.window_rows * @as(usize, c.dspark.taps_n) * c.hidden * 2;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        return .{
            .depth = @intCast(out.x.rows), // the block's drafts: a verify window of the pending token and them
            .step_ms = out.step_ms,
            .fixed_block = true, // every depth runs the same block
            .copy_first = true,
            .stream_bytes = out.streamBytes(),
            .prefill_warm_last_row = true, // the context reads the prompt's last row's taps alone, not its follow
            .chances = out.chances,
            .keep_probes = true,
        };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(s)) return error.DSparkStreamAlreadyOpen;
        try out.entries.ensureUnusedCapacity(out.gpa, 1);
        const e = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(e);
        e.* = .{ .ctx = try dspark.Context.init(out.x.m.d, out.x.w.layers.len, out.x.rows) };
        out.entries.putAssumeCapacity(s, e);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(s)) |kv| {
            out.x.m.s.synchronize() catch {};
            kv.value.ctx.deinit();
            out.gpa.destroy(kv.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        const c = &out.x.m.w.config;
        for (items) |item| {
            const e = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != @as(usize, c.dspark.taps_n) * c.hidden * 2) return error.DraftFeaturesUnsupported;
            try out.x.absorb(&e.ctx, f.buffer + f.offset, item.start, f.rows);
            e.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        for (items) |item| {
            const e = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > out.x.rows or item.position != e.ctx.end + 1)
                return error.DSparkHoldGeometry;
            e.greedy = out.chances and item.stream.sampling == null;
            out.x.score = e.greedy; // a sampled stream's block scores nothing
            try out.x.block(&e.ctx, item.pending, e.held[0..out.x.rows]);
            e.count = item.depth;
            if (e.greedy) {
                var reach: f64 = 1;
                for (e.reach[0..out.x.rows], out.x.chance) |*r, p| {
                    reach *= p;
                    r.* = reach;
                }
            }
        }
    }

    /// Each held draft's chance of landing, the drafts before it included: a greedy stream's (sampled: none).
    fn chancesFn(ptr: *anyopaque, s: *Stream, dest: []f64) anyerror!bool {
        const out = cast(ptr);
        const e = out.entries.get(s) orelse return false;
        if (!e.greedy or e.count == 0 or dest.len > e.count) return false;
        @memcpy(dest, e.reach[0..dest.len]);
        return true;
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, dest: []const []u32) anyerror!void {
        const out = cast(ptr);
        if (streams.len != dest.len) return error.DraftHeldCount;
        for (streams, dest) |s, d| {
            const e = out.entries.get(s) orelse return error.DraftStreamUnknown;
            if (d.len > e.count) return error.DraftHeldFewer;
            @memcpy(d, e.held[0..d.len]);
        }
    }
};
