//! --drafter on the CUDA host: a family's draft model behind the lane core's Drafted wrapper over its backend.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;
const startup = @import("cuda_startup_costs.zig");

/// What the host serves: the family's backend as is, or wrapped with a drafter in front.
pub const Served = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    target: lanes.Model = .{}, // the family's own facts: every wrap starts here, so Drafted's AND/OR never stick
    stream_bytes: usize,
    held: ?*Held = null,
    source: ?api.DraftSources.Named = null,
    prepare: ?startup.Prepare = null,
    /// The family's own per-stream buffers, when its Loaded pre-allocates them.
    family: ?struct { ctx: *anyopaque, reserve: *const fn (*anyopaque, u32) anyerror!void } = null,

    /// Per-stream buffers for `streams`; before `calibrate`, whose served tables a later rewrap of `target` would drop.
    pub fn reserve(s: *Served, streams: u32) !void {
        if (s.family) |f| try f.reserve(f.ctx, streams);
        if (s.held) |h| {
            try h.reserve(h.ctx, streams);
            s.facts = h.drafted.facts(s.target); // a drafter that times at reserve: its step, hold pass and round costs
        }
    }

    pub fn calibrate(s: *Served, gpa: Allocator, cfg: *lanes.Config) !void {
        try startup.calibrate(s, gpa, cfg);
    }

    pub fn close(s: *Served, gpa: Allocator) void {
        if (s.held) |h| {
            h.drafted.deinit();
            h.close(h.ctx);
            gpa.destroy(h);
        }
        s.held = null;
    }
};

/// A family that times its windows once its pool attaches: prices into `s.facts`; false with `problem` set.
pub fn price(comptime F: type, a: Allocator, io: std.Io, ctx: anytype, dir: []const u8, family: *anyopaque, s: *Served, problem: *[]const u8) !bool {
    if (comptime !@hasDecl(F, "priceWindows")) return true;
    s.target = F.priceWindows(family, io, ctx, dir, s.target) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native CUDA engine cannot time its windows ({s})", .{@errorName(e)});
        return false;
    };
    s.facts = if (s.held) |h| h.drafted.facts(s.target) else s.target;
    return true;
}

const Held = struct { drafted: lanes.drafted.Drafted, ctx: *anyopaque, close: *const fn (*anyopaque) void, reserve: *const fn (*anyopaque, u32) anyerror!void };

fn tpSharedMtpOn() bool {
    const sys = @import("sys");
    if (comptime !@hasDecl(sys, "environment")) return false;
    return sys.environment.read(bool, "TF_FLASHNEXT_TP_SHARED_MTP", false) catch false;
}

/// `loaded`'s backend, wrapped with the drafter `o.drafter` names when it does; null with `problem` set on refusal.
pub fn wrap(comptime F: type, a: Allocator, gpa: Allocator, io: std.Io, loaded: anytype, o: api.Open, problem: *[]const u8) !?Served {
    // #8072 / #7090: untimed shared MTP holds for one rank (or two with TF_FLASHNEXT_TP_SHARED_MTP=1) and lanes != 1
    const target = loaded.facts.servedByWith(o.tp, o.lanes, o.tp == 2 and tpSharedMtpOn());
    var s: Served = .{ .backend = loaded.backend, .facts = target, .target = target, .stream_bytes = loaded.stream_bytes };
    defer if (@hasDecl(F, "finishDrafterOpen")) F.finishDrafterOpen(loaded.ctx);
    if (@hasField(@TypeOf(loaded), "draft_kind")) if (loaded.draft_kind) |kind| {
        s.source = .{ .kind = kind, .name = o.drafter_name orelse o.drafter orelse "" };
    };
    if (@hasField(@TypeOf(loaded), "reserve")) s.family = .{ .ctx = loaded.ctx, .reserve = loaded.reserve };
    const dir = o.drafter orelse return s;
    if (!o.drafts) return s;
    if (!@hasDecl(F, "openDrafter")) {
        // a family that loads its drafter itself from its options (GLM's DFlash2) serves as it loaded
        if (comptime @hasDecl(F, "Options") and @hasField(F.Options, "drafter")) return s;
        problem.* = try std.fmt.allocPrint(a, "--drafter: {s} checkpoints load no draft model on CUDA", .{F.model_type});
        return null;
    }
    const opened = F.openDrafter(gpa, io, loaded.ctx, dir, o.drafter_bits) catch |e| {
        if (e == error.MtpDepthZero) return s;
        if (@hasDecl(F, "explain")) if (F.explain(loaded.ctx, e)) |why| {
            problem.* = why;
            return null;
        };
        problem.* = try std.fmt.allocPrint(a, "the native CUDA engine cannot load the drafter {s} ({s})", .{ dir, @errorName(e) });
        return null;
    };
    var held: ?*Held = null;
    var drafted_initialized = false;
    var transferred = false;
    defer if (!transferred) {
        if (held) |h| {
            if (drafted_initialized) h.drafted.deinit();
            gpa.destroy(h);
        }
        opened.close(opened.ctx);
    };
    const h = try gpa.create(Held);
    held = h;
    h.* = .{ .drafted = undefined, .ctx = opened.ctx, .close = opened.close, .reserve = opened.reserve };
    h.drafted = lanes.drafted.Drafted.init(gpa, loaded.backend, opened.drafter) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the drafter {s} cannot attach to this model ({s})", .{ dir, @errorName(e) });
        return null;
    };
    drafted_initialized = true;
    if (@hasField(@TypeOf(opened), "first_rows")) h.drafted.first_rows = opened.first_rows; // drafted rounds keep the target's logprob rows
    s.source = .{ .kind = opened.drafter.kind, .name = o.drafter_name orelse dir };
    s.backend = h.drafted.backend();
    s.facts = h.drafted.facts(target);
    s.stream_bytes = try h.drafted.streamBytes(loaded.stream_bytes);
    s.held = h;
    transferred = true;
    if (@hasField(@TypeOf(opened), "prepare")) {
        // a family's prepare, or an optional one when only some drafters time windows after the pool (not Qwen's MTP)
        const P = @TypeOf(opened.prepare);
        const maybe: ?(if (@typeInfo(P) == .optional) @typeInfo(P).optional.child else P) = opened.prepare;
        if (maybe) |p| s.prepare = .{ .ctx = p.ctx, .run = p.run, .bytes = if (@hasField(@TypeOf(p), "bytes")) p.bytes else 0 };
    }
    return s;
}

test "--drafter: a family that loads its own drafter (GLM's DFlash2) serves as it loaded, and one with neither refuses" {
    const F = @import("glm_cuda").native;
    try std.testing.expect(@hasField(F.Options, "drafter") and !@hasDecl(F, "openDrafter"));
    const Loaded = struct { backend: lanes.backend.Backend, facts: lanes.Model, stream_bytes: usize, draft_kind: ?[]const u8 = null };
    var loaded: Loaded = undefined;
    loaded.stream_bytes = 7;
    loaded.draft_kind = "DFlash2";
    const o: api.Open = .{ .dir = "glm", .model_type = F.model_type, .drafter = "cache/dflash2", .drafter_name = "example/DFlash2" };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const served = (try wrap(F, arena.allocator(), std.testing.allocator, std.testing.io, loaded, o, &problem)) orelse return error.TestUnexpectedResult;
    try std.testing.expect(served.held == null and served.stream_bytes == 7);
    try std.testing.expectEqualStrings("DFlash2", served.source.?.kind);
    try std.testing.expectEqualStrings("example/DFlash2", served.source.?.name);
    const Plain = struct {
        pub const model_type = "plain";
        pub const Options = struct { context: usize };
    };
    try std.testing.expect((try wrap(Plain, arena.allocator(), std.testing.allocator, std.testing.io, loaded, o, &problem)) == null);
    try std.testing.expectEqualStrings("--drafter: plain checkpoints load no draft model on CUDA", problem);
}

test "--drafter: the wrapper offers the target's first logprob row only when the family's drafter keeps rows" {
    const fixture = lanes.drafted_fixture;
    const gpa = std.testing.allocator;
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{};
    defer head.deinit();
    const Opened = struct {
        drafter: lanes.drafter.Drafter,
        ctx: *anyopaque,
        close: *const fn (*anyopaque) void,
        reserve: *const fn (*anyopaque, u32) anyerror!void,
        first_rows: bool,
    };
    const Keeps = struct {
        fn open(p: *anyopaque, rows: bool) Opened {
            return .{ .drafter = @as(*fixture.FakeDrafter, @ptrCast(@alignCast(p))).drafter(), .ctx = p, .close = close, .reserve = reserve, .first_rows = rows };
        }
        fn close(_: *anyopaque) void {}
        fn reserve(_: *anyopaque, _: u32) anyerror!void {}
    };
    const Rows = struct {
        pub const model_type = "rows";
        pub fn openDrafter(_: Allocator, _: std.Io, p: *anyopaque, _: []const u8, _: u8) !Opened {
            return Keeps.open(p, true);
        }
    };
    const NoRows = struct {
        pub const model_type = "no-rows";
        pub fn openDrafter(_: Allocator, _: std.Io, p: *anyopaque, _: []const u8, _: u8) !Opened {
            return Keeps.open(p, false);
        }
    };
    const Loaded = struct { backend: lanes.backend.Backend, facts: lanes.Model, stream_bytes: usize, ctx: *anyopaque };
    const loaded: Loaded = .{ .backend = target.backend(), .facts = fixture.base(), .stream_bytes = 0, .ctx = &head };
    const o: api.Open = .{ .dir = "target", .model_type = "rows", .drafter = "drafter" };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var problem: []const u8 = "";
    var with = (try wrap(Rows, arena.allocator(), gpa, std.testing.io, loaded, o, &problem)) orelse return error.TestUnexpectedResult;
    defer with.close(gpa);
    try std.testing.expect(with.held != null and with.backend.vtable.first_row != null);
    var without = (try wrap(NoRows, arena.allocator(), gpa, std.testing.io, loaded, o, &problem)) orelse return error.TestUnexpectedResult;
    defer without.close(gpa);
    try std.testing.expect(without.held != null and without.backend.vtable.first_row == null);
}

test "--mtp-drafts 0 reaches drafter selection so an MTP refusal does not suppress other drafter kinds" {
    var called = false;
    const Opened = struct {
        drafter: lanes.drafter.Drafter,
        ctx: *anyopaque,
        close: *const fn (*anyopaque) void,
        reserve: *const fn (*anyopaque, u32) anyerror!void,
    };
    const F = struct {
        pub const model_type = "test";
        pub fn openDrafter(_: Allocator, _: std.Io, p: *anyopaque, _: []const u8, _: u8) error{MtpDepthZero}!Opened {
            @as(*bool, @ptrCast(@alignCast(p))).* = true;
            return error.MtpDepthZero;
        }
    };
    const Loaded = struct { backend: lanes.backend.Backend, facts: lanes.Model, stream_bytes: usize, ctx: *anyopaque };
    const loaded: Loaded = .{ .backend = undefined, .facts = undefined, .stream_bytes = 0, .ctx = &called };
    const o: api.Open = .{ .dir = "target", .model_type = F.model_type, .drafter = "target", .mtp_drafts = 0 };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    const served = (try wrap(F, arena.allocator(), std.testing.allocator, std.testing.io, loaded, o, &problem)) orelse return error.TestUnexpectedResult;
    try std.testing.expect(called);
    try std.testing.expect(served.held == null);
}

test "--drafter: the served facts carry what the drafter timed at reserve, not the untimed facts it opened with" {
    const Timed = struct {
        timed: bool = false,
        const holds = [_]lanes.hold_price.HoldCost{.{ .streams = 1, .depth = 3, .ms = 2 }};
        const costs = [_]lanes.config.Cost{ .{ .width = 1, .ms = 12 }, .{ .width = 8, .ms = 20 } };
        fn of(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
        fn facts(p: *anyopaque) lanes.drafter.Facts {
            if (!of(p).timed) return .{ .depth = 3, .step_ms = 0, .shared_heads = false };
            return .{ .depth = 3, .step_ms = 1.5, .hold_costs = &holds, .window_costs = &costs, .lane_costs = &costs };
        }
        fn reserve(p: *anyopaque, _: u32) anyerror!void {
            of(p).timed = true;
        }
        fn close(_: *anyopaque) void {}
        fn taps(_: *anyopaque) []const u32 {
            return &.{};
        }
        fn open(_: *anyopaque, _: *lanes.Stream) anyerror!void {}
        fn absorb(_: *anyopaque, _: []const lanes.drafter.Absorb) anyerror!void {}
        fn hold(_: *anyopaque, _: []const lanes.drafter.Hold) anyerror!void {}
        fn held(_: *anyopaque, _: []const *lanes.Stream, _: []const []u32) anyerror!void {}
        fn release(_: *anyopaque, _: *lanes.Stream) void {}
    };
    const gpa = std.testing.allocator;
    var d: Timed = .{};
    const drafter: lanes.drafter.Drafter = .{ .ptr = &d, .vtable = &.{ .taps = Timed.taps, .facts = Timed.facts, .open = Timed.open, .absorb = Timed.absorb, .hold = Timed.hold, .held = Timed.held, .release = Timed.release } };
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var h: Held = .{ .drafted = try lanes.drafted.Drafted.init(gpa, target.backend(), drafter), .ctx = &d, .close = Timed.close, .reserve = Timed.reserve };
    defer h.drafted.deinit();
    const base: lanes.Model = .{ .exact_width = 8 };
    var s: Served = .{ .backend = h.drafted.backend(), .facts = h.drafted.facts(base), .target = base, .stream_bytes = 0, .held = &h };
    try std.testing.expectEqual(@as(f64, 0), s.facts.mtp_step_ms); // opened untimed: no prices yet
    try std.testing.expect(!s.facts.shared_heads);
    try std.testing.expectEqual(@as(usize, 0), s.facts.hold_costs.len);
    try s.reserve(8);
    try std.testing.expectEqual(@as(f64, 1.5), s.facts.mtp_step_ms);
    try std.testing.expectEqual(@as(usize, 1), s.facts.hold_costs.len);
    try std.testing.expectEqual(@as(usize, 2), s.facts.window_costs.len);
    try std.testing.expect(s.facts.limit_shared_drafts == base.limit_shared_drafts); // the rest as the drafter set it
    try std.testing.expectEqual(@as(u32, 3), s.facts.drafts);
    try std.testing.expect(s.facts.shared_heads); // the drafter's reserve facts, not the AND with its open ones
    const again = s.facts;
    try s.reserve(8); // a drafter whose facts did not change at reserve serves the facts it had
    try std.testing.expectEqualDeep(again, s.facts);
    // a drafter whose facts never change: the old rewrap of the wrapped facts gave exactly what one wrap gives
    try std.testing.expectEqualDeep(h.drafted.facts(base), h.drafted.facts(h.drafted.facts(base)));
    const shared = [_]lanes.config.Cost{.{ .width = 16, .ms = 30 }};
    d.timed = false;
    const off: lanes.Model = .{ .exact_width = 8, .shared_heads = false, .shared_costs = &shared, .shared_mtp_cap = 2 };
    var t: Served = .{ .backend = h.drafted.backend(), .facts = h.drafted.facts(off), .target = off, .stream_bytes = 0, .held = &h };
    try t.reserve(8);
    try std.testing.expect(!t.facts.shared_heads); // a target that turned shared heads off keeps them off
    try std.testing.expectEqual(@as(usize, 1), t.facts.shared_costs.len); // and its own prices and caps survive
    try std.testing.expectEqual(@as(u32, 2), t.facts.shared_mtp_cap);
}

/// Exercise Loop startup refusal through the serving wrapper with a live family context.
pub fn checkLoopDrafterRefusal() !void {
    const qwen35 = @import("qwen35");
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"dflash_config\":{}}" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    var e: qwen35.engine.Engine = undefined;
    e.g.arith = .sensenova;
    e.g.loop = .{ .start = 0, .end = 0, .count = 1, .mhc = null };
    var l: qwen35.native.Lanes = undefined;
    l.e = &e;
    l.room = .{ .ctx = &l, .read = struct {
        fn read(_: *anyopaque) ?u64 {
            unreachable;
        }
    }.read };
    var loaded: qwen35.native.Loaded = undefined;
    loaded.ctx = &l;
    var problem: []const u8 = "";
    const o: api.Open = .{ .dir = dir, .model_type = "sensenova_loop", .drafter = dir };
    const served = try wrap(qwen35.native_loop, t.allocator, t.allocator, t.io, loaded, o, &problem);
    try t.expect(served == null);
    try t.expectStringStartsWith(problem, "--drafter: SenseNova Loop drafts with its MTP head only");
    try t.expect(l.room == null);
    try t.expectStringStartsWith(qwen35.native_loop.explain(&l, error.NoLoopMtpFile).?, "--drafter: no MTP file found");
}
