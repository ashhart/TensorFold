//! tf-inkling2-serving-xpu: Inkling 2 served through the lanes on a card against the forward driven directly.
const std = @import("std");
const lanes = @import("lanes");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

const sampled: lanes.Sampling = .{ .seed = 37, .temperature = 0.8, .top_k = 64, .top_p = 0.95 };
/// The reference drives the forward in windows of this many rows; the lanes serve in `served_rows` (fitted).
const prompt_rows = 64;
const served_rows = 1024; // a 2k prompt then spans two chunks at least (the restore test cuts partway)
const server_rows = 2048; // the server's chunk width (xpu_inkling2_host.zig), before the fit to free memory
const lane_slots = 4;
const spare_slots = 2;

const Rig = struct {
    gpa: std.mem.Allocator,
    o: *open.Opened,
    b: *B,
};
const B = r.backend.Backend(open.dev, open.X.Loaded);

fn encodeRows(ctx: *anyopaque, image: lanes.stream.Image) anyerror!r.backend.Picture {
    const o: *open.Opened = @ptrCast(@alignCast(ctx));
    const rows = try o.tower.?.encode(image.pixels, image.gh, image.gw);
    return .{ .ptr = rows.buf.ptr, .handle = rows.buf.len };
}

fn freeRows(ctx: *anyopaque, p: r.backend.Picture) void {
    const o: *open.Opened = @ptrCast(@alignCast(ctx));
    var buf: @import("xpu").DeviceBuffer = .{ .ctx = &o.ctx, .ptr = p.ptr, .len = p.handle };
    buf.free();
}

/// The forward driven directly: the prompt in 64-row windows, then one row a step, each greedy.
fn reference(rg: *const Rig, prompt: []const u32, out: []u32) !void {
    return referenceRows(rg, prompt, out, &.{}, null);
}

/// A picture's tower rows on the card at prompt position `at`.
const Pic = struct { at: u32, rows: u32, ptr: ?*anyopaque };

/// `reference` with the pictures' rows fed straight to the forward, each window taking the rows inside it.
fn referenceRows(rg: *const Rig, prompt: []const u32, out: []u32, pics: []const Pic, first_top: ?*f32) !void {
    const o = rg.o;
    const hidden: usize = o.c.text.hidden;
    const slot = (try o.pool.acquire()) orelse return error.NoFreeSlot;
    defer o.pool.release(slot);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + prompt_rows);
        var head: r.forward.Head = if (end == prompt.len) .{ .head0 = @intCast(end - at - 1), .heads = 1 } else .{};
        var win: [4]r.forward.ImageRows = undefined;
        var nwin: usize = 0;
        for (pics) |pic| {
            const from = @max(at, pic.at);
            const to = @min(end, pic.at + pic.rows);
            if (from >= to) continue;
            win[nwin] = .{ .row = @intCast(from - at), .rows = @intCast(to - from), .ptr = @ptrFromInt(@intFromPtr(pic.ptr) + (from - pic.at) * hidden * 2) };
            nwin += 1;
        }
        head.images = win[0..nwin];
        try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(at), .tokens = prompt[at..end] }}, head);
        at = end;
    }
    if (first_top) |v| {
        try o.stream.synchronize();
        try o.stream.copy(v, o.x.top_v, 4);
        try o.stream.synchronize();
    }
    for (out, 0..) |*t, i| {
        if (i > 0) try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(prompt.len + i - 1), .tokens = &.{out[i - 1]} }}, .{ .heads = 1 });
        var id: i32 = 0;
        try o.stream.synchronize();
        try o.stream.copy(&id, o.x.top_id, 4);
        try o.stream.synchronize();
        t.* = @intCast(id);
    }
}

fn config(rg: *const Rig) !lanes.Config {
    var cfg = try lanes.Config.init(rg.gpa, rg.b.facts(), served_rows, r.backend.window_rows);
    cfg.timed = false;
    return cfg;
}

/// One stream alone through the lanes: its emitted tokens.
fn serve(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, reuse: lanes.stream.Reuse, proposer: ?lanes.proposer.Proposer) ![]u32 {
    return serveImages(rg, prompt, n, sampling, reuse, proposer, &.{});
}

fn serveImages(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, reuse: lanes.stream.Reuse, proposer: ?lanes.proposer.Proposer, images: []const lanes.stream.Image) ![]u32 {
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "serving", .prompt = prompt, .max_new = n, .sampling = sampling, .reuse = reuse, .drafts = proposer != null, .images = images });
    defer s.deinit(rg.gpa);
    if (proposer) |p| s.proposer = p;
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    while (!s.finished) try e.step();
    if (s.reason != .length) return error.ServingDidNotFinish;
    if (reuse.saved != null and (s.cached != reuse.at or s.reuse_failed)) return error.SnapshotNotRestored;
    return rg.gpa.dupe(u32, s.emitted());
}

fn same(name: []const u8, a: []const u32, b: []const u32) !void {
    if (std.mem.eql(u32, a, b)) return;
    std.debug.print("SERVING {s}: MISMATCH\n  {any}\n  {any}\n", .{ name, a, b });
    return error.ServingMismatch;
}

fn pass(name: []const u8) void {
    std.debug.print("SERVING {s}: PASS\n", .{name});
}

/// Greedy through the lanes equals the driver's, token for token.
fn servedIsDriven(rg: *const Rig, prompt: []const u32) !void {
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    try reference(rg, prompt, want);
    const got = try serve(rg, prompt, 12, null, .{}, null);
    defer rg.gpa.free(got);
    try same("served greedy = driver", want, got);
    pass("served greedy = driver");
}

/// Four streams in one engine (two greedy, two seeded) equal each alone.
fn concurrent(rg: *const Rig, ids: []const u32) !void {
    const cuts = [lane_slots][2]usize{ .{ 0, 257 }, .{ 17, @min(ids.len, 1042) }, .{ 300, @min(ids.len, 900) }, .{ 5, 70 } };
    var solo: [lane_slots][]u32 = undefined;
    var made: usize = 0;
    defer for (solo[0..made]) |x| rg.gpa.free(x);
    for (cuts, 0..) |c, i| {
        solo[i] = try serve(rg, ids[c[0]..c[1]], 10, if (i % 2 == 0) null else sampled, .{}, null);
        made += 1;
    }
    var streams: [lane_slots]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*x| x.deinit(rg.gpa);
    for (cuts, 0..) |c, i| {
        streams[i] = try lanes.Stream.init(rg.gpa, .{ .id = "concurrent", .prompt = ids[c[0]..c[1]], .max_new = 10, .sampling = if (i % 2 == 0) null else sampled });
        opened += 1;
    }
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    for (&streams) |*x| try e.addStream(x);
    var live = true;
    while (live) {
        try e.step();
        live = false;
        for (&streams) |*x| live = live or !x.finished;
    }
    for (&streams, solo) |*x, want| {
        if (x.reason != .length) return error.ServingDidNotFinish;
        try same("concurrent = solo", want, x.emitted());
    }
    pass("concurrent = solo (two greedy, two seeded)");
}

const Keeper = struct {
    b: *B,
    saved: ?*r.backend.Saved = null,

    fn at(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
        const k: *@This() = @ptrCast(@alignCast(ptr));
        k.saved = k.b.saveState(s, mark) catch |e| blk: {
            std.debug.print("saveState {d}: {s}\n", .{ mark, @errorName(e) });
            break :blk null;
        };
    }
};

/// A state kept at `cut` and restored through the prompt-reuse hook gives the fresh run's tokens.
fn resumed(rg: *const Rig, prompt: []const u32, cut: u32, sampling: ?lanes.Sampling) !void {
    const fresh = try serve(rg, prompt, 8, sampling, .{}, null);
    defer rg.gpa.free(fresh);
    var keeper: Keeper = .{ .b = rg.b };
    defer if (keeper.saved) |x| rg.b.dropState(x);
    {
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "snapshot", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{cut} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        var cfg = try config(rg);
        defer cfg.deinit(rg.gpa);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
        defer e.deinit();
        try e.addStream(&s);
        while (!s.finished) try e.step();
    }
    const saved = keeper.saved orelse return error.SnapshotNotSaved;
    const again = try serve(rg, prompt, 8, sampling, .{ .saved = saved, .at = cut }, null);
    defer rg.gpa.free(again);
    try same("resumed = fresh", fresh, again);
}

/// Kept states take pool slots: saving stops at the slots left, held states close admission, dropping frees them.
fn budget(rg: *const Rig, ids: []const u32) !void {
    const prompt = ids[0..70];
    const slots = rg.o.pool.nslots;
    var kept: [16]?*r.backend.Saved = @splat(null);
    var made: usize = 0;
    defer for (kept[0..made]) |x| rg.b.dropState(x.?);
    while (made < kept.len) {
        var keeper: Keeper = .{ .b = rg.b };
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "budget", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{64} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        defer rg.b.backend().release(&s);
        try rg.b.backend().prefill(&s);
        kept[made] = keeper.saved orelse break;
        made += 1;
    }
    if (made != slots - 1 or rg.b.keptStates() != made) return error.BudgetNotEnforced;
    if (rg.b.snapBytes(64) != rg.o.pool.shape.slotBytes()) return error.SnapshotBytes;
    pass("kept states are bounded by the pool slots");
}

/// A kept state restored onto a stream partway through its prompt gives the fresh run's tokens.
fn restored(rg: *const Rig, prompt: []const u32) !void {
    const fresh = try serve(rg, prompt, 6, null, .{}, null);
    defer rg.gpa.free(fresh);
    var keeper: Keeper = .{ .b = rg.b };
    defer if (keeper.saved) |x| rg.b.dropState(x);
    const b = rg.b.backend();
    {
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "restore", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{64} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        defer b.release(&s);
        try b.prefill(&s);
    }
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "restore2", .prompt = prompt, .max_new = 6 });
    defer s.deinit(rg.gpa);
    defer b.release(&s);
    if (try b.vtable.prefill_step.?(b.ptr, &s, 0)) return error.PromptTooShortToRestore;
    try rg.b.restoreState(&s, keeper.saved orelse return error.SnapshotNotSaved);
    while (!try b.vtable.prefill_step.?(b.ptr, &s, 0)) {}
    var out: [6]u32 = undefined;
    var h = try b.first(&s, prompt.len);
    out[0] = try b.read(h);
    for (1..6) |i| {
        h = try b.queue(&s, .{ .value = out[i - 1] }, prompt.len + i);
        out[i] = try b.read(h);
    }
    try same("restoreState = fresh", fresh, &out);
    pass("restoreState partway through a prompt = fresh");
}

/// The tower's host input for a generated picture, and the prompt around its placeholders.
const Generated = struct { pixels: []f32, gh: u32, gw: u32, prompt: []u32 };

fn generated(rg: *const Rig, ids: []const u32, at: u32) !Generated {
    const w = 90;
    const h = 70;
    var rgb: [w * h * 3]u8 = undefined;
    for (0..h) |y| for (0..w) |x| for (0..3) |c| {
        rgb[(y * w + x) * 3 + c] = @truncate((x * 5 + y * 3 + c * 61) ^ (x * y >> 2));
    };
    const pixels = try r.vision_host.vision_image.patchify(rg.gpa, &rgb, w, h);
    const gh: u32 = (h + 39) / 40;
    const gw: u32 = (w + 39) / 40;
    const tokens = gh * gw;
    const prompt = try rg.gpa.alloc(u32, at + tokens + 30);
    @memcpy(prompt[0..at], ids[0..at]);
    @memset(prompt[at..][0..tokens], rg.o.c.image_token);
    @memcpy(prompt[at + tokens ..], ids[at..][0..30]);
    return .{ .pixels = pixels, .gh = gh, .gw = gw, .prompt = prompt };
}

/// The tower's rows on a reference picture equal what the X7 runner saved (device_proj_out.bf16), bit for bit.
fn towerMatchesRunner(rg: *const Rig, io: std.Io, dir: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const rgb_path = try std.fmt.allocPrint(rg.gpa, "{s}/rgb.npy", .{dir});
    defer rg.gpa.free(rgb_path);
    const npy = try cwd.readFileAlloc(io, rgb_path, rg.gpa, .limited(1 << 28));
    defer rg.gpa.free(npy);
    const head = npy[10 .. 10 + std.mem.readInt(u16, npy[8..10], .little)];
    const at = std.mem.indexOf(u8, head, "'shape': (").? + 10;
    var it = std.mem.tokenizeAny(u8, head[at..std.mem.indexOfScalarPos(u8, head, at, ')').?], ", ");
    const h = try std.fmt.parseInt(usize, it.next().?, 10);
    const w = try std.fmt.parseInt(usize, it.next().?, 10);
    const pixels = try r.vision_host.vision_image.patchify(rg.gpa, npy[10 + head.len ..], w, h);
    defer rg.gpa.free(pixels);
    const gh: u32 = @intCast((h + 39) / 40);
    const gw: u32 = @intCast((w + 39) / 40);
    var rows = try rg.o.tower.?.encode(pixels, gh, gw);
    defer rows.free();
    const bytes = try rg.gpa.alloc(u8, rows.buf.len);
    defer rg.gpa.free(bytes);
    try rows.buf.download(rg.o.stream, 0, bytes);
    const want_path = try std.fmt.allocPrint(rg.gpa, "{s}/device_proj_out.bf16", .{dir});
    defer rg.gpa.free(want_path);
    const want = try cwd.readFileAlloc(io, want_path, rg.gpa, .limited(1 << 28));
    defer rg.gpa.free(want);
    if (!std.mem.eql(u8, want, bytes[0..want.len]) or want.len != @as(usize, gh * gw) * rg.o.c.text.hidden * 2) return error.TowerRowsDiffer;
    pass("tower rows on the reference picture = the runner's, bit for bit");
}

/// A served picture prompt (the backend's tower, the lanes) equals the forward fed the tower's rows directly.
fn pictured(rg: *const Rig, ids: []const u32) !void {
    const g = try generated(rg, ids, 20);
    defer rg.gpa.free(g.pixels);
    defer rg.gpa.free(g.prompt);
    const tokens = g.gh * g.gw;
    const image: lanes.stream.Image = .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .at = 20, .tokens = tokens, .hash = 0x5eed };
    var rows = try rg.o.tower.?.encode(g.pixels, g.gh, g.gw);
    defer rows.free();
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    var with_v: f32 = 0;
    try referenceRows(rg, g.prompt, want, &.{.{ .at = 20, .rows = tokens, .ptr = rows.buf.ptr }}, &with_v);
    const got = try serveImages(rg, g.prompt, 12, null, .{}, null, &.{image});
    defer rg.gpa.free(got);
    try same("served picture = driver on the tower rows", want, got);
    const bare = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(bare);
    var bare_v: f32 = 0;
    try referenceRows(rg, g.prompt, bare, &.{}, &bare_v);
    // the first logit moved
    if (@as(u32, @bitCast(with_v)) == @as(u32, @bitCast(bare_v))) return error.PictureRowsNotSpliced;
    pass("served picture = driver on the tower rows (its first top logit differs from the bare placeholders)");
    const sampled_got = try serveImages(rg, g.prompt, 12, sampled, .{}, null, &.{image});
    defer rg.gpa.free(sampled_got);
    const again = try serveImages(rg, g.prompt, 12, sampled, .{}, null, &.{image});
    defer rg.gpa.free(again);
    try same("seeded picture twice", sampled_got, again);
    pass("served picture, seeded, repeatable");
}

/// A picture across a prompt chunk's last row: served = the driver, and resumed inside or after it = fresh.
fn pictureAcross(rg: *const Rig, ids: []const u32, at: u32) !void {
    const g = try generated(rg, ids, at);
    defer rg.gpa.free(g.pixels);
    defer rg.gpa.free(g.prompt);
    const tokens = g.gh * g.gw;
    const image: lanes.stream.Image = .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .at = at, .tokens = tokens, .hash = 0x5eed + at };
    var rows = try rg.o.tower.?.encode(g.pixels, g.gh, g.gw);
    defer rows.free();
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    try referenceRows(rg, g.prompt, want, &.{.{ .at = at, .rows = tokens, .ptr = rows.buf.ptr }}, null);
    const got = try serveImages(rg, g.prompt, 12, null, .{}, null, &.{image});
    defer rg.gpa.free(got);
    try same("served picture across a chunk = driver", want, got);
    for ([_]u32{ at + 2, at + tokens + 4 }) |cut| {
        var keeper: Keeper = .{ .b = rg.b };
        defer if (keeper.saved) |x| rg.b.dropState(x);
        {
            var s = try lanes.Stream.init(rg.gpa, .{ .id = "snapshot", .prompt = g.prompt, .max_new = 1, .reuse = .{ .marks = &.{cut} }, .images = &.{image} });
            defer s.deinit(rg.gpa);
            s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
            var cfg = try config(rg);
            defer cfg.deinit(rg.gpa);
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
            defer e.deinit();
            try e.addStream(&s);
            while (!s.finished) try e.step();
        }
        const saved = keeper.saved orelse return error.SnapshotNotSaved;
        const again = try serveImages(rg, g.prompt, 12, null, .{ .saved = saved, .at = cut }, null, &.{image});
        defer rg.gpa.free(again);
        try same("resumed picture prompt = fresh", want, again);
    }
    std.debug.print("SERVING picture rows {d}..{d}: served = driver, resumed at {d} and {d} = fresh: PASS\n", .{ at, at + tokens, at + 2, at + tokens + 4 });
}

/// The backend's encoder with its rows counted, failing from the `fail_at`th picture on.
const Counted = struct {
    o: *open.Opened,
    fail_at: u32,
    encoded: u32 = 0,
    freed: u32 = 0,

    fn encode(ctx: *anyopaque, image: lanes.stream.Image) anyerror!r.backend.Picture {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        if (c.encoded + 1 >= c.fail_at) return error.PictureInjected;
        const rows = try encodeRows(c.o, image);
        c.encoded += 1;
        return rows;
    }

    fn free(ctx: *anyopaque, p: r.backend.Picture) void {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        c.freed += 1;
        freeRows(c.o, p);
    }
};

const Stop = struct {
    cancelled: bool = false,

    fn check(ptr: *anyopaque) bool {
        const c: *Stop = @ptrCast(@alignCast(ptr));
        return c.cancelled;
    }
};

/// Two pictures in one prompt = the driver; a failed or cancelled prefill after the first frees it; retries match.
fn pictureFaults(rg: *const Rig, ids: []const u32) !void {
    const g = try generated(rg, ids, 20);
    defer rg.gpa.free(g.pixels);
    defer rg.gpa.free(g.prompt);
    const tokens = g.gh * g.gw;
    const second: u32 = 20 + tokens + 60; // past the first 64-row step
    const prompt = try rg.gpa.alloc(u32, second + tokens + 30);
    defer rg.gpa.free(prompt);
    @memcpy(prompt[0 .. 20 + tokens], g.prompt[0 .. 20 + tokens]);
    @memcpy(prompt[20 + tokens .. second], ids[20..80]);
    @memset(prompt[second..][0..tokens], rg.o.c.image_token);
    @memcpy(prompt[second + tokens ..], ids[80..110]);
    const images = [2]lanes.stream.Image{
        .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .at = 20, .tokens = tokens, .hash = 0x2a },
        .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .at = second, .tokens = tokens, .hash = 0x2b },
    };
    var rows = try rg.o.tower.?.encode(g.pixels, g.gh, g.gw);
    defer rows.free();
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    const pics = [2]Pic{ .{ .at = 20, .rows = tokens, .ptr = rows.buf.ptr }, .{ .at = second, .rows = tokens, .ptr = rows.buf.ptr } };
    try referenceRows(rg, prompt, want, &pics, null);
    const got = try serveImages(rg, prompt, 12, null, .{}, null, &images);
    defer rg.gpa.free(got);
    try same("two pictures in one prompt = driver", want, got);
    pass("two pictures in one prompt = driver");

    const real = rg.b.p.encoder;
    defer rg.b.p.encoder = real;
    const back = rg.b.backend();
    for ([_]bool{ false, true }) |cancel| {
        var count: Counted = .{ .o = rg.o, .fail_at = if (cancel) 3 else 2 };
        rg.b.p.encoder = .{ .ctx = &count, .encode = Counted.encode, .free = Counted.free };
        var stop: Stop = .{};
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "fault", .prompt = prompt, .max_new = 1, .images = &images, .cancel_check = .{ .ptr = &stop, .check = Stop.check } });
        defer s.deinit(rg.gpa);
        if (try back.vtable.prefill_step.?(back.ptr, &s, 64)) return error.PrefillEndedEarly;
        if (count.encoded != 1 or count.freed != 0) return error.PictureNotHeld;
        stop.cancelled = cancel;
        const expected = if (cancel) error.Cancelled else error.PictureInjected;
        if (back.vtable.prefill_step.?(back.ptr, &s, 0)) |_| return error.PrefillDidNotFail else |e| if (e != expected) return e;
        if (count.freed != 1) return error.PictureNotFreed;
        rg.b.p.encoder = real;
        const again = try serveImages(rg, prompt, 12, null, .{}, null, &images);
        defer rg.gpa.free(again);
        try same("pictured retry = driver", want, again);
        pass(if (cancel) "pictured prefill cancelled after its first picture, rows freed, retry = driver" else "pictured prefill failed after its first picture, rows freed, retry = driver");
    }

    // a shutdown with a pictured lane still filling
    var count: Counted = .{ .o = rg.o, .fail_at = 3 };
    var parts = rg.b.p;
    parts.encoder = .{ .ctx = &count, .encode = Counted.encode, .free = Counted.free };
    var other = B.init(rg.gpa, parts);
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "close", .prompt = prompt, .max_new = 1, .images = &images });
    defer s.deinit(rg.gpa);
    const closing = other.backend();
    if (try closing.vtable.prefill_step.?(closing.ptr, &s, 64)) return error.PrefillEndedEarly;
    const slot = for (other.streams, 0..) |x, i| {
        if (x == &s) break @as(u32, @intCast(i));
    } else return error.UnknownStream;
    other.deinit();
    rg.o.pool.release(slot);
    if (count.encoded != 1 or count.freed != 1) return error.PictureNotFreed;
    pass("backend shutdown with a pictured lane filling frees its rows");
}

/// Priced copies that alternate whole matches, a first-row rejection and a prefix match.
const Copier = struct {
    prompt_len: usize,
    plain: []const u32,
    out: [4]u32 = undefined,
    calls: usize = 0,
    rejected: bool = false,
    partial: bool = false,
    full: bool = false,

    fn propose(ptr: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        const n = context.len - c.prompt_len;
        if (n >= c.plain.len or most < 2) return &.{};
        const count = @min(c.out.len, @min(c.plain.len - n, @as(usize, @intCast(most))));
        for (c.out[0..count], 0..) |*token, i| token.* = c.plain[n + i];
        const mode = c.calls % 3;
        if (mode == 0 and count >= 2) {
            c.full = true;
        } else if (mode == 1 and count >= 2) {
            c.out[0] = if (c.out[0] == 0) 1 else 0;
            c.rejected = true;
        } else if (count >= 2) {
            c.out[1] = if (c.out[1] == 0) 1 else 0;
            c.partial = true;
        }
        c.calls += 1;
        return c.out[0..count];
    }

    fn proposer(c: *Copier) lanes.proposer.Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = propose, .last_match = struct {
            fn f(_: *anyopaque) i64 {
                return 1;
            }
        }.f, .priced = true } };
    }
};

/// Copied drafts verify in windows and roll back (conv states included): the tokens are the plain run's.
fn copied(rg: *const Rig, prompt: []const u32, sampling: ?lanes.Sampling) !void {
    const plain = try serve(rg, prompt, 12, sampling, .{}, null);
    defer rg.gpa.free(plain);
    var copier: Copier = .{ .prompt_len = prompt.len, .plain = plain };
    const got = try serve(rg, prompt, 12, sampling, .{}, copier.proposer());
    defer rg.gpa.free(got);
    try same("copied drafts = plain", plain, got);
    if (!(copier.full and copier.rejected and copier.partial)) return error.CopyCaseMissing;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const dir = args.next() orelse return error.Usage;
    const ref = args.next() orelse return error.Usage;
    const prompt = args.next() orelse return error.Usage;
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;
    const gen_arg: u32 = if (args.next()) |n| try std.fmt.parseInt(u32, n, 10) else 0;
    const gen: ?u32 = if (gen_arg > 0) gen_arg else null; // only print the driven tokens
    const pic_dir = args.next(); // a reference picture's folder: the tower against the X7 runner's saved rows
    const raw = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(raw);
    const ids = try gpa.alloc(u32, raw.len);
    defer gpa.free(ids);
    for (ids, raw) |*x, v| x.* = @intCast(v);
    { // the first open closes before the server-width one opens: one model on the card at a time
        const context: u32 = @intCast(std.mem.alignForward(usize, ids.len + 64, 256));
        const o = try open.Opened.open(gpa, io, dir, ordinal, context, lane_slots + spare_slots, served_rows, 0, true, null);
        defer o.deinit();
        const g = try r.glue.Geometry.fromText(o.c.text);
        var b = B.init(gpa, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab, .encoder = .{ .ctx = o, .encode = encodeRows, .free = freeRows } });
        defer b.deinit();
        const rg: Rig = .{ .gpa = gpa, .o = o, .b = &b };
        if (gen) |n| {
            const out = try gpa.alloc(u32, n);
            defer gpa.free(out);
            try reference(&rg, ids, out);
            for (out) |t| std.debug.print("{d} ", .{t});
            std.debug.print("\n", .{});
            return;
        }
        try servedIsDriven(&rg, ids);
        try pictured(&rg, ids);
        std.debug.print("SERVING served chunk: {d} rows fitted ({d} wanted)\n", .{ o.rows, served_rows });
        for ([_]u32{ 61, o.rows - 3 }) |at| { // across the driver's 64-row window, then across the served chunk
            if (ids.len < at + 40) return error.PromptTooShort;
            try pictureAcross(&rg, ids, at);
        }
        if (pic_dir) |d| try towerMatchesRunner(&rg, io, d);
        try pictureFaults(&rg, ids);
        try concurrent(&rg, ids);
        for ([_]u32{ 17, 64, 300 }) |cut| try resumed(&rg, ids[0..@min(ids.len, 600)], cut, null);
        pass("resumed = fresh (greedy, cuts 17, 64, 300)");
        try resumed(&rg, ids[0..@min(ids.len, 600)], 100, sampled);
        pass("resumed = fresh (seeded)");
        try restored(&rg, ids[0..200]);
        try budget(&rg, ids);
        try copied(&rg, ids[0..64], null);
        pass("copied drafts, rollback and keep (greedy)");
        try copied(&rg, ids[0..64], sampled);
        pass("copied drafts, rollback and keep (seeded)");
    }
    try acrossServerChunk(gpa, io, dir, ordinal, ids);
    std.debug.print("SERVING ALL PASS\n", .{});
}

/// Reopened for one stream, whose chunk is the server's widest (streams share it): a picture across its last row.
fn acrossServerChunk(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ordinal: ?u32, ids: []const u32) !void {
    const context: u32 = @intCast(std.mem.alignForward(usize, server_rows + 128, 256));
    const o = try open.Opened.open(gpa, io, dir, ordinal, context, 1, server_rows, 0, true, null);
    defer o.deinit();
    const g = try r.glue.Geometry.fromText(o.c.text);
    var b = B.init(gpa, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab, .encoder = .{ .ctx = o, .encode = encodeRows, .free = freeRows } });
    defer b.deinit();
    const rg: Rig = .{ .gpa = gpa, .o = o, .b = &b };
    const long = try gpa.alloc(u32, o.rows + 64); // the prompt's ids over again, past the chunk
    defer gpa.free(long);
    for (long, 0..) |*x, i| x.* = ids[i % ids.len];
    std.debug.print("SERVING server chunk: {d} rows fitted ({d} wanted)\n", .{ o.rows, server_rows });
    try pictureAcross(&rg, long, o.rows - 3);
    pass("picture across the server-width chunk: served = driver, resumed = fresh");
}
