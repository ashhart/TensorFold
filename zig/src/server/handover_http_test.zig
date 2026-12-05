//! #2349 over HTTP: the real routes, server and lane host; each serving process is a new server over one disk root.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const json = @import("json");
const server = @import("root.zig");
const late = @import("late_system_test.zig");
const pc = api.prompt_cache;
const gpa = std.testing.allocator;
const io = std.testing.io;
const Allocator = std.mem.Allocator;

/// The fake target's kept states as rows a store writes and reads back: a state at `at` is its first `at` tokens.
const Snaps = struct {
    f: *lanes.fake.Fake,

    fn target(ctx: *anyopaque) *lanes.fake.Fake {
        const s: *Snaps = @ptrCast(@alignCast(ctx));
        return s.f;
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        return target(ctx).save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores; // the lane backend restores inside its own prompt pass
    }
    fn drop(ctx: *anyopaque, saved: pc.Saved) void {
        target(ctx).drop(saved);
    }
    fn words(saved: pc.Saved) []u8 {
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        return std.mem.sliceAsBytes(kept.items);
    }
    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), alloc: Allocator) !void {
        try out.append(alloc, .{ .bytes = @as(u64, at) * 4, .row = 4 });
    }
    fn gather(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) !void {
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(out[o..][0..@intCast(r.len)], words(saved)[@intCast(r.off)..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    fn blank(ctx: *anyopaque, at: u32) !pc.Saved {
        const f = target(ctx);
        const k = try f.gpa.create(std.ArrayList(u32));
        k.* = .empty;
        try k.appendNTimes(f.gpa, 0, at);
        return k;
    }
    fn scatter(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) !void {
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(words(saved)[@intCast(r.off)..][0..@intCast(r.len)], in[o..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    const image: pc.rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };
    fn family(s: *Snaps) pc.Snapshots {
        return .{ .ptr = s, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &image } };
    }
};

/// One serving process: a server over its own lane host, fake target and prompt store with a disk tier at `root`.
const Node = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    snaps: Snaps,
    disk: *pc.rows.Rows,
    store: pc.Store,
    host: api.LaneHost,
    text: late.DropLate,
    srv: *server.Server,

    fn init(root: []const u8, identity: u64, handover: bool) !*Node {
        // a refused server (Windows refuses --handover) stops its lane host and frees all made before it
        const n = try gpa.create(Node);
        errdefer gpa.destroy(n);
        n.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        errdefer n.cfg.deinit(gpa);
        n.target = .{ .gpa = gpa };
        errdefer n.target.deinit();
        n.clock = .{};
        n.core = lanes.Engine.init(gpa, &n.cfg, n.target.backend(), n.clock.clock());
        errdefer n.core.deinit();
        n.snaps = .{ .f = &n.target };
        n.disk = try pc.rows.Rows.open(gpa, n.snaps.family(), .{ .root = root, .identity = identity, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
        errdefer n.disk.deinit();
        n.store = pc.Store.init(gpa, n.snaps.family(), .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
        errdefer n.store.deinit();
        n.store.most = 64;
        n.store.disk = n.disk;
        n.host = api.LaneHost.init(gpa, io, &n.core, .{ .lanes = 1, .prompt_cache = true });
        n.host.cache = &n.store;
        try n.host.start();
        errdefer n.host.stop();
        n.text = .{};
        const config: server.Config = .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .saved_conversations = true, .handover = handover };
        n.srv = try server.Server.init(gpa, io, n.host.engine(), n.text.text(), config, null);
        return n;
    }

    fn deinit(n: *Node) void {
        n.srv.deinit();
        n.host.stop();
        n.store.deinit();
        n.disk.deinit();
        n.core.deinit();
        n.target.deinit();
        n.cfg.deinit(gpa);
        gpa.destroy(n);
    }
};

const Pair = struct { id: []const u8, token: []const u8 };

/// What a route answered: its status, the error code, and the fields each route's reply carries (-1: absent).
const Answer = struct { status: u16, code: []const u8 = "", content: []const u8 = "", cached: i64 = -1, tokens: i64 = -1, loaded: i64 = -1, id: []const u8 = "", token: []const u8 = "" };

fn text(v: ?json.Value) []const u8 {
    const x = v orelse return "";
    return if (x == .string) x.string else "";
}

fn call(a: Allocator, n: *Node, path: []const u8, payload: []const u8) !Answer {
    const got = try late.exchange(n.srv, path, payload);
    defer gpa.free(got.body);
    var out: Answer = .{ .status = got.status };
    const v = switch (try json.parse(a, try a.dupe(u8, got.body))) {
        .ok => |x| x,
        .err => return error.BadReply,
    };
    if (v.get("error")) |e| out.code = text(e.get("code"));
    if (v.get("choices")) |c| out.content = text(c.array[0].get("message").?.get("content"));
    if (v.get("usage")) |u| out.cached = u.get("prompt_tokens_details").?.get("cached_tokens").?.int64().?;
    if (v.get("tokens")) |t| out.tokens = t.int64().?;
    if (v.get("loaded_tokens")) |t| out.loaded = t.int64().?;
    out.id = text(v.get("id"));
    out.token = text(v.get("token"));
    return out;
}

/// A chat body for `messages` (a JSON array), in the handover `pair` names, if any.
fn body(a: Allocator, messages: []const u8, pair: ?Pair) ![]const u8 {
    const p = pair orelse return std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":4,\"messages\":{s}}}", .{messages});
    return std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":4,\"messages\":{s},\"handover\":{{\"id\":\"{s}\",\"token\":\"{s}\"}}}}", .{ messages, p.id, p.token });
}

fn chat(a: Allocator, n: *Node, messages: []const u8, pair: ?Pair) !Answer {
    return call(a, n, "/v1/chat/completions", try body(a, messages, pair));
}

fn make(a: Allocator, n: *Node) !Pair {
    const made = try call(a, n, "/v1/imprint/handover", "{}");
    try std.testing.expectEqual(@as(u16, 200), made.status);
    return .{ .id = made.id, .token = made.token };
}

/// The reply a new server with no kept state gives `messages`: what every resumed turn must equal.
fn fresh(a: Allocator, messages: []const u8) !Answer {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const n = try Node.init(root, 7, false);
    defer n.deinit();
    const r = try chat(a, n, messages, null);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expectEqual(@as(i64, 0), r.cached);
    return r;
}

const y_messages = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"}]"; // its prompt is x's first part
const x_messages = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"},{\"role\":\"assistant\",\"content\":\"it is wide\"},{\"role\":\"user\",\"content\":\"and deep?\"}]";
const x2_messages = "[{\"role\":\"user\",\"content\":\"tell me about the sea\"},{\"role\":\"assistant\",\"content\":\"it is wide\"},{\"role\":\"user\",\"content\":\"and deep?\"},{\"role\":\"assistant\",\"content\":\"very\"},{\"role\":\"user\",\"content\":\"how deep?\"}]";

test "handover over HTTP: three sessions in a row, each a new server; each resumes exactly the state's length" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover (handover.platform)
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const ref_x = try fresh(a, x_messages);
    const ref_x2 = try fresh(a, x2_messages);

    var h: Pair = undefined;
    var exported: i64 = 0;
    { // session A: a scope of its own, one turn in it, and the export
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        h = try make(a, n);
        const turn = try chat(a, n, x_messages, h);
        try std.testing.expectEqual(@as(u16, 200), turn.status);
        try std.testing.expectEqual(@as(i64, 0), turn.cached);
        try std.testing.expectEqualStrings(ref_x.content, turn.content);
        const out = try call(a, n, "/v1/imprint/export", try body(a, x_messages, h));
        try std.testing.expectEqual(@as(u16, 200), out.status);
        try std.testing.expect(out.tokens > 0);
        exported = out.tokens;
    }
    { // session B, a new server: the import resumes exactly its length; no request without the token reaches it
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        const in = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h));
        try std.testing.expectEqual(@as(u16, 200), in.status);
        try std.testing.expectEqual(exported, in.loaded);
        const bundle_dir = try std.fmt.allocPrint(a, "handovers/{s}", .{h.id});
        try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, bundle_dir, .{})); // single use
        const retry = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h)); // its bundle is gone now
        try std.testing.expectEqual(@as(u16, 404), retry.status);
        try std.testing.expectEqualStrings("handover_not_found", retry.code);
        const plain = try chat(a, n, x_messages, null); // the same request with no handover named
        try std.testing.expectEqual(@as(i64, 0), plain.cached);
        const turn = try chat(a, n, x_messages, h);
        try std.testing.expectEqual(@as(u16, 200), turn.status);
        try std.testing.expectEqual(in.loaded, turn.cached);
        try std.testing.expectEqualStrings(ref_x.content, turn.content);
        const next = try chat(a, n, x2_messages, h);
        try std.testing.expect(next.cached >= in.loaded);
        try std.testing.expectEqualStrings(ref_x2.content, next.content);
        const out = try call(a, n, "/v1/imprint/export", try body(a, x2_messages, h));
        try std.testing.expectEqual(@as(u16, 200), out.status);
        try std.testing.expect(out.tokens > exported);
        exported = out.tokens;
    }
    { // session C, a third server, imports B's own export
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        const in = try call(a, n, "/v1/imprint/import", try body(a, x2_messages, h));
        try std.testing.expectEqual(@as(u16, 200), in.status);
        try std.testing.expectEqual(exported, in.loaded);
        const turn = try chat(a, n, x2_messages, h);
        try std.testing.expectEqual(in.loaded, turn.cached);
        try std.testing.expectEqualStrings(ref_x2.content, turn.content);
    }
}

/// `handovers/<name>` and its stores set to `mode`: 0o500 blocks deletes inside, not reads or the bundle's rename.
fn bundleMode(a: Allocator, tmp: *std.testing.TmpDir, name: []const u8, mode: std.c.mode_t) !void {
    var dir = try tmp.dir.openDir(io, try std.fmt.allocPrint(a, "handovers/{s}", .{name}), .{ .iterate = true });
    defer dir.close(io);
    if (std.c.fchmod(dir.handle, mode) != 0) return error.Chmod;
    var it = dir.iterate();
    while (try it.next(io)) |e| if (e.kind == .directory) {
        // A real fd: Linux opens a plain directory O_PATH, and fchmod refuses that.
        var store = try dir.openDir(io, e.name, .{ .iterate = true });
        defer store.close(io);
        if (std.c.fchmod(store.handle, mode) != 0) return error.Chmod;
    };
}

/// The claimed leftovers of `id` under `handovers/`: `.<id>.used-…`, kept when their delete fails.
fn leftover(a: Allocator, tmp: *std.testing.TmpDir, id: []const u8) !?[]const u8 {
    var dir = try tmp.dir.openDir(io, "handovers", .{ .iterate = true });
    defer dir.close(io);
    const prefix = try std.fmt.allocPrint(a, ".{s}.used-", .{id});
    var it = dir.iterate();
    while (try it.next(io)) |e| if (std.mem.startsWith(u8, e.name, prefix)) return try a.dupe(u8, e.name);
    return null;
}

test "handover over HTTP: a bundle whose delete fails after its import is still never imported again" {
    if (@import("builtin").os.tag == .windows or std.c.getuid() == 0) return error.SkipZigTest; // root deletes anyway
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var h: Pair = undefined;
    { // session A exports, then its store files are made undeletable (still readable)
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        h = try make(a, n);
        try std.testing.expectEqual(@as(u16, 200), (try chat(a, n, x_messages, h)).status);
        try std.testing.expectEqual(@as(u16, 200), (try call(a, n, "/v1/imprint/export", try body(a, x_messages, h))).status);
    }
    try bundleMode(a, &tmp, h.id, 0o500);
    { // session B, a new server: the import succeeds although deleting the bundle fails
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        const in = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h));
        try std.testing.expectEqual(@as(u16, 200), in.status);
        try std.testing.expectEqual(in.loaded, (try chat(a, n, x_messages, h)).cached);
    }
    { // session C, a third server with the same id and token: no bundle to import, so no second copy of the state
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        const again = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h));
        try std.testing.expectEqual(@as(u16, 404), again.status);
        try std.testing.expectEqualStrings("handover_not_found", again.code);
        try std.testing.expectEqual(@as(i64, -1), (try chat(a, n, x_messages, h)).cached);
    }
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, try std.fmt.allocPrint(a, "handovers/{s}", .{h.id}), .{}));
    const kept = (try leftover(a, &tmp, h.id)) orelse return error.DeleteDidNotFail; // the planted fault really happened
    try bundleMode(a, &tmp, kept, 0o700); // so the test directory can be removed
}

/// One payload byte of every file in the bundle's store flipped, sizes kept: each fails its sha256 check.
fn corrupt(a: Allocator, tmp: *std.testing.TmpDir, id: []const u8) !void {
    var dir = try tmp.dir.openDir(io, try std.fmt.allocPrint(a, "handovers/{s}", .{id}), .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| if (e.kind == .directory) {
        var store = try dir.openDir(io, e.name, .{ .iterate = true });
        defer store.close(io);
        var files = store.iterate();
        while (try files.next(io)) |f| {
            const data = try store.readFileAlloc(io, f.name, a, .limited(1 << 20));
            data[0] ^= 0x01;
            try store.writeFile(io, .{ .sub_path = f.name, .data = data });
        }
    };
}

test "handover over HTTP: each planted fault answers its own code, and no shorter state stands in" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover (handover.platform)
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var h1: Pair = undefined;
    var h2: Pair = undefined;
    { // session A exports one state under each of two handovers
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        h1 = try make(a, n);
        h2 = try make(a, n);
        for ([_]Pair{ h1, h2 }) |h| {
            try std.testing.expectEqual(@as(u16, 200), (try chat(a, n, x_messages, h)).status);
            try std.testing.expectEqual(@as(u16, 200), (try call(a, n, "/v1/imprint/export", try body(a, x_messages, h))).status);
        }
    }
    { // a token that is not the bundle's: 403, and the id stays unknown here; a missing bundle: 404
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        const wrong: Pair = .{ .id = h2.id, .token = h1.token };
        const denied = try call(a, n, "/v1/imprint/import", try body(a, x_messages, wrong));
        try std.testing.expectEqual(@as(u16, 403), denied.status);
        try std.testing.expectEqualStrings("handover_denied", denied.code);
        try std.testing.expectEqualStrings("handover_not_found", (try chat(a, n, x_messages, wrong)).code);
        const missing: Pair = .{ .id = "0123456789abcdef0123456789abcdef", .token = h2.token };
        const gone = try call(a, n, "/v1/imprint/import", try body(a, x_messages, missing));
        try std.testing.expectEqual(@as(u16, 404), gone.status);
        try std.testing.expectEqualStrings("handover_not_found", gone.code);
    }
    { // a foreign build: 409 at import, and its next chat answers 409 handover_not_loaded, never a prefill
        const n = try Node.init(root, 8, true);
        defer n.deinit();
        const in = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h2));
        try std.testing.expectEqual(@as(u16, 409), in.status);
        try std.testing.expectEqualStrings("handover_foreign_build", in.code);
        const next = try chat(a, n, x_messages, h2);
        try std.testing.expectEqual(@as(u16, 409), next.status);
        try std.testing.expectEqualStrings("handover_not_loaded", next.code);
    }
    { // a restore that fails after a good import, while a shorter state of the same prompt sits in the shared cache
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        try std.testing.expectEqual(@as(i64, 0), (try chat(a, n, y_messages, null)).cached);
        const in = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h1));
        try std.testing.expectEqual(@as(u16, 200), in.status);
        n.target.refuse_restore_at = @intCast(in.loaded);
        const refused = try chat(a, n, x_messages, h1);
        try std.testing.expectEqual(@as(u16, 409), refused.status);
        try std.testing.expectEqualStrings("handover_not_loaded", refused.code);
        try std.testing.expectEqual(@as(i64, -1), refused.cached); // no reply at all, so no shorter resume either
        n.target.refuse_restore_at = null;
        try std.testing.expectEqualStrings("handover_not_loaded", (try chat(a, n, x_messages, h1)).code);
        try std.testing.expectEqualStrings("handover_not_loaded", (try chat(a, n, y_messages, h1)).code);
        const plain = try chat(a, n, x_messages, null); // the shared cache serves an ordinary request as before
        try std.testing.expectEqual(@as(u16, 200), plain.status);
        try std.testing.expect(plain.cached > 0);
    }
    { // a corrupt bundle: 422 at import, and the next chat in its handover answers 409, never a prefill
        try corrupt(a, &tmp, h2.id);
        const n = try Node.init(root, 7, true);
        defer n.deinit();
        try std.testing.expect((try chat(a, n, y_messages, null)).cached > 0); // the shorter state, read back from disk
        const in = try call(a, n, "/v1/imprint/import", try body(a, x_messages, h2));
        try std.testing.expectEqual(@as(u16, 422), in.status);
        try std.testing.expectEqualStrings("handover_corrupt", in.code);
        const next = try chat(a, n, x_messages, h2);
        try std.testing.expectEqual(@as(u16, 409), next.status);
        try std.testing.expectEqualStrings("handover_not_loaded", next.code);
        try std.testing.expectEqual(@as(i64, -1), next.cached);
    }
}

test "handover over HTTP: with --handover on and no handover named, replies and cached tokens equal the flag off" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover (handover.platform)
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var answers: [2][3]Answer = undefined;
    for ([_]bool{ false, true }, &answers) |on, *got| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const n = try Node.init(try tmp.dir.realPathFileAlloc(io, ".", a), 7, on);
        defer n.deinit();
        for ([_][]const u8{ y_messages, x_messages, x2_messages }, got) |m, *r| r.* = try chat(a, n, m, null);
    }
    for (answers[0], answers[1]) |off, on| {
        try std.testing.expectEqual(@as(u16, 200), on.status);
        try std.testing.expectEqual(off.cached, on.cached);
        try std.testing.expectEqualStrings(off.content, on.content);
    }
    try std.testing.expect(answers[1][1].cached > 0); // the shared cache resumed each later turn, flag on or off
}

test "handover over HTTP: DELETE with the id and token forgets the scope, and a second DELETE finds none" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover (handover.platform)
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const n = try Node.init(try tmp.dir.realPathFileAlloc(io, ".", a), 7, true);
    defer n.deinit();
    const pair = try make(a, n);
    const payload = try std.fmt.allocPrint(a, "{{\"id\":\"{s}\",\"token\":\"{s}\"}}", .{ pair.id, pair.token });
    const gone = try late.exchangeAs(n.srv, "DELETE", "/v1/imprint/handover", payload);
    defer gpa.free(gone.body);
    try std.testing.expectEqual(@as(u16, 200), gone.status);
    try std.testing.expect(std.mem.indexOf(u8, gone.body, "imprint.handover.deleted") != null);
    const again = try late.exchangeAs(n.srv, "DELETE", "/v1/imprint/handover", payload);
    defer gpa.free(again.body);
    try std.testing.expectEqual(@as(u16, 404), again.status);
    try std.testing.expect(std.mem.indexOf(u8, again.body, "handover_not_found") != null);
}
