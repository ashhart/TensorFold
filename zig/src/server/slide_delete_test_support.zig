//! Shared fake engine, server and wire helpers for folded deletion server tests.
const std = @import("std");
const api = @import("engine_api");
const slide_memory = @import("slide_memory.zig");
const recovery = @import("slide_graph_recovery.zig");
const graph = @import("slide_graph.zig");
const Server = @import("server.zig").Server;
const TestText = @import("stream_preflight_test.zig").TestText;
const t = std.testing;

/// An engine whose memory ops all succeed and find no conflict; it serves no generation.
pub const Script = struct {
    ops: u32 = 0,
    tags: [32]std.meta.Tag(api.MemoryOp) = undefined, // each op in order, the first 32
    unstaged_teach: u32 = 0,
    published_parent: ?u32 = null,
    replacement_count: usize = 0,
    published_replace_ids: [32]u32 = @splat(0),
    published_supersede: ?u32 = null,
    conflict_id: u32 = 0,
    gate_ids: [1024]u32 = @splat(0),
    gate_len: usize = 0,
    restored_for: u32 = 0,
    restored_ids: [64]u32 = @splat(0),
    restored_count: usize = 0,
    always_restore: bool = false,
    forget_error: ?[]const u8 = null,
    forget_error_parent: ?u32 = null,
    forget_published_error: ?[]const u8 = null,
    bank_sync_error: ?[]const u8 = null,
    inconsistent_kind: u8 = 0, // 1: count mismatch, 2: zero id, 3: duplicate id
    forget_ops: u32 = 0,
    forgotten: [128]u32 = @splat(0),
    forgotten_count: usize = 0,
    bank_ids: [128]u32 = @splat(0),
    bank_units: [128]u32 = @splat(0),
    bank_active: [128]u32 = @splat(0),
    bank_n: usize = 0,
    forgotten_probes: u32 = 0,
    fn wasForgotten(s: *@This(), id: u32) bool {
        for (s.forgotten[0..s.forgotten_count]) |f| if (f == id) return true;
        return false;
    }
    fn markForgotten(s: *@This(), id: u32) void {
        if (s.forgotten_count < s.forgotten.len) {
            s.forgotten[s.forgotten_count] = id;
            s.forgotten_count += 1;
        }
    }
    pub fn bankIndex(s: *@This(), id: u32) ?usize {
        for (s.bank_ids[0..s.bank_n], 0..) |bid, i| if (bid == id) return i;
        return null;
    }
    pub fn bankAdd(s: *@This(), id: u32, units: u32, active: u32) void {
        if (s.bankIndex(id)) |i| {
            s.bank_units[i] = units;
            s.bank_active[i] = active;
            return;
        }
        if (s.bank_n >= s.bank_ids.len) return;
        s.bank_ids[s.bank_n] = id;
        s.bank_units[s.bank_n] = units;
        s.bank_active[s.bank_n] = active;
        s.bank_n += 1;
    }
    pub fn bankRemove(s: *@This(), id: u32) void {
        const i = s.bankIndex(id) orelse return;
        const last = s.bank_n - 1;
        s.bank_ids[i] = s.bank_ids[last];
        s.bank_units[i] = s.bank_units[last];
        s.bank_active[i] = s.bank_active[last];
        s.bank_n -= 1;
    }
    fn bankForget(s: *@This(), parent: u32, restored: []const u32) void {
        s.bankRemove(parent);
        for (restored) |rid| if (s.bankIndex(rid)) |i| {
            s.bank_active[i] = s.bank_units[i];
        };
    }
    pub fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined, .memory_op = op } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn op(ctx: *anyopaque, o: *const api.MemoryOp) api.MemoryResult {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        if (s.ops < s.tags.len) s.tags[s.ops] = std.meta.activeTag(o.*);
        if (o.* == .teach_chunk and !o.teach_chunk.staged) s.unstaged_teach += 1;
        if (o.* == .teach_chunk and o.teach_chunk.is_small_fact) {
            s.gate_len = o.teach_chunk.gate_ids.len;
            @memcpy(s.gate_ids[0..s.gate_len], o.teach_chunk.gate_ids);
        }
        if (o.* == .publish_parent) {
            s.published_parent = o.publish_parent.parent_id;
            s.replacement_count = o.publish_parent.replace_ids.len;
            @memcpy(s.published_replace_ids[0..s.replacement_count], o.publish_parent.replace_ids);
            s.published_supersede = o.publish_parent.superseded_id;
        }
        s.ops += 1;
        if (o.* == .sync_bank_dir) return .{ .err = s.bank_sync_error };
        if (o.* == .parent_active) {
            s.forgotten_probes += 1;
            const pid = o.parent_active;
            const idx = s.bankIndex(pid);
            return .{
                .parent_units = if (idx) |i| s.bank_units[i] else 0,
                .parent_active_units = if (idx) |i| s.bank_active[i] else 0,
            };
        }
        if (o.* == .forget_parent_detailed) {
            s.forget_ops += 1;
            const x = o.forget_parent_detailed;
            const d = x.detail;
            d.err = null;
            d.removed = 0;
            d.restored_total = 0;
            d.published = false;
            d.ids.clearRetainingCapacity();
            if (s.forget_error) |msg| {
                if (s.forget_error_parent == null or s.forget_error_parent.? == x.parent_id) {
                    d.err = msg;
                    return .{ .err = msg };
                }
            }
            const is_target = x.parent_id == s.restored_for;
            var live = !s.wasForgotten(x.parent_id);
            if (is_target) for (s.restored_ids[0..s.restored_count]) |rid| {
                if (s.wasForgotten(rid)) live = false;
            };
            const revive = is_target and (s.always_restore or live);
            if (revive) {
                for (s.restored_ids[0..s.restored_count]) |rid| {
                    d.ids.append(d.gpa, rid) catch {
                        d.err = "OutOfMemory";
                        d.ids.clearRetainingCapacity();
                        return .{ .err = d.err };
                    };
                }
                d.restored_total = @intCast(d.ids.items.len);
            }
            switch (s.inconsistent_kind) {
                1 => d.restored_total += 1,
                2 => if (d.ids.items.len > 0) {
                    d.ids.items[0] = 0;
                },
                3 => if (d.ids.items.len > 0) {
                    d.ids.append(d.gpa, d.ids.items[0]) catch return .{ .err = "OutOfMemory" };
                    d.restored_total = @intCast(d.ids.items.len);
                },
                else => {},
            }
            d.removed = 1;
            if (x.before_commit) |h| h.persist(h.ctx, x.parent_id, d.ids.items) catch |e| {
                d.err = @errorName(e);
                d.ids.clearRetainingCapacity();
                d.restored_total = 0;
                return .{ .err = d.err };
            };
            s.markForgotten(x.parent_id);
            s.bankForget(x.parent_id, d.ids.items);
            if (s.forget_published_error) |msg| {
                d.published = true;
                d.err = msg;
                return .{ .err = msg, .units = 1, .affected = 1 };
            }
            d.published = true;
            return .{ .units = 1, .affected = 1 };
        }
        if (o.* == .forget_parent) {
            s.forget_ops += 1;
            if (s.forget_error) |msg| return .{ .err = msg };
            s.markForgotten(o.forget_parent);
            return .{ .units = 1, .affected = 1 };
        }
        if (o.* == .find_conflicts and s.conflict_id != 0) return .{
            .conflict_ids = .{ s.conflict_id, 0, 0, 0 },
            .conflict_count = 1,
        };
        return .{ .units = 1, .affected = 1 };
    }
};

pub const Capture = struct {
    bytes: std.ArrayList(u8) = .empty,
    pub fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        c.bytes.appendSlice(t.allocator, bytes) catch return error.Closed;
    }
};

pub fn foldedServer(script: *Script, text: *TestText) !*Server {
    return foldedAt(script, text, null);
}

pub fn foldedAt(script: *Script, text: *TestText, path: ?[]const u8) !*Server {
    const srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .slide_graph = path,
    }, null);
    srv.info.folded_memory = true;
    return srv;
}

pub const Conn = @import("http_conn.zig").Conn;
pub const Header = @import("http_conn.zig").Header;

pub const Wire = struct {
    capture: Capture = .{},
    pub fn conn(w: *@This(), a: std.mem.Allocator, method: []const u8, path: []const u8, body: []const u8) !Conn {
        var headers: []Header = &.{};
        if (body.len > 0) {
            const hs = try a.alloc(Header, 1);
            hs[0] = .{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) };
            headers = hs;
        }
        return .{ .fd = -1, .peer = "127.0.0.1", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .method = method, .path = path, .version = "HTTP/1.1", .headers = headers, .write_hooks = .{ .ctx = &w.capture, .write = Capture.write } };
    }
    pub fn deinit(w: *@This()) void {
        w.capture.bytes.deinit(t.allocator);
    }
};

pub fn learn(srv: *Server, script: *Script, text: []const u8, opts: slide_memory.LearnOpts) !u32 {
    _ = script;
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_SLIDE_FAST_CUES", "1", 1));
    defer _ = env.unsetenv("TF_SLIDE_FAST_CUES");
    return slide_memory.learnBackground(srv, text, "chat", opts) orelse error.TestUnexpectedResult;
}

pub const Pair = struct { old: u32, new: u32 };

pub fn supersede(srv: *Server, script: *Script, old_text: []const u8, new_text: []const u8) !Pair {
    const old = try learn(srv, script, old_text, .{});
    script.conflict_id = old;
    const new = try learn(srv, script, new_text, .{ .is_update = true });
    script.conflict_id = 0;
    if (script.published_supersede != old) return error.TestUnexpectedResult;
    return .{ .old = old, .new = new };
}

pub const Bench = struct {
    script: Script = .{},
    text: TestText = .{},
    srv: *Server = undefined,
    arena: std.heap.ArenaAllocator = undefined,
    wire: Wire = .{},
    pub fn start(b: *Bench, path: ?[]const u8) !void {
        b.script = .{};
        b.text = .{};
        b.wire = .{};
        b.arena = std.heap.ArenaAllocator.init(t.allocator);
        b.srv = try foldedAt(&b.script, &b.text, path);
    }
    pub fn stop(b: *Bench) void {
        b.wire.deinit();
        b.srv.deinit();
        b.arena.deinit();
    }
    pub fn a(b: *Bench) std.mem.Allocator {
        return b.arena.allocator();
    }
    pub fn delete(b: *Bench, id: u32, reason: []const u8) !void {
        var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/fact", "");
        slide_memory.forgetOne(b.srv, &c, b.a(), id, reason);
    }
    pub fn deleteMany(b: *Bench, ids: []const u32, reason: []const u8) !void {
        var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/facts", "");
        slide_memory.forgetMany(b.srv, &c, b.a(), ids, reason);
    }
    pub fn routeDeleteMany(b: *Bench, body: []const u8) !void {
        var c = try b.wire.conn(b.a(), "DELETE", "/v1/slide/facts", body);
        @import("slide_forget_many.zig").route(b.srv, &c, b.a());
    }
    pub fn pin(b: *Bench, id: u32, pinned: bool) ![]const u8 {
        b.wire.capture.bytes.clearRetainingCapacity();
        const url = try std.fmt.allocPrint(b.a(), "/v1/slide/facts/{d}/pin", .{id});
        var c = try b.wire.conn(b.a(), "POST", url, if (pinned) "{\"pinned\":true}" else "{\"pinned\":false}");
        @import("slide_pin.zig").route(b.srv, &c, b.a(), url);
        return b.wire.capture.bytes.items;
    }
};

/// The SSE block for a forgot event about `id`, if one was written.
pub fn forgotEvent(b: *Bench, id: u32) ?[]const u8 {
    const bytes = b.wire.capture.bytes.items;
    const needle = "event: forgot\ndata: ";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, bytes, pos, needle)) |start| {
        const data_start = start + needle.len;
        const end = std.mem.indexOfPos(u8, bytes, data_start, "\n\n") orelse bytes.len;
        const block = bytes[start..end];
        var id_buf: [32]u8 = undefined;
        const idpat = std.fmt.bufPrint(&id_buf, "\"id\": {d},", .{id}) catch return null;
        if (std.mem.indexOf(u8, block, idpat) != null) return block;
        pos = data_start;
    }
    return null;
}

pub fn requireForgot(b: *Bench, id: u32) ![]const u8 {
    return forgotEvent(b, id) orelse error.TestUnexpectedResult;
}

pub const UnavailableCase = struct { path: []const u8, old: u32, new: u32, victim: u32, pending: []const u8, valid_graph: []const u8 };
pub fn appendPending(a: std.mem.Allocator, path: []const u8, srv: *Server, p: Pair) !void {
    const facts = try srv.slide.snapshot(a);
    try recovery.append(a, t.io, path, .{ .target = p.new, .target_fp = recovery.fingerprintFor(facts, p.new), .target_state = .learned, .restored = try a.dupe(recovery.RestoredRef, &.{.{ .id = p.old, .fp = recovery.fingerprintFor(facts, p.old) }}), .reason = "pending setup" });
}
pub fn unavailableCase(tmp: *t.TmpDir, a: std.mem.Allocator) !UnavailableCase {
    const path = try tempGraphPath(tmp);
    var p: Pair = undefined;
    var victim: u32 = 0;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "Old unavailable code ORBIT-417.", "New unavailable code ORBIT-418.");
        victim = learned(b.srv, "Unrelated unavailable fact ORBIT-419.");
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.script.bankAdd(p.old, 1, 0);
        b.script.bankAdd(p.new, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "first");
    }
    return .{ .path = path, .old = p.old, .new = p.new, .victim = victim, .pending = try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", a, .limited(recovery.max_bytes)), .valid_graph = try tmp.dir.readFileAlloc(t.io, "graph.json", a, .limited(1 << 20)) };
}
pub fn expectBlockedRetry(tmp: *t.TmpDir, a: std.mem.Allocator, b: *Bench, c: UnavailableCase, id: u32, mode: []const u8) !void {
    const graph_bytes = if (std.mem.eql(u8, mode, "usage_invalid")) "{bad" else c.valid_graph;
    const probes = b.script.forgotten_probes;
    const ops = b.script.forget_ops;
    b.wire.capture.bytes.clearRetainingCapacity();
    try b.delete(id, "unavailable retry");
    const ev = try requireForgot(b, id);
    try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": false") != null and std.mem.indexOf(u8, ev, mode) != null);
    try t.expectEqual(probes, b.script.forgotten_probes);
    try t.expectEqual(ops, b.script.forget_ops);
    try t.expectEqualStrings(c.pending, try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", a, .limited(recovery.max_bytes)));
    try t.expectEqualStrings(graph_bytes, try tmp.dir.readFileAlloc(t.io, "graph.json", a, .limited(1 << 20)));
    const oi = b.script.bankIndex(c.old).?;
    const vi = b.script.bankIndex(c.victim).?;
    try t.expectEqual(@as(u32, 1), b.script.bank_units[oi]);
    try t.expectEqual(@as(u32, 0), b.script.bank_active[oi]);
    try t.expect(b.script.bankIndex(c.new) == null);
    try t.expectEqual(@as(u32, 1), b.script.bank_units[vi]);
    try t.expectEqual(@as(u32, 1), b.script.bank_active[vi]);
}

/// A fresh temp directory's graph.json path; caller frees the returned bytes.
pub fn tempGraphPath(tmp: *t.TmpDir) ![]u8 {
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    return std.fs.path.join(t.allocator, &.{ dir, "graph.json" });
}

pub fn learned(srv: *Server, text: []const u8) u32 {
    const id = srv.slide.add(text, "chat", 1);
    srv.slide.mark(id, .learned);
    return id;
}

/// Rewrites the active pending record with an escaped reason whose serialized bytes fill exactly 16 MiB.
fn exactPending(tmp: *t.TmpDir, a: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const list = try recovery.load(a, io, path);
    var rec = list.items[0];
    rec.reason = "";
    try recovery.store(a, io, path, &.{rec});
    const side = try recovery.pathFor(a, path);
    const base: usize = @intCast((try std.Io.Dir.cwd().statFile(io, side, .{})).size);
    const len = recovery.max_bytes - base - 1;
    const reason = try a.alloc(u8, len);
    @memset(reason, 'x');
    reason[len - 1] = '"';
    rec.reason = reason;
    try recovery.store(a, io, path, &.{rec});
    const bytes = try tmp.dir.readFileAlloc(io, "graph.json.restore-pending", a, .limited(recovery.max_bytes + 1));
    if (bytes.len != recovery.max_bytes) return error.TestUnexpectedResult;
    try tmp.dir.writeFile(io, .{ .sub_path = "graph.json.restore-pending", .data = bytes });
    return bytes;
}

test "folded delete: exact 16 MiB pending recovers directly after reopening and failed rename" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var p: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "Old exact code ORBIT-417.", "New exact code ORBIT-418.");
        b.script.bankAdd(p.old, 1, 0);
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.script.bankAdd(p.new, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "first");
    }
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const exact = try exactPending(&tmp, a, t.io, path);
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        b.script.bankAdd(p.old, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "during fault");
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
        const after = try tmp.dir.readFileAlloc(t.io, "graph.json.restore-pending", a, .limited(recovery.max_bytes + 1));
        try t.expectEqualStrings(exact, after);
        b.srv.slide.fault = .none;
        b.wire.capture.bytes.clearRetainingCapacity();
        try b.delete(p.new, "direct retry");
        const ev = try requireForgot(&b, p.new);
        try t.expect(std.mem.indexOf(u8, ev, "\"deleted\": false") == null);
        try t.expect(std.mem.indexOf(u8, ev, "completed pending graph recovery") != null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        try t.expect(!b.srv.slide.find(p.new).?.pinned);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
    try t.expect(!g.find(p.new).?.pinned);
    try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
}

test "folded delete: exact 16 MiB pending settles on unrelated recovery after reopening" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var p: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "Old unrelated code ORBIT-417.", "New unrelated code ORBIT-418.");
        b.script.bankAdd(p.old, 1, 0);
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.script.bankAdd(p.new, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "first");
    }
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    _ = try exactPending(&tmp, a, t.io, path);
    var victim_id: u32 = 0;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        b.script.bankAdd(p.old, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "during fault");
        b.srv.slide.fault = .none;
        const victim = learned(b.srv, "unrelated delete triggers recovery");
        victim_id = victim;
        b.script.bankAdd(victim, 1, 1);
        b.wire.capture.bytes.clearRetainingCapacity();
        try b.delete(victim, "cleanup");
        const ev_victim = try requireForgot(&b, victim);
        try t.expect(std.mem.indexOf(u8, ev_victim, "\"deleted\": true") != null);
        const ev_new = forgotEvent(&b, p.new);
        try t.expect(ev_new == null or std.mem.indexOf(u8, ev_new.?, "\"deleted\": true") != null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(victim).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
    try t.expectEqual(graph.State.learned, g.find(p.old).?.state);
    try t.expectEqual(graph.State.deleted, g.find(victim_id).?.state);
}

test "folded delete: pending pins are refused, recovery rolls back and clears accepted pins" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var p: Pair = undefined;
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        p = try supersede(b.srv, &b.script, "Old pin code ORBIT-417.", "New pin code ORBIT-418.");
        b.script.bankAdd(p.old, 1, 0);
        b.script.restored_for = p.new;
        b.script.restored_ids[0] = p.old;
        b.script.restored_count = 1;
        b.script.bankAdd(p.new, 1, 1);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "first");
    }
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        b.script.bankAdd(p.old, 1, 1);
        const refused = try b.pin(p.new, true);
        try t.expect(std.mem.indexOf(u8, refused, "409") != null);
        try t.expect(std.mem.indexOf(u8, refused, "pending deletion") != null);
        try t.expect(!b.srv.slide.find(p.new).?.pinned);
        const live = learned(b.srv, "valid live pin control");
        const on = try b.pin(live, true);
        try t.expect(std.mem.indexOf(u8, on, "200 OK") != null);
        try t.expect(b.srv.slide.find(live).?.pinned);
        const off = try b.pin(live, false);
        try t.expect(std.mem.indexOf(u8, off, "200 OK") != null);
        try t.expect(!b.srv.slide.find(live).?.pinned);
        try b.srv.slide.pin(p.new, true); // simulate a legacy pin persisted during pending recovery
        try t.expect(b.srv.slide.find(p.new).?.pinned);
        b.srv.slide.fault = .rename;
        try b.delete(p.new, "fault rollback");
        const failed = try requireForgot(&b, p.new);
        try t.expect(std.mem.indexOf(u8, failed, "\"deleted\": false") != null);
        try t.expect(std.mem.indexOf(u8, failed, "fact is pinned") != null);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.new).?.state);
        try t.expect(b.srv.slide.find(p.new).?.pinned);
        try tmp.dir.access(t.io, "graph.json.restore-pending", .{});
        b.srv.slide.fault = .none;
        b.wire.capture.bytes.clearRetainingCapacity();
        try b.delete(p.new, "direct retry");
        const ok = try requireForgot(&b, p.new);
        try t.expect(std.mem.indexOf(u8, ok, "\"deleted\": true") != null);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(p.new).?.state);
        try t.expect(!b.srv.slide.find(p.new).?.pinned);
        try t.expectEqual(graph.State.learned, b.srv.slide.find(p.old).?.state);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "graph.json.restore-pending", .{}));
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expectEqual(graph.State.deleted, g.find(p.new).?.state);
    try t.expect(!g.find(p.new).?.pinned);
}

test "folded delete: legacy pinned tombstones unpin narrowly with rollback and live pins still work" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tempGraphPath(&tmp);
    defer t.allocator.free(path);
    var legacy: u32 = 0;
    {
        var g = graph.Graph.init(t.allocator, t.io, path);
        defer g.deinit();
        legacy = g.add("Legacy pinned tombstone ORBIT-419.", "chat", 77);
        g.mark(legacy, .learned);
        try g.pin(legacy, true);
        const f = g.find(legacy).?;
        f.state = .deleted;
        f.deleted = 88;
        f.pinned = true;
        try g.persist();
    }
    {
        var b: Bench = .{};
        try b.start(path);
        defer b.stop();
        b.srv.slide.fault = .rename;
        const fail = try b.pin(legacy, false);
        try t.expect(std.mem.indexOf(u8, fail, "500") != null);
        try t.expect(b.srv.slide.find(legacy).?.pinned);
        b.srv.slide.fault = .none;
        const repair = try b.pin(legacy, false);
        try t.expect(std.mem.indexOf(u8, repair, "200 OK") != null);
        try t.expect(!b.srv.slide.find(legacy).?.pinned);
        try t.expectEqual(graph.State.deleted, b.srv.slide.find(legacy).?.state);
        const again = try b.pin(legacy, false);
        try t.expect(std.mem.indexOf(u8, again, "409") != null);
        const pin_deleted = try b.pin(legacy, true);
        try t.expect(std.mem.indexOf(u8, pin_deleted, "409") != null);
        try t.expect(!b.srv.slide.find(legacy).?.pinned);
        const live = learned(b.srv, "live fact after tombstone repair");
        try t.expect(std.mem.indexOf(u8, try b.pin(live, true), "200 OK") != null);
        try t.expect(b.srv.slide.find(live).?.pinned);
        try t.expect(std.mem.indexOf(u8, try b.pin(live, false), "200 OK") != null);
        try t.expect(!b.srv.slide.find(live).?.pinned);
    }
    var g = graph.Graph.init(t.allocator, t.io, path);
    defer g.deinit();
    try t.expect(!g.find(legacy).?.pinned);
    try t.expectEqual(graph.State.deleted, g.find(legacy).?.state);
}
