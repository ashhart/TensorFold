//! #2349, Ash's planted fault: a handed-over state that passes its file check but fails to read, beside shorter states.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const scope_test = @import("lane_host_scope_test.zig");
const a = std.testing.allocator;
const io = std.testing.io;
const run = scope_test.run;

const id = "00112233445566778899aabbccddeeff";
const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";

/// A payload byte of the bundle's block flipped and its sha256 sealed again: the file check passes, the read fails.
fn corruptAndReseal(base: []const u8) !void {
    const dir_path = try std.fs.path.join(a, &.{ base, "handovers", id });
    defer a.free(dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    const store_name = while (try it.next(io)) |e| {
        if (e.kind == .directory) break try a.dupe(u8, e.name);
    } else return error.NoStore;
    defer a.free(store_name);
    var store = try dir.openDir(io, store_name, .{ .iterate = true });
    defer store.close(io);
    var files = store.iterate();
    const block = while (try files.next(io)) |e| {
        if (std.mem.endsWith(u8, e.name, ".blk")) break try a.dupe(u8, e.name);
    } else return error.NoBlock;
    defer a.free(block);
    const bytes = try store.readFileAlloc(io, block, a, .limited(1 << 20));
    defer a.free(bytes);
    var before: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &before, .{});
    bytes[0] ^= 0x01; // the payload's first byte: the trailer, its sizes and its name still read whole
    var after: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &after, .{});
    try store.writeFile(io, .{ .sub_path = block, .data = bytes });
    const manifest = try dir.readFileAlloc(io, "manifest.json", a, .limited(1 << 20));
    defer a.free(manifest);
    const old_hex = std.fmt.bytesToHex(before, .lower);
    const new_hex = std.fmt.bytesToHex(after, .lower);
    const sealed = try std.mem.replaceOwned(u8, a, manifest, &old_hex, &new_hex);
    defer a.free(sealed);
    try std.testing.expect(!std.mem.eql(u8, manifest, sealed));
    try dir.writeFile(io, .{ .sub_path = "manifest.json", .data = sealed });
}

fn ask(host: *api.LaneHost, x: *api.ImprintAsk) !void {
    try std.testing.expect(host.engine().imprintAsk(x));
    try std.testing.expect(x.wait(io, 60_000));
}

/// One serving process over the disk root: its fake target, a shared store with its disk tier, and handover scope 7.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    snaps: scope_test.Snaps,
    disk: *pc.rows.Rows,
    store: pc.Store,
    host: api.LaneHost,
    scope7: *@import("handover_stores.zig").Slot,

    fn init(r: *Rig, base: []const u8) !void {
        r.cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = a };
        r.clock = .{};
        r.core = lanes.Engine.init(a, &r.cfg, r.target.backend(), r.clock.clock());
        r.snaps = .{ .f = &r.target };
        r.disk = try pc.rows.Rows.open(a, r.snaps.family(), .{ .root = base, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
        r.store = pc.Store.init(a, r.snaps.family(), .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
        r.store.most = 16;
        r.store.disk = r.disk;
        r.host = api.LaneHost.init(a, io, &r.core, .{ .lanes = 1 });
        r.host.cache = &r.store;
        r.scope7 = try r.host.scoped.open(a, &r.store, 7); // before the engine thread runs: scopes are its state
        try r.host.start();
    }

    fn deinit(r: *Rig) void {
        r.host.stop();
        r.store.deinit();
        r.disk.deinit();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
    }
};

test "a handed-over state that passes its file check but fails to read answers handover_corrupt; no shorter state stands in" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var long: [300]u32 = undefined; // past one 256-row block, so the handed-over state's rows sit in a block file
    for (&long, 0..) |*t, i| t.* = @intCast(1 + i % 89);
    const short = long[0..100];
    const plain_short: api.Request = .{ .prompt = short, .max_tokens = 2, .history_len = 90 };
    const plain_long: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 290 };
    const short_req: api.Request = .{ .prompt = short, .max_tokens = 2, .history_len = 90, .scope = 7 };
    const long_req: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 290, .scope = 7 };

    // session A keeps the longer state in its scope and exports it through the store's own writer
    var first: Rig = undefined;
    try first.init(base);
    try std.testing.expectEqual(api.Reason.length, (try run(&first.host, 1, &long_req)).reason);
    var long_at: u32 = 0;
    for (first.scope7.store.entries.items) |e| long_at = @max(long_at, e.at);
    try std.testing.expect(long_at > 256);
    var out: api.ImprintAsk = .{ .op = .export_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .model = "t", .prompt = &long, .now_ms = 1, .expires_ms = 1000 };
    try ask(&first.host, &out);
    try std.testing.expectEqual(@as(?anyerror, null), out.failed);
    try std.testing.expectEqual(long_at, out.at);
    first.deinit();
    try corruptAndReseal(base);

    // session B, a new process over the same disk, holds only shorter states of the same prompt: shared and scoped
    var second: Rig = undefined;
    try second.init(base);
    defer second.deinit();
    const host = &second.host;
    try std.testing.expectEqual(api.Reason.length, (try run(host, 2, &plain_short)).reason);
    try std.testing.expectEqual(api.Reason.length, (try run(host, 3, &short_req)).reason);
    try std.testing.expectEqual(@as(usize, 1), second.scope7.store.entries.items.len);
    const short_at = second.scope7.store.entries.items[0].at;
    try std.testing.expect(short_at > 0 and short_at <= short.len);

    var in: api.ImprintAsk = .{ .op = .import_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .prompt = &long, .now_ms = 5 };
    try ask(host, &in);
    try std.testing.expectEqual(@as(?anyerror, error.HandoverCorrupt), in.failed); // 422 handover_corrupt at the route
    try std.testing.expect(in.proven); // the token matched: the route keeps the id, so the next chat answers 409
    try std.testing.expectEqualStrings("", std.mem.sliceTo(&in.detail, 0)); // every file passed its check: the read failed
    try std.testing.expect(second.scope7.lost);
    try std.testing.expectEqual(@as(usize, 1), second.scope7.store.entries.items.len); // the shorter state is still in RAM

    // the next requests in the scope fail as handover_not_loaded (409): nothing resumed, nothing sent, nothing kept
    const shared_before = second.store.entries.items.len;
    const refused = try run(host, 4, &long_req);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expect(std.mem.startsWith(u8, refused.message(), "handover_not_loaded"));
    try std.testing.expectEqual(@as(usize, 0), refused.cached); // never short_at
    try std.testing.expectEqual(@as(usize, 0), refused.sent);
    const shorter = try run(host, 5, &short_req); // even the very prompt the shorter state was kept for
    try std.testing.expectEqual(api.Reason.failed, shorter.reason);
    try std.testing.expectEqual(@as(usize, 0), shorter.cached);
    try std.testing.expectEqual(shared_before, second.store.entries.items.len);

    // an ordinary request still resumes the shared cache's shorter state: the shared path, #2694's, is untouched
    const plain = try run(host, 6, &plain_long);
    try std.testing.expectEqual(api.Reason.length, plain.reason);
    try std.testing.expect(plain.cached > 0 and plain.cached <= short.len);
    try std.testing.expect(plain.sent > 0);
}
