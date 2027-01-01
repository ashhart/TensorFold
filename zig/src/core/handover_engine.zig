//! #2349 on the engine thread: open and drop a scope's store, export its state, import a checked bundle. Errors only.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = pc.rows;
const LaneHost = @import("lane_host.zig").LaneHost;
const Ask = @import("rows_ask.zig").Ask;
const bundle = @import("handover_bundle.zig");
const stores = @import("handover_stores.zig");

/// How long an export may take to write its state before it is refused.
const write_ns: i128 = 120 * std.time.ns_per_s;

fn optionsAt(disk: *const rows.Rows, root: []const u8) rows.Options {
    return .{ .root = root, .identity = disk.identity, .cap = std.math.maxInt(u64), .floor = 0, .daily = std.math.maxInt(u64), .lookahead = disk.keying.lookahead, .planned = disk.keying.planned, .grid = disk.grid, .sync_writes = true, .cadence = .{} };
}

pub fn answer(h: *LaneHost, a: *Ask) void {
    defer a.done.store(true, .release);
    if (run(h, a)) |_| a.failed = null else |e| a.failed = e;
}

fn run(h: *LaneHost, a: *Ask) !void {
    const shared = h.cache orelse return error.HandoverUnsupported;
    switch (a.op) {
        .scope_open => _ = try h.scoped.open(h.gpa, shared, a.scope),
        .scope_drop => {
            h.scoped.drop(h.gpa, shared, a.scope);
            if (shared.disk) |disk| if (a.id_hex.len > 0) deleteBundle(h, disk, a.id_hex);
        },
        .export_state => try exportState(h, shared, a),
        .import_state => try importState(h, shared, a),
        else => return error.HandoverUnsupported,
    }
}

/// The ask's reply spans keyed as the host's lookups key them: none on a backend that keeps no reply rows' bits.
fn spansOf(h: *const LaneHost, a: *const Ask) []const [2]u32 {
    return if (h.decoded_rows) a.spans else &.{};
}

/// Bundles sit beside the shared store, under its root: `<root>/handovers/<id>`.
pub fn bundlesRoot(gpa: std.mem.Allocator, disk: *const rows.Rows) ![]u8 {
    return std.fs.path.join(gpa, &.{ disk.root, "handovers" });
}

/// Longest state for the prompt, written to `<root>/handovers/.<id>.part` then sealed as `<root>/handovers/<id>`.
fn exportState(h: *LaneHost, shared: *pc.Store, a: *Ask) !void {
    const disk = shared.disk orelse return error.HandoverNoDisk;
    const slot = h.scoped.find(a.scope) orelse return error.HandoverNoState;
    const e = slot.store.find(a.prompt, a.starts, spansOf(h, a)) orelse return error.HandoverNoState;
    if (e.spliced) return error.HandoverNoState; // a KV-spliced state never goes to disk, as every other writer
    const root = try bundlesRoot(h.gpa, disk);
    defer h.gpa.free(root);
    const part = try bundle.partPath(h.gpa, root, a.id_hex);
    defer h.gpa.free(part);
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(h.io, part) catch {};
    errdefer cwd.deleteTree(h.io, part) catch {};
    try bundle.prepare(h.io, h.gpa, root, part); // owner-only before the writer puts a byte in it
    var store_name: [16]u8 = undefined;
    {
        const r = try rows.Rows.open(h.gpa, shared.family, optionsAt(disk, part));
        defer r.deinit();
        e.borrowers += 1; // the writer reads its saved state: no eviction while it does
        defer e.borrowers -= 1;
        rows.write.queued(r, e, a.starts);
        const deadline = rows.write.nowNs() + write_ns;
        while (rows.write.pending(r) and rows.write.nowNs() < deadline) _ = rows.write.step(r);
        _ = rows.write.drain(r, deadline);
        if (r.states.items.len != 1 or r.counts.failed != 0) return error.HandoverWrite;
        a.at = r.states.items[0].at;
        const base = std.fs.path.basename(r.dir);
        if (base.len != store_name.len) return error.HandoverWrite;
        @memcpy(&store_name, base);
    }
    a.identity = disk.identity;
    try bundle.seal(h.io, h.gpa, root, part, .{
        .id = a.id_hex,
        .token_sha256 = a.token_sha256,
        .identity = disk.identity,
        .store = &store_name,
        .model = a.model,
        .tokens = a.at,
        .created_ms = a.now_ms,
        .expires_ms = a.expires_ms,
        .files = &.{},
    });
}

/// Import a checked owner-only bundle into the scope's store, or mark the scope lost. Rows opens only the private copy.
fn importState(h: *LaneHost, shared: *pc.Store, a: *Ask) !void {
    const disk = shared.disk orelse return error.HandoverNoDisk;
    const root = try bundlesRoot(h.gpa, disk);
    defer h.gpa.free(root);
    const dir = try std.fs.path.join(h.gpa, &.{ root, a.id_hex });
    defer h.gpa.free(dir);
    const prior = h.scoped.find(a.scope);
    errdefer if (prior) |x| if (a.proven) {
        x.lost = true; // its own bundle failed: never this scope's shorter RAM as a fallback (a missing one restored nothing)
    };
    const checked = try bundle.verifyProven(h.io, h.gpa, dir, disk.identity, a.token_sha256, a.now_ms, &a.detail, &a.proven);
    defer checked.deinit();
    const r = rows.Rows.open(h.gpa, shared.family, optionsAt(disk, checked.copy)) catch return error.HandoverCorrupt;
    defer r.deinit();
    if (r.states.items.len != 1) return error.HandoverCorrupt;
    const st = r.states.items[0];
    if (st.at != checked.value.tokens) return error.HandoverCorrupt;
    if (!r.matches(&st, a.prompt, a.starts, spansOf(h, a))) return error.HandoverPromptDiffers;
    const slot = try h.scoped.open(h.gpa, shared, a.scope);
    errdefer {
        slot.lost = true;
        if (prior == null) h.scoped.drop(h.gpa, shared, a.scope); // a failed first import leaves no store holding slots
    }
    const s = slot.store;
    const bytes = r.blankBytes(st.at);
    if (bytes > s.budget) return error.HandoverNoRoom;
    while (!rows.read.ready(s, st.at, bytes)) {
        const i = s.victimBut(null, &.{}, 0) orelse return error.HandoverNoRoom;
        s.remove(i);
        s.counts.evicted += 1;
    }
    const e = try s.gpa.create(pc.Entry);
    e.* = .{ .tokens = &.{}, .at = st.at, .saved = undefined, .bytes = bytes, .born = @intCast(a.prompt.len), .used = s.clock, .last = &.{}, .shared = st.shared };
    var ok = false;
    defer if (!ok) {
        s.gpa.free(e.tokens);
        s.gpa.free(e.decode_spans);
        s.gpa.free(e.last);
        s.gpa.destroy(e);
    };
    e.tokens = try s.gpa.dupe(u32, st.tokens);
    e.decode_spans = try s.gpa.dupe(@TypeOf(st.spans[0]), st.spans);
    e.last = try s.gpa.dupe(u32, a.prompt);
    const used = try claim(h, root, a.id_hex); // single use: no other import can name the bundle once the state is live
    defer h.gpa.free(used);
    const cwd = std.Io.Dir.cwd();
    errdefer cwd.rename(used, cwd, dir, h.io) catch {}; // a failed install gives the bundle back, as before
    e.saved = rows.read.read(r, 0) catch return error.HandoverCorrupt;
    e.draftable = s.savedDraftable(e.saved);
    if (s.family.vtable.charged) |f| e.bytes = f(s.family.ptr, e.saved);
    @import("prompt_cache_index.zig").add(s, e) catch |err| {
        s.family.vtable.drop(s.family.ptr, e.saved);
        return err;
    };
    @import("prompt_cache_policy.zig").link(s, e);
    ok = true;
    s.held += e.bytes;
    slot.imported = true;
    slot.lost = false;
    a.at = st.at;
    cwd.deleteTree(h.io, used) catch {}; // a leftover has a name no import can ask for; the scope's drop retries it
}

/// Where a claimed bundle goes: `<root>/.<id>.used-<16 hex>`. Ids never start with a dot, so no import names it.
const used_mark = ".used-";

/// `<root>/<id>` moved out of reach before an import goes live: one rename wins; a failed one refuses the import.
fn claim(h: *LaneHost, root: []const u8, id_hex: []const u8) ![]u8 {
    var rnd: [8]u8 = undefined;
    h.io.random(&rnd);
    const name = try std.fmt.allocPrint(h.gpa, ".{s}{s}{s}", .{ id_hex, used_mark, &std.fmt.bytesToHex(rnd, .lower) });
    defer h.gpa.free(name);
    const used = try std.fs.path.join(h.gpa, &.{ root, name });
    errdefer h.gpa.free(used);
    const dir = try std.fs.path.join(h.gpa, &.{ root, id_hex });
    defer h.gpa.free(dir);
    const cwd = std.Io.Dir.cwd();
    cwd.rename(dir, cwd, used, h.io) catch |e| return switch (e) {
        error.FileNotFound => error.HandoverNotFound, // another import took it first
        else => error.HandoverClaim,
    };
    return used;
}

/// A dropped handover's bundle, if this engine wrote or holds it, and any claimed leftover of it.
fn deleteBundle(h: *LaneHost, disk: *const rows.Rows, id_hex: []const u8) void {
    if (!bundle.safeName(id_hex)) return;
    const root = bundlesRoot(h.gpa, disk) catch return;
    defer h.gpa.free(root);
    var d = std.Io.Dir.cwd().openDir(h.io, root, .{ .iterate = true, .follow_symlinks = false }) catch return;
    defer d.close(h.io);
    d.deleteTree(h.io, id_hex) catch {};
    const prefix = std.fmt.allocPrint(h.gpa, ".{s}{s}", .{ id_hex, used_mark }) catch return;
    defer h.gpa.free(prefix);
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| h.gpa.free(n);
        names.deinit(h.gpa);
    }
    var it = d.iterate();
    while (it.next(h.io) catch null) |entry| if (std.mem.startsWith(u8, entry.name, prefix)) {
        const n = h.gpa.dupe(u8, entry.name) catch break;
        names.append(h.gpa, n) catch {
            h.gpa.free(n);
            break;
        };
    };
    for (names.items) |n| d.deleteTree(h.io, n) catch {};
}
