//! Flash Next's kept states on disk (--learn-conversations): their image, copies out and in, and their identity.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fx = tf.flashnext_engine;
const snap = tf.flashnext_snapshot;
const learned = tf.flashnext_learned;
const rows = api.prompt_cache.rows;
const Allocator = std.mem.Allocator;

/// The prompt cache's kept state: the snapshot and its name on both Macs of a pair (key 0: read back from disk).
pub const Kept = struct { st: *snap.State, key: u64 };

/// Engine.imprint for host type H: an ask queued for its engine thread, answered between requests.
pub fn ask(comptime H: type) *const fn (*anyopaque, *api.ImprintAsk) bool {
    return &struct {
        fn queue(ctx: *anyopaque, a: *api.ImprintAsk) bool {
            const h: *H = @ptrCast(@alignCast(ctx));
            h.lock();
            defer h.unlock();
            if (h.closing or (a.op == .flush and h.cache == null) or !h.disk.push(h.gpa, a)) return false; // no store: 501
            h.wake.signal(h.io);
            return true;
        }
    }.queue;
}

/// Answer asks, then stage one image or advance a synchronous write after the quiet; false when neither ran.
pub fn idleStep(h: anytype) bool {
    h.lock();
    const asks = h.disk.take(h.gpa);
    var flushes = h.disk.takeFlushes(); // between requests: none is in flight
    const store = if (h.cache) |*c| c else null;
    const write = if (store) |c| c.disk != null and rows.write.ready(c.disk.?) and h.queued.items.len == 0 and !h.closing and h.disk.quiet(h.served, h.now()) else false;
    h.unlock();
    defer h.gpa.free(asks);
    defer flushes.deinit(h.gpa);
    for (asks) |a| a.answer(store, .{ .starts = false, .spans = false }); // its lookups pass neither
    for (flushes.items) |a| a.answer(store, .{});
    if (flushes.items.len > 0) if (store) |s| { // a reply's end publishes these; with none to come, the flush does
        h.lock();
        h.cache_status = api.prompt_cache.status.PromptCache(s);
        h.disk_status = api.prompt_cache.status.Disk(s);
        h.unlock();
    };
    if (write) _ = rows.write.step(store.?.disk.?);
    return write or asks.len > 0 or flushes.items.len > 0;
}

/// Whether the idle loop has work: asks, or kept states waiting for disk (under the lock).
pub fn idleWork(h: anytype) bool {
    const store = if (h.cache) |*c| c else return h.disk.waiting();
    return h.disk.waiting() or (store.disk != null and rows.write.ready(store.disk.?));
}

/// The store's view of a kept state: the n-gram history at it (16 bytes), then its buffer as snapshot.zig lays it out.
pub fn image(comptime H: type) rows.Image {
    return .{ .parts = Parts(H).parts, .gather = gather, .blank = Blank(H).blank, .scatter = scatter };
}

/// The same image for a shared session's kept state, the bare snapshot (Backend.snapSave); B holds `e` and `gpa`.
pub fn stateImage(comptime B: type) rows.Image {
    return .{ .parts = PartsState(B).parts, .gather = gatherState, .blank = BlankState(B).blank, .scatter = scatterState };
}

const hist = 16;

fn appendParts(sh: snap.ShapeLayout, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    try out.append(a, .{ .bytes = hist });
    try out.append(a, .{ .bytes = sh.deltanet });
    for (0..sh.layers) |_| {
        for (0..4) |_| try out.append(a, .{ .bytes = @as(u64, at) * sh.key_row, .row = @intCast(sh.key_row) });
        try out.append(a, .{ .bytes = @as(u64, at) * sh.raw_row, .row = @intCast(sh.raw_row) });
    }
    try out.append(a, .{ .bytes = sh.tail });
}

fn Parts(comptime H: type) type {
    return struct {
        fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
            const h: *H = @ptrCast(@alignCast(ptr));
            try appendParts(snap.shapeFor(h.eng.r.shape, h.eng.m.has_mtp), at, out, a);
        }
    };
}

fn PartsState(comptime B: type) type {
    return struct {
        fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
            const b: *B = @ptrCast(@alignCast(ptr));
            try appendParts(snap.shapeFor(b.e.r.shape, b.e.m.has_mtp), at, out, a);
        }
    };
}

fn gather(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    const k: *const Kept = @ptrCast(@alignCast(saved));
    copyOut(k.st, ranges, out);
}

fn gatherState(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    copyOut(@ptrCast(@alignCast(saved)), ranges, out);
}

fn copyOut(st: *const snap.State, ranges: []const rows.image.Range, out: []u8) void {
    const buf = st.buf.contents();
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        if (g.off < hist) @memcpy(out[o..][0..len], std.mem.asBytes(&st.hist)[@intCast(g.off)..][0..len]) else @memcpy(out[o..][0..len], buf[@intCast(g.off - hist)..][0..len]);
        o += len;
    }
}

fn Blank(comptime H: type) type {
    return struct {
        /// A pool buffer for `at` tokens (as a learned state's read takes one), filled by `scatter`.
        fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
            const h: *H = @ptrCast(@alignCast(ptr));
            const k = try h.gpa.create(Kept);
            errdefer h.gpa.destroy(k);
            k.* = .{ .st = try snap.blank(h.eng, h.gpa, at), .key = 0 };
            return k;
        }
    };
}

fn BlankState(comptime B: type) type {
    return struct {
        /// A pool buffer for `at` tokens, filled by `scatterState`, kept bare as Backend.snapSave keeps its states.
        fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
            const b: *B = @ptrCast(@alignCast(ptr));
            return try snap.blank(b.e, b.gpa, at);
        }
    };
}

fn scatter(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const k: *Kept = @ptrCast(@alignCast(saved));
    copyIn(k.st, ranges, in);
}

fn scatterState(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    copyIn(@ptrCast(@alignCast(saved)), ranges, in);
}

fn copyIn(st: *snap.State, ranges: []const rows.image.Range, in: []const u8) void {
    const buf = st.buf.contents();
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        if (g.off < hist) @memcpy(std.mem.asBytes(&st.hist)[@intCast(g.off)..][0..len], in[o..][0..len]) else @memcpy(buf[@intCast(g.off - hist)..][0..len], in[o..][0..len]);
        o += len;
    }
}

/// What learned and disk states read under: checkpoint, kernel sources, modes, the probe's bits, the OS build and chip.
pub fn identity(gpa: Allocator, io: std.Io, dir: []const u8, eng: *fx.Engine) !?struct { id: u64, rate: f64 } {
    var h = std.hash.Wyhash.init(0x6678);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const probe = try learned.probe(eng, gpa);
    const ns = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    const modes = [_]u64{ @intFromBool(eng.r.xnew), @intFromBool(eng.r.hc_up), @intFromBool(eng.r.device.tensorUnits()) };
    for ([_]u64{ eng.identity_hash, learned.sourceHash(), modes[0], modes[1], modes[2], probe }) |x| h.update(std.mem.asBytes(&x));
    const variants = @import("variant_identity.zig");
    try variants.hash(&h, gpa, eng.r.variants);
    const precision = @import("tensorfold").frags.precision;
    variants.policy(&h, eng.r.window.capacity, eng.r.window.factor, eng.r.device.tensorUnits() and try precision.requested());
    var os: [64]u8 = undefined;
    h.update(api.prompt_imprint.osBuild(&os));
    h.update(std.mem.span(eng.r.device.name()));
    @import("disk_identity.zig").profile(&h, .{ .family = "qwen4_exp", .backend = "metal" });
    const id = servingKey(h.final(), gpa, io, dir, eng.r) catch |err| {
        if (err != error.UnverifiedPersistence) return err;
        const root = tf.digest_cache.environmentRoot(gpa) catch null; // a diagnostic never fails the load
        defer if (root) |p| gpa.free(p);
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        coldLine(&out.writer, root, dir, eng.supplied_pack) catch {};
        std.log.warn("{s}", .{out.written()});
        return null;
    };
    return .{ .id = id, .rate = 4143.0 / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9) };
}

/// The cold disk tier's cause and fix: only the managed cache rebuilds a deleted pack; a supplied one is regenerated.
fn coldLine(w: *std.Io.Writer, digest_root: ?[]const u8, model_dir: []const u8, supplied: ?[]const u8) std.Io.Writer.Error!void {
    try w.writeAll("flash next: persisted state stays cold because no verified digest records the loaded inputs");
    if (digest_root) |root| {
        try w.writeAll(" in ");
        try quoted(w, root);
    } else try w.writeAll(" and the digest cache root is unavailable (HOME is unset or not absolute), so verification cannot be recorded");
    if (supplied) |pack_dir| {
        try w.writeAll("; a load never rebuilds the supplied pack in ");
        try quoted(w, pack_dir);
        try w.writeAll(" (TF_FLASHNEXT_DUMP) or records its inputs: ");
        if (digest_root == null) try w.writeAll("set HOME to an absolute writable path, then ");
        try w.writeAll("regenerate it with: tf-flashnext-pack ");
        try quoted(w, model_dir);
        try w.writeByte(' ');
        try quoted(w, pack_dir);
        try w.writeAll(" --draft-vocab 'zig/src/families/flashnext/draft_vocab_default.txt', which verifies the inputs into the digest root, and reload");
    } else if (digest_root != null) {
        try w.writeAll("; delete the converted checkpoint pack once so the managed pack cache rebuilds it, re-reading the inputs, and the next load restores the disk tier");
    } else try w.writeAll("; set HOME to an absolute writable path and reload");
}

/// A POSIX single-quoted path, so cache roots with spaces or quotes stay one unambiguous argument.
fn quoted(w: *std.Io.Writer, path: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('\'');
    for (path) |ch| {
        if (ch == '\'') try w.writeAll("'\\''") else try w.writeByte(ch);
    }
    try w.writeByte('\'');
}

fn servingKey(legacy: u64, a: Allocator, io: std.Io, dir: []const u8, run: anytype) !u64 {
    return @import("disk_identity.zig").scopedVerified(a, io, dir, try withInputs(withPolicy(legacy, run), a, io, run));
}

/// --learn-conversations or --spill-gib: the store under `l.root`, attached to the cache (Imprint's cut files unread).
pub fn attach(gpa: Allocator, store: *api.prompt_cache.Store, optional: anytype, l: anytype, longest: u32) !?*rows.Rows {
    const id = optional orelse return null;
    const r = try rows.attach(gpa, store, @import("metal_spill.zig").rowOptions(l, id.id, store.rules, longest));
    r.prefill_rate = id.rate;
    std.log.info("flash next: conversation states on disk in {s} ({d} states, {d} MiB of {d} MiB)", .{ r.dir, r.states.items.len, r.held() >> 20, l.cap >> 20 });
    return r;
}

/// Extend a probe identity with the loaded execution policy (`serial` orders launches, not arithmetic: not keyed).
pub fn withPolicy(legacy: u64, run: anytype) u64 {
    return @import("persistence_policy.zig").extend(legacy, "flash-metal-policy-v1", &.{
        @intFromBool(run.fused_xsum),       @intFromBool(run.dense),            @intFromBool(run.dense_target),
        @intFromBool(run.split),            @intFromBool(run.gdn_step),         @intFromBool(run.hc_mma),
        @intFromBool(run.grouped),          @intFromBool(run.xpack),            @intFromBool(run.xfused),
        @intFromBool(run.xsx),              @intFromBool(run.copy),             @intFromBool(run.prefetch),
        @intFromBool(run.lane_new),         @intFromBool(run.rotary_enabled),   run.skip,
        run.hcskip,                         run.gskip,                          run.lane_pf,
        // fz_gdn and its kept-state form write the DeltaNet state and conv rows a snapshot copies (snapshot.zig)
        @intFromBool(run.gdn_pipe != null), @intFromBool(run.gdn_kept != null), @intFromBool(run.gx != null),
        if (run.gx) |g| g.min_rows else 0,  @intFromBool(run.tp != null),       if (run.tp) |tp| tp.rank else 0,
    });
}

/// Indexed weight files include the actual pack outside the source checkpoint.
pub fn withFiles(legacy: u64, a: Allocator, io: std.Io, files: []const c_int) !u64 {
    return @import("persistence_policy.zig").files(legacy, a, io, files);
}

/// The loaded weight files and metadata, including a supplied reference outside the checkpoint.
pub fn withInputs(legacy: u64, a: Allocator, io: std.Io, run: anytype) !u64 {
    return @import("persistence_policy.zig").mapped(try withFiles(legacy, a, io, run.files.items), a, run.maps.items);
}

const PermitProbe = struct {
    fn charge(at: u32) u64 {
        return @as(u64, at) * 8 + 28;
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return charge(at);
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
        return error.NotAtMark;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
        return error.CopyFailed;
    }
    fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 16 });
        try out.append(a, .{ .bytes = @as(u64, at) * 8, .row = 8 });
        try out.append(a, .{ .bytes = 12 });
    }
    fn gather(_: *anyopaque, _: api.prompt_cache.Saved, _: []const rows.image.Range, _: []u8) anyerror!void {
        return error.GatherFailed;
    }
    fn blank(_: *anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
        return error.NoSnapshotSlot;
    }
    fn scatter(_: *anyopaque, _: api.prompt_cache.Saved, _: []const rows.image.Range, _: []const u8) anyerror!void {
        return error.CopyFailed;
    }
    fn snapshots(p: *PermitProbe) api.prompt_cache.Snapshots {
        return .{ .ptr = p, .vtable = &.{ .bytes = PermitProbe.bytes, .save = PermitProbe.save, .restore = PermitProbe.restore, .drop = PermitProbe.drop, .rows = &.{ .parts = PermitProbe.parts, .gather = PermitProbe.gather, .blank = PermitProbe.blank, .scatter = PermitProbe.scatter } } };
    }
};

test "Flash Next disk: the served window sizes the eviction allowance past the default permit" {
    const longest: u32 = 1 << 28; // eight row bytes per token: over 2 GiB
    var probe: PermitProbe = .{};
    var store = api.prompt_cache.Store.init(std.testing.allocator, probe.snapshots(), .{}, 8 << 30);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root);
    const learn = .{ .root = root, .cap = @as(u64, 1) << 34, .floor = @as(u64, 0), .daily = @as(u64, 1) << 34, .spill = rows.Spill.finish, .slots = @as(u32, 4), .max_age_s = @as(u64, 0), .reclaim_others = false };
    const open_id: ?struct { id: u64, rate: f64 } = .{ .id = 7, .rate = 1 };
    const r = (attach(std.testing.allocator, &store, open_id, learn, longest) catch |err| {
        store.deinit();
        return err;
    }).?;
    defer {
        store.deinit();
        r.deinit();
    }
    const whole = try rows.write.coldCharge(r, longest);
    try std.testing.expect(whole > 1 << 30);
    try std.testing.expectEqual(@as(u64, 1 << 30), r.staging_bytes); // the sliced cap stays bounded
    try std.testing.expectEqual(@max(1 << 30, @min(whole, store.budget)), rows.write.slice.evictionAllowance(r));
}

fn coldText(buf: []u8, digest_root: ?[]const u8, supplied: ?[]const u8) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try coldLine(&w, digest_root, "/models/flash next", supplied);
    return w.buffered();
}

fn has(text: []const u8, part: []const u8) bool {
    return std.mem.indexOf(u8, text, part) != null;
}

test "Flash Next disk: the cold tier names the unverified cause and the way out" {
    var buf: [1024]u8 = undefined;
    const managed = try coldText(&buf, "/var/cache/tensorfold/file-digests/v1", null);
    for ([_][]const u8{ "persisted state stays cold", "no verified digest records the loaded inputs in '/var/cache/tensorfold/file-digests/v1'", "delete the converted checkpoint pack once", "managed pack cache rebuilds it", "restores the disk tier" }) |text|
        try std.testing.expect(has(managed, text));
    try std.testing.expect(!has(managed, "tf-flashnext-pack") and !has(managed, "supplied"));

    var bare_buf: [1024]u8 = undefined;
    const bare = try coldText(&bare_buf, null, null);
    for ([_][]const u8{ "digest cache root is unavailable", "verification cannot be recorded", "set HOME to an absolute writable path and reload" }) |text|
        try std.testing.expect(has(bare, text));
    try std.testing.expect(!has(bare, "delete")); // no deletion can restore an unavailable root
}

test "Flash Next disk: a supplied pack with missing digests is regenerated through the pack tool, never deleted" {
    const command = "tf-flashnext-pack '/models/flash next' '/packs/a b'\\''c' --draft-vocab 'zig/src/families/flashnext/draft_vocab_default.txt'";
    var buf: [1024]u8 = undefined;
    const rooted = try coldText(&buf, "/srv/tf/.cache/tensorfold/file-digests/v1", "/packs/a b'c");
    for ([_][]const u8{ "in '/srv/tf/.cache/tensorfold/file-digests/v1'", "a load never rebuilds the supplied pack in '/packs/a b'\\''c' (TF_FLASHNEXT_DUMP)", "regenerate it with: ", command, "verifies the inputs into the digest root, and reload" }) |text|
        try std.testing.expect(has(rooted, text));
    try std.testing.expect(!has(rooted, "set HOME")); // the root is already there: HOME alone backfills nothing

    var bare_buf: [1024]u8 = undefined;
    const bare = try coldText(&bare_buf, null, "/packs/a b'c");
    for ([_][]const u8{ "digest cache root is unavailable", "set HOME to an absolute writable path, then regenerate it with: ", command }) |text|
        try std.testing.expect(has(bare, text));
    try std.testing.expect(std.mem.endsWith(u8, bare, ", and reload"));
    for ([_][]const u8{ rooted, bare }) |text| for ([_][]const u8{ "delete", "Delete", "remove", "rm " }) |word| try std.testing.expect(!has(text, word));
}

test "Flash Next disk: quoted cache roots survive spaces and quotes" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try quoted(&w, "/tmp/a b'c");
    try std.testing.expectEqualStrings("'/tmp/a b'\\''c'", w.buffered());
}
