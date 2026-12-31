//! The engine only gathers/scatters owned canonical bytes; the optional spill worker never sees family state.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const tier = @import("eviction_spill.zig");
const image = @import("rows_image.zig");
const data = tier.data;

pub fn attach(gpa: std.mem.Allocator, store: *pc.Store, o: rows.Options, comptime initialize: anytype, comptime legacy: anytype) !*rows.Rows {
    var selected = o.eviction;
    if (selected == null and o.spill == .evicted and try @import("sys").environment.read(bool, "TF_ACTIVE_KV_SSD_SPILL", false)) selected = .{};
    if (selected != null and (o.spill != .evicted or o.sync_writes or o.reclaim_others)) return error.EvictionSpillOptions;
    if (selected != null and try @import("sys").environment.read(bool, "TENSORFOLD_ROWS_SYNC", false)) return error.EvictionSpillOptions;
    const r = if (selected != null) try initialize(gpa, store.family, o) else try legacy(gpa, store.family, o);
    errdefer r.deinit();
    if (selected) |options| {
        r.max_age_s = 0;
        r.staging_bytes = o.staging_bytes;
        var policy = options;
        if (o.max_age_s > 0) policy.ttl_s = @intCast(@min(o.max_age_s, policy.ttl_s));
        r.eviction = try tier.Store.open(r.dir, o.cap, o.floor, o.daily, o.staging_bytes, policy);
        r.eviction_store = store;
    } else {
        r.sliced.eviction_bytes = @min(rows.write.coldCharge(r, o.longest) catch 0, store.budget);
        rows.write.slice.noteHostPlan(r);
    }
    store.disk = r;
    if (o.slots) |n| store.most = n;
    return r;
}
pub fn queued(r: *rows.Rows, e: *pc.Entry, starts: []const u32) void {
    for (r.queue.items) |q| if (q.entry == e) return;
    const copy = r.gpa.dupe(u32, starts) catch return;
    const name = rows.chain.state(r.keying, e.tokens, e.decode_spans, copy, e.at);
    r.queue.append(r.gpa, .{ .entry = e, .starts = copy, .name = name }) catch {
        r.gpa.free(copy);
    };
}
pub fn offer(r: *rows.Rows, e: *pc.Entry) void {
    const worker = r.eviction orelse return;
    if (r.stopped or e.expired or e.remote or e.spliced or e.borrowers != 0 or e.spill_pins != 0 or e.image_frame != 0 or e.images.len != 0 or r.eviction_store.?.confidential_keep) return;
    capture(r, worker, e) catch {
        _ = worker.skipped.fetchAdd(1, .monotonic);
    };
}
fn capture(r: *rows.Rows, worker: *tier.Store, e: *pc.Entry) !void {
    if (r.img.whole) |whole| if (!whole(r.family.ptr, e.saved)) return error.SpillIncomplete;
    const starts = for (r.queue.items) |q| {
        if (q.entry == e) break q.starts;
    } else return error.SpillNotQueued;
    const parts = try r.parts(r.gpa, e.at);
    defer r.gpa.free(parts);
    var bytes: usize = 0;
    for (parts) |part| bytes = try std.math.add(usize, bytes, std.math.cast(usize, part.bytes) orelse return error.SpillTooLarge);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const name = rows.chain.state(r.keying, e.tokens, e.decode_spans, starts, e.at);
    h.update(&name);
    h.update(&.{@intFromBool(e.salt != null)});
    const salt = std.mem.nativeToLittle(u64, e.salt orelse 0);
    h.update(std.mem.asBytes(&salt));
    const meta: data.Meta = .{ .name = h.finalResult(), .at = e.at, .salt = e.salt, .shared = e.shared, .evicted_s = worker.now() orelse return error.SpillClock, .tokens = e.tokens, .spans = e.decode_spans, .starts = starts };
    if (@as(u64, bytes) + meta.bytes() + @sizeOf(@import("rows_file.zig").Trailer) > worker.cap) return error.SpillTooLarge;
    const charge = try std.math.add(u64, try std.math.add(u64, bytes, meta.bytes() * 2), @sizeOf(data.Blob) + @import("rows_file.zig").alignment);
    if (!worker.reserve(charge)) return error.SpillStaging;
    var owned = false;
    defer if (!owned) worker.release(charge);
    const b = try data.Blob.make(meta, bytes);
    errdefer b.destroy();
    b.charge = charge;
    var ranges: std.ArrayList(image.Range) = .empty;
    defer ranges.deinit(r.gpa);
    var off: u64 = 0;
    for (parts) |part| {
        try ranges.append(r.gpa, .{ .off = off, .len = part.bytes });
        off += part.bytes;
    }
    try r.img.gather(r.family.ptr, e.saved, ranges.items, b.payload[0..b.length]);
    if (!worker.offer(b)) return error.SpillQueue;
    owned = true;
}
const Query = struct {
    s: *pc.Store,
    r: *rows.Rows,
    prompt: []const u32,
    starts: []const u32,
    spans: []const data.Span,
    fn matches(q: @This(), m: data.Meta) bool {
        if (m.salt != q.s.salt) return false;
        const state: rows.State = .{ .name = m.name, .at = m.at, .tokens = @constCast(m.tokens), .spans = @constCast(m.spans), .starts = @constCast(m.starts), .own = 0, .rows = 0, .used = 0, .shared = m.shared };
        return q.r.matches(&state, q.prompt, q.starts, q.spans);
    }
};
pub fn plan(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const data.Span, salt: ?u64) ?data.Name {
    const r = s.disk orelse return null;
    const worker = r.eviction orelse return null;
    if (s.hold or s.confidential_keep or !@import("cache_images.zig").diskSafe(prompt)) return null;
    const previous = s.salt;
    s.salt = salt;
    defer s.salt = previous;
    const have = s.find(prompt, starts, spans);
    return worker.plan(Query{ .s = s, .r = r, .prompt = prompt, .starts = starts, .spans = spans }, Query.matches, if (have) |e| e.at else 0);
}
pub fn recall(s: *pc.Store, prompt: []const u32, born: u32, starts: []const u32, spans: []const data.Span, have: ?*pc.Entry) ?*pc.Entry {
    const r = s.disk orelse return have;
    const worker = r.eviction orelse return have;
    if (s.hold or s.confidential_keep or s.image_frame != 0 or !@import("cache_images.zig").diskSafe(prompt)) return have;
    if (s.image_query) |query| if (query.len > 0) return have;
    const b = worker.recall(Query{ .s = s, .r = r, .prompt = prompt, .starts = starts, .spans = spans }, Query.matches, if (have) |e| e.at else 0) orelse return have;
    defer worker.drop(b);
    return restore(s, r, b, prompt, born, have) catch {
        pc.why.restoreFailed(s, prompt, b.meta.tokens.len, b.meta.at, pc.why.queryKey(s, b.meta.tokens, b.meta.at, spans));
        s.counts.failed += 1;
        return have;
    };
}
fn restore(s: *pc.Store, r: *rows.Rows, b: *const data.Blob, prompt: []const u32, born: u32, have: ?*pc.Entry) !*pc.Entry {
    const parts = try r.parts(s.gpa, b.meta.at);
    defer s.gpa.free(parts);
    var ranges: std.ArrayList(image.Range) = .empty;
    defer ranges.deinit(s.gpa);
    var off: u64 = 0;
    for (parts) |part| {
        try ranges.append(s.gpa, .{ .off = off, .len = part.bytes });
        off = try std.math.add(u64, off, part.bytes);
    }
    if (off != b.length) return error.SpillLayout;
    if (r.img.header) |header| {
        if (header.bytes > b.length) return error.SpillHeader;
        try header.check(b.payload[0..header.bytes]);
    }
    const estimate = r.blankBytes(b.meta.at);
    while (!rows.read.ready(s, b.meta.at, estimate)) {
        if (s.family.vtable.trim) |trim| {
            const before = s.spare();
            trim(s.family.ptr, s.budget -| s.held -| estimate);
            if (s.spare() < before) continue;
        }
        const victim = @import("prompt_cache_others.zig").victim(s, have, prompt, born, estimate, 1) orelse return error.SpillRamBudget;
        s.remove(victim);
        s.counts.evicted += 1;
    }
    const e = try s.gpa.create(pc.Entry);
    errdefer s.gpa.destroy(e);
    const tokens = try s.gpa.dupe(u32, b.meta.tokens);
    errdefer s.gpa.free(tokens);
    const spans = try s.gpa.dupe(data.Span, b.meta.spans);
    errdefer s.gpa.free(spans);
    const last = try s.gpa.dupe(u32, prompt);
    errdefer s.gpa.free(last);
    const saved = try r.img.blank(r.family.ptr, b.meta.at);
    errdefer s.family.vtable.drop(s.family.ptr, saved);
    try r.img.scatter(r.family.ptr, saved, ranges.items, b.payload[0..b.length]);
    const charged = if (s.family.vtable.charged) |charge| charge(s.family.ptr, saved) else estimate;
    if (!rows.read.ready(s, b.meta.at, charged)) return error.SpillRamBudget;
    e.* = .{ .tokens = tokens, .salt = b.meta.salt, .at = b.meta.at, .decode_spans = spans, .saved = saved, .bytes = charged, .born = born, .used = s.clock, .last = last, .shared = b.meta.shared, .recalled = true };
    try @import("prompt_cache_index.zig").add(s, e);
    @import("prompt_cache_policy.zig").link(s, e);
    s.held += charged;
    queued(r, e, b.meta.starts);
    return e;
}
