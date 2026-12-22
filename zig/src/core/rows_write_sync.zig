//! Kept states written behind: a block (or a block's worth of a state's own file) a step, only while the engine idles.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const image = @import("rows_image.zig");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const rows_store = @import("rows_store.zig");
const Rows = rows_store.Rows;
const Name = chain.Name;
const Span = @import("cache_modes.zig").Span;

/// One whole block a state names: its name, group (window), index and file bytes.
pub const Want = struct { name: Name, window: u32, k: u32, bytes: u64 };

/// A kept entry waiting to be written, with the chunk starts below it (a planned family's state depends on them).
pub const Queued = struct {
    entry: *pc.Entry,
    starts: []u32,
    name: Name, // the exact durable state this save publishes
    waited: bool = false, // the jobs in flight once left it no room, so losing its entry counts as a skipped save
};

/// A kept state being written: the blocks the disk lacks, then its own file a piece at a time.
pub const Job = struct {
    entry: *pc.Entry,
    starts: []u32,
    name: Name,
    parts: []image.Part,
    wants: []Want,
    next: usize = 0, // the next want to look at
    own: []image.Range,
    own_i: usize = 0,
    own_off: u64 = 0,
    own_compressed: bool = false,
    own_raw_bytes: u64 = 0,
    raw_written: u64 = 0,
    disk_written: u64 = 0,
    writer: ?file.Writer = null,
    bytes: u64 = 0, // new bytes this job writes, reserved under the free-disk floor
    reserved: bool = false,
    blocks: u32 = 0, // blocks it wrote
    began: i128 = 0,
};

/// Outcome of attempting to queue a kept entry: queued for write, held by cadence, or refused/deduplicated.
pub const Queue = enum { queued, held, refused };

/// A newly kept entry joins the queue (the RAM store calls this on every new keep), with the request's chunk starts.
pub fn queuedGen(r: *Rows, e: *pc.Entry, starts: []const u32, request_gen: u64) Queue {
    return queuedGenPoint(r, e, starts, request_gen, null);
}

/// Queue a newly kept entry under request generation `request_gen`; a queued save returns its exact durable point.
pub fn queuedGenPoint(r: *Rows, e: *pc.Entry, starts: []const u32, request_gen: u64, ticket: ?*?Name) Queue {
    const own = rows_store.startsBelow(r, r.gpa, starts, e.at) catch |err| {
        refusedQueue(r, e.at, err);
        return .refused;
    };
    const name = chain.state(r.keying, e.tokens, e.decode_spans, own, e.at);
    if (r.find(name)) |i| {
        r.touch(i);
        r.gpa.free(own);
        if (ticket) |out| out.* = name;
        return .refused;
    }
    if (r.cadence.policy.min_tokens > 0 and e.at < r.cadence.policy.min_tokens) {
        r.gpa.free(own);
        return .held;
    }
    if (r.second_sight.enabledNow()) {
        if (pendingEntry(r, e)) |pending_name| {
            r.gpa.free(own);
            if (ticket) |out| out.* = pending_name;
            return .refused;
        }
        if (!r.second_sight.admit(name)) {
            r.gpa.free(own);
            return .refused;
        }
        if (r.find(name)) |i| {
            r.touch(i);
            r.gpa.free(own);
            if (ticket) |out| out.* = name;
            return .refused;
        }
    }
    if (r.cadence.policy.enabled() and !r.cadence.admit(r, e, own, request_gen)) return .held;
    r.queue.append(r.gpa, .{ .entry = e, .starts = own, .name = name }) catch |err| {
        r.gpa.free(own);
        refusedQueue(r, e.at, err);
        return .refused;
    };
    if (ticket) |out| out.* = name;
    return .queued;
}

/// The durable name of a save already pending for this exact kept entry, in any write stage.
fn pendingEntry(r: *const Rows, e: *pc.Entry) ?Name {
    for (r.queue.items) |q| if (q.entry == e) return q.name;
    if (r.job) |j| if (j.entry == e) return j.name;
    if (r.sliced.active) |act| if (act.entry == e) return act.job.name;
    if (r.worker) |w| if (w.nameOfEntry(e.serial)) |pending_name| return pending_name;
    return null;
}

fn refusedQueue(r: *Rows, at: u32, err: anyerror) void {
    r.counts.skipped += 1;
    pc.note("imprint: saving {d} tokens skipped ({f})", .{ at, r.over.why(err) });
}

/// An entry leaving the RAM store leaves the queue, and its write is given up if under way.
pub fn dropped(r: *Rows, e: *pc.Entry) void {
    if (r.cadence.policy.enabled()) r.cadence.drop(r.gpa, e);
    for (r.queue.items, 0..) |q, i| if (q.entry == e) {
        r.gpa.free(q.starts);
        _ = r.queue.orderedRemove(i);
        break;
    };
    if (r.job) |j| if (j.entry == e) abort(r, j);
}

/// Whether writing waits; spill-only RAM entries wait for eviction or the close-time flush.
pub fn pending(r: *const Rows) bool {
    return r.job != null or ((r.spill != .evicted or r.flush_clock != null) and r.queue.items.len > 0);
}

/// Finish a readable image now, including one whose mutable rows cannot wait for ordinary write-behind.
pub fn preserve(r: *Rows, e: *pc.Entry) void {
    if (r.job) |j| if (j.entry != e) while (r.job != null) {
        _ = step(r);
    };
    if (r.job == null) {
        const i = for (r.queue.items, 0..) |q, k| {
            if (q.entry == e) break k;
        } else return;
        if (!begin(r, r.queue.orderedRemove(i))) return;
    }
    while (r.job != null) _ = step(r);
}

/// Whether the job under way names the block of stem `n` (collection keeps it while its state is written).
pub fn wanted(r: *const Rows, n: chain.Stem) bool {
    const j = r.job orelse return false;
    for (j.wants) |w| if (std.mem.eql(u8, w.name[0..16], &n)) return true;
    return false;
}

/// One unit of writing: a job started, a block, or a piece of a state's file; false when nothing was done.
pub fn step(r: *Rows) bool {
    const j = r.job orelse return start(r);
    unit(r, j) catch |err| {
        r.counts.failed += 1;
        pc.note("imprint: writing {d} tokens failed ({s}); they stay in RAM only", .{ j.entry.at, @errorName(err) });
        end(r, j, .failed);
    };
    return true;
}

/// Write until nothing waits or `deadline_ns` (monotonic) passes; the states left unwritten.
pub fn drain(r: *Rows, deadline_ns: i128) usize {
    while (pending(r) and nowNs() < deadline_ns) _ = step(r);
    const left = r.queue.items.len + @intFromBool(r.job != null);
    if (left > 0) pc.note("imprint: the stop's deadline passed with {d} kept states unwritten", .{left});
    return left;
}

pub fn nowNs() i128 {
    var t: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &t);
    return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
}

/// The newest queued entry made a job (its blocks serve older ones); one on disk, or past budget, cap or floor, skips.
fn start(r: *Rows) bool {
    if (r.spill == .evicted and r.flush_clock == null) return false;
    const q = r.queue.pop() orelse return false;
    _ = begin(r, q);
    return true;
}

/// `q` made the job under way; false when it is on disk already, or past budget, cap or floor.
fn begin(r: *Rows, q: Queued) bool {
    const j = (prepare(r, q) catch |err| {
        r.counts.skipped += 1;
        pc.note("imprint: {d} tokens stay in RAM only ({s})", .{ q.entry.at, @errorName(err) });
        return false;
    }) orelse return false;
    r.job = j;
    admit(r, j) catch |err| {
        r.counts.skipped += 1;
        pc.note("imprint: {d} tokens stay in RAM only ({f})", .{ j.entry.at, r.over.why(err) });
        abort(r, j);
        return false;
    };
    return true;
}

/// A job for `q` (its starts now the job's), or null when the disk holds its state already.
pub fn prepare(r: *Rows, q: Queued) !?*Job {
    const gpa = r.gpa;
    errdefer gpa.free(q.starts);
    const e = q.entry;
    const name = q.name;
    if (r.find(name)) |i| {
        r.touch(i);
        gpa.free(q.starts);
        return null;
    }
    if (r.img.whole) |whole| if (!whole(r.family.ptr, e.saved)) return error.NotWhole;
    const parts = try r.parts(gpa, e.at);
    errdefer gpa.free(parts);
    var wants: std.ArrayList(Want) = .empty;
    errdefer wants.deinit(gpa);
    try r.blockNames(gpa, parts, e.tokens, e.decode_spans, q.starts, e.at, &wants);
    var own: std.ArrayList(image.Range) = .empty;
    errdefer own.deinit(gpa);
    try image.ownRanges(parts, e.at, r.keying.block, &own, gpa);
    const j = try gpa.create(Job);
    j.* = .{ .entry = e, .starts = q.starts, .name = name, .parts = parts, .wants = &.{}, .own = &.{}, .began = nowNs() };
    j.wants = wants.toOwnedSlice(gpa) catch |err| {
        gpa.destroy(j);
        return err;
    };
    j.own = own.toOwnedSlice(gpa) catch |err| {
        gpa.free(j.wants);
        gpa.destroy(j);
        return err;
    };
    return j;
}

/// The job's new bytes checked against today's budget, the cap (evicting by value) and the free-disk floor.
fn admit(r: *Rows, j: *Job) !void {
    const e = j.entry;
    for (j.wants) |w| if (!r.blocks.contains(chain.stem(w.name))) {
        j.bytes += w.bytes;
    };
    j.bytes += image.total(j.own) + 4 * (3 + e.tokens.len + 2 * e.decode_spans.len + j.starts.len) + @sizeOf(file.Trailer);
    if (!r.budget(j.bytes)) return error.DailyBudgetSpent;
    const cap_bytes = if (r.compress and j.bytes > r.cap) r.estimateBytes(j.bytes) else j.bytes;
    // the free-disk floor first: a write the floor refuses anyway must not evict states to make room for it
    if (r.admission.waiting(r.dir)) return error.UnderFreeDiskFloor;
    if (r.admission.shortfall(r.dir, j.bytes)) |short| if (short > r.overCap(cap_bytes)) return error.UnderFreeDiskFloor;
    if (!r.room(cap_bytes)) return error.OverCap;
    switch (r.admission.reserve(r.dir, j.bytes)) {
        .ready => j.reserved = true,
        else => return error.UnderFreeDiskFloor,
    }
}

/// The job's next unit of work.
fn unit(r: *Rows, j: *Job) !void {
    if (r.img.whole) |whole| if (!whole(r.family.ptr, j.entry.saved)) return error.NotWhole;
    const gather = r.img.gather;
    while (j.next < j.wants.len and r.blocks.contains(chain.stem(j.wants[j.next].name))) j.next += 1;
    if (j.next < j.wants.len) {
        const w = j.wants[j.next];
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(r.gpa);
        try image.blockRanges(j.parts, r.keying.block, w.window, w.k, &ranges, r.gpa);
        var trailer: file.Trailer = .{ .kind = @backingInt(file.Kind.block), .payload = 0, .payload_hash = 0, .name = w.name, .block = r.keying.block };
        const total = image.total(ranges.items);
        var wr: file.Writer = undefined;
        var wr_open = false;
        errdefer if (wr_open) wr.abort();
        if (r.compress and total <= image.copyChunk and total > 0) {
            const stage = try r.staged(total);
            try gather(r.family.ptr, j.entry.saved, ranges.items, stage[0..@intCast(total)]);
            const raw = stage[0..@intCast(total)];
            const encoded = @import("rows_compress_io.zig").encodeWorker(r.gpa, raw, true);
            defer if (encoded) |enc| r.gpa.free(enc);
            const exact_bytes: u64 = (if (encoded) |enc| enc.len else raw.len) + @sizeOf(file.Trailer);
            if (j.disk_written +| exact_bytes > r.cap) {
                r.compress_ratio.note(w.bytes, exact_bytes);
                return error.OverCap;
            }
            if (r.held() +| exact_bytes > r.cap and !r.room(exact_bytes)) {
                r.compress_ratio.note(w.bytes, exact_bytes);
                return error.OverCap;
            }
            if (!r.budget(exact_bytes)) return error.DailyBudgetSpent;
            wr = try file.Writer.open(r.dir, &chain.hex(w.name), ".blk");
            wr_open = true;
            wr.io = r.file_io;
            if (encoded) |enc| {
                trailer.flags |= file.flag_compressed;
                trailer.reserved = raw.len;
                try wr.append(enc);
            } else try wr.append(raw);
        } else {
            const exact_bytes: u64 = total + @sizeOf(file.Trailer);
            if (j.disk_written +| exact_bytes > r.cap) return error.OverCap;
            if (r.held() +| exact_bytes > r.cap and !r.room(exact_bytes)) return error.OverCap;
            if (!r.budget(exact_bytes)) return error.DailyBudgetSpent;
            wr = try file.Writer.open(r.dir, &chain.hex(w.name), ".blk");
            wr_open = true;
            wr.io = r.file_io;
            var pieces: std.ArrayList(image.Range) = .empty;
            defer pieces.deinit(r.gpa);
            var cursor: image.Cursor = .{};
            while (cursor.index < ranges.items.len) {
                pieces.clearRetainingCapacity();
                const n = try image.nextChunk(ranges.items, &cursor, image.copyChunk, &pieces, r.gpa);
                const stage = try r.staged(n);
                try gather(r.family.ptr, j.entry.saved, pieces.items, stage[0..@intCast(n)]);
                try wr.append(stage[0..@intCast(n)]);
            }
        }
        const bytes = try wr.finish(trailer, &.{}, false);
        try r.blocks.put(r.gpa, chain.stem(w.name), .{ .bytes = bytes });
        j.raw_written +|= w.bytes;
        j.disk_written +|= bytes;
        r.spent(bytes);
        j.blocks += 1;
        j.next += 1;
        return;
    }
    const e = j.entry;
    const meta_len: u64 = 4 * (3 + e.tokens.len + 2 * e.decode_spans.len + j.starts.len);
    if (j.writer == null) {
        j.writer = try file.Writer.open(r.dir, &chain.hex(j.name), ".st");
        j.writer.?.io = r.file_io;
    }
    const own_total = image.total(j.own);
    if (j.own_i == 0 and j.own_off == 0 and r.compress and own_total <= image.copyChunk and own_total > 0) {
        const stage = try r.staged(own_total);
        try gather(r.family.ptr, j.entry.saved, j.own, stage[0..@intCast(own_total)]);
        const raw = stage[0..@intCast(own_total)];
        const encoded = @import("rows_compress_io.zig").encodeWorker(r.gpa, raw, true);
        defer if (encoded) |enc| r.gpa.free(enc);
        const exact_st: u64 = (if (encoded) |enc| enc.len else raw.len) + meta_len + @sizeOf(file.Trailer);
        if (j.disk_written +| exact_st > r.cap) return error.OverCap;
        if (r.held() +| exact_st > r.cap and !r.room(exact_st)) return error.OverCap;
        if (!r.budget(exact_st)) return error.DailyBudgetSpent;
        if (encoded) |enc| {
            j.own_compressed = true;
            j.own_raw_bytes = raw.len;
            try j.writer.?.append(enc);
        } else {
            j.own_compressed = false;
            j.own_raw_bytes = 0;
            try j.writer.?.append(raw);
        }
        j.own_i = j.own.len;
        return;
    } else if (j.own_i < j.own.len) {
        if (j.own_i == 0 and j.own_off == 0) {
            const exact_st: u64 = own_total + meta_len + @sizeOf(file.Trailer);
            if (j.disk_written +| exact_st > r.cap) return error.OverCap;
            if (r.held() +| exact_st > r.cap and !r.room(exact_st)) return error.OverCap;
            if (!r.budget(exact_st)) return error.DailyBudgetSpent;
        }
        var pieces: std.ArrayList(image.Range) = .empty;
        defer pieces.deinit(r.gpa);
        var cursor: image.Cursor = .{ .index = j.own_i, .off = j.own_off };
        const n = try image.nextChunk(j.own, &cursor, image.copyChunk, &pieces, r.gpa);
        j.own_i = cursor.index;
        j.own_off = cursor.off;
        const stage = try r.staged(n);
        try gather(r.family.ptr, j.entry.saved, pieces.items, stage[0..@intCast(n)]);
        try j.writer.?.append(stage[0..@intCast(n)]);
        return;
    }
    const final_st: u64 = j.writer.?.payload + meta_len + @sizeOf(file.Trailer);
    if (j.disk_written +| final_st > r.cap) return error.OverCap;
    if (r.held() +| final_st > r.cap and !r.room(final_st)) return error.OverCap;
    if (!r.budget(final_st)) return error.DailyBudgetSpent;
    const st_flags: u32 = @as(u32, @intFromBool(e.shared)) | (if (j.own_compressed) file.flag_compressed else 0);
    const st_trailer: file.Trailer = .{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = j.name, .at = e.at, .block = r.keying.block, .flags = st_flags, .reserved = if (j.own_compressed) j.own_raw_bytes else 0 };
    const counts = [3]u32{ @intCast(e.tokens.len), @intCast(e.decode_spans.len), @intCast(j.starts.len) };
    const meta = [_][]const u8{ std.mem.sliceAsBytes(&counts), std.mem.sliceAsBytes(e.tokens), std.mem.sliceAsBytes(e.decode_spans), std.mem.sliceAsBytes(j.starts) };
    const bytes = try j.writer.?.finish(st_trailer, &meta, true);
    j.writer = null;
    r.compress_ratio.note(j.raw_written +| own_total +| meta_len +| @sizeOf(file.Trailer), j.disk_written +| bytes);
    r.spent(bytes);
    var s: rows_store.State = .{ .name = j.name, .at = e.at, .tokens = &.{}, .spans = &.{}, .starts = &.{}, .own = bytes, .rows = 0, .used = 0, .shared = e.shared, .written_s = rows_store.wallSeconds() };
    try r.states.ensureUnusedCapacity(r.gpa, 1);
    s.tokens = try r.gpa.dupe(u32, e.tokens);
    s.spans = r.gpa.dupe(Span, e.decode_spans) catch |err| {
        r.gpa.free(s.tokens);
        return err;
    };
    s.starts = j.starts;
    j.starts = &.{};
    for (j.wants) |w| s.rows += if (r.blocks.get(chain.stem(w.name))) |b| b.bytes else w.bytes;
    r.states.appendAssumeCapacity(s);
    r.ref(j.wants, 1);
    r.touch(r.states.items.len - 1);
    r.counts.writes += 1;
    const ms = @as(f64, @floatFromInt(nowNs() - j.began)) / 1e6;
    if (!@import("builtin").is_test) std.log.info("imprint: {d} tokens on disk: {d} new blocks and its own {d} MiB ({d} MiB this state, {d} MiB of rows it shares) in {d:.0} ms", .{ e.at, j.blocks, bytes >> 20, j.bytes >> 20, s.rows >> 20, ms });
    finishJob(r, j, .published);
    if (r.verify) @import("rows_verify.zig").state(r, r.states.items.len - 1, e.saved);
}

/// The job under way given up (its entry left RAM, or the store closes): open file gone, reservation returned.
pub fn abort(r: *Rows, j: *Job) void {
    end(r, j, .neutral);
}

const Outcome = enum { published, failed, neutral };

/// A job ended; `failed` backs the free-disk floor off, `neutral` returns its reservation without moving the brake.
fn end(r: *Rows, j: *Job, outcome: Outcome) void {
    if (j.writer) |*w| w.abort();
    j.writer = null;
    finishJob(r, j, outcome);
    r.collect();
}

fn finishJob(r: *Rows, j: *Job, outcome: Outcome) void {
    if (j.reserved) switch (outcome) {
        .published => r.admission.finish(r.dir, j.bytes, true),
        .failed => r.admission.finish(r.dir, j.bytes, false),
        .neutral => r.admission.release(j.bytes),
    };
    r.gpa.free(j.starts);
    r.gpa.free(j.parts);
    r.gpa.free(j.wants);
    r.gpa.free(j.own);
    r.job = null;
    r.gpa.destroy(j);
}
