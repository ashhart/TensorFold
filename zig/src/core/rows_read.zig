//! Disk states read back: each block and the state's own file checked, then copied into a new kept state of its family.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const image = @import("rows_image.zig");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const rows_store = @import("rows_store.zig");
const write = @import("rows_write.zig");
const select = @import("rows_select.zig");
const prefetch = @import("rows_prefetch.zig");
const pin = @import("rows_pin.zig");
const Rows = rows_store.Rows;
const Name = chain.Name;

/// Disk state `i` read into a new kept state of its family; a file that fails a check goes, with every state naming it.
pub fn read(r: *Rows, i: usize) !pc.Saved {
    const f = r.family.vtable;
    const s = r.states.items[i];
    const t0 = write.nowNs();
    if (r.img.header) |h| @import("rows_header.zig").check(r.dir, s.name, s.at, h) catch |err| {
        if (unavailable(r, err)) return unavailableFail(r);
        return if (headerCorrupt(err)) bad(r, s.name, ".st", err) else err;
    };
    var plan = try prefetch.Plan.of(r, r.gpa, &s);
    defer plan.deinit(r.gpa);
    const fetch = r.fetch;
    const ahead = if (fetch) |p| p.take(s.name, &plan) else null;
    defer if (ahead) |a| fetch.?.finish(a);
    const saved = try r.img.blank(r.family.ptr, s.at);
    errdefer f.drop(r.family.ptr, saved);
    var bytes: u64 = 0;
    if (ahead) |a| {
        try drain(r, fetch.?, a, &plan, saved);
        bytes = a.disk;
    } else for (plan.pieces) |p| bytes += try one(r, p.name, p.kind, prefetch.ext(p.kind), p.at, plan.rangesOf(p), saved);
    const ns = if (ahead) |a| a.ns else write.nowNs() - t0;
    if (ns > 0 and bytes > 64 << 20) r.read_rate = 0.5 * r.read_rate + 0.5 * @as(f64, @floatFromInt(bytes)) / (@as(f64, @floatFromInt(ns)) / 1e9);
    noteReadLatency(r, ns);
    r.counts.read += bytes;
    r.counts.reads += 1;
    r.touch(i);
    if (!@import("builtin").is_test) std.log.info("imprint: read {d} tokens from disk ({d} MiB in {d:.0} ms{s})", .{ s.at, bytes >> 20, @as(f64, @floatFromInt(ns)) / 1e6, if (ahead != null) ", read ahead" else "" });
    return saved;
}

/// One file's payload read past the page cache, checked, and copied into `ranges` of `saved`; its bytes on disk.
fn one(r: *Rows, name: Name, kind: file.Kind, ext: []const u8, at: u32, ranges: []const image.Range, saved: pc.Saved) !u64 {
    if (r.read_cache.readAlloc(r.gpa, name, kind)) |cached| {
        defer r.gpa.free(cached);
        if (cached.len != image.total(ranges)) return bad(r, name, ext, error.RowsRead);
        try scatter(r, name, ext, saved, ranges, cached);
        r.read_cache.enforce(r.gpa);
        return 0;
    }
    const n = image.total(ranges);
    var buf: [1200]u8 = undefined;
    const p = try file.path(&buf, r.dir, &chain.hex(name), ext, false);
    var o = file.open(p, kind, name) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, name, ext, err);
    defer o.close();
    if (o.trailer.block != r.keying.block or o.trailer.at != at) return bad(r, name, ext, error.RowsRead);
    if ((o.trailer.flags & file.flag_compressed) != 0) {
        var retained = r.read_cache.allocate(r.gpa, n);
        defer if (retained) |bytes| r.gpa.free(bytes);
        var dec: @import("rows_compress_io.zig").StreamDecoder = .{};
        dec.begin(&o, n) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, name, ext, err);
        var pieces: std.ArrayList(image.Range) = .empty;
        defer pieces.deinit(r.gpa);
        var cursor: image.Cursor = .{};
        var done: u64 = 0;
        while (dec.nextChunk(&o) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, name, ext, err)) |chunk| {
            pieces.clearRetainingCapacity();
            const planned = try image.nextChunk(ranges, &cursor, chunk.len, &pieces, r.gpa);
            if (planned != chunk.len) return bad(r, name, ext, error.RowsHash);
            try scatter(r, name, ext, saved, pieces.items, chunk);
            if (retained) |bytes| @memcpy(bytes[@intCast(done)..][0..chunk.len], chunk);
            done += chunk.len;
        }
        const disk_bytes = dec.finish(&o) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, name, ext, err);
        if (done != n) return bad(r, name, ext, error.RowsHash);
        if (retained) |bytes| {
            retained = null;
            r.read_cache.rememberOwned(r.gpa, name, kind, bytes);
        }
        return disk_bytes;
    }
    if (o.trailer.payload != n) return bad(r, name, ext, error.RowsRead);
    const stage = try r.staged(@min(n, image.copyChunk));
    var retained = r.read_cache.allocate(r.gpa, n);
    defer if (retained) |bytes| r.gpa.free(bytes);
    var hash: std.hash.Wyhash = .init(0);
    var pieces: std.ArrayList(image.Range) = .empty;
    defer pieces.deinit(r.gpa);
    var cursor: image.Cursor = .{};
    var done: u64 = 0;
    while (done < n) {
        pieces.clearRetainingCapacity();
        const take = @min(n - done, image.copyChunk);
        const planned = try image.nextChunk(ranges, &cursor, take, &pieces, r.gpa);
        std.debug.assert(planned == take);
        const offset = done;
        const got = file.payloadChunk(&o, stage[0..@intCast(take)], &done, &hash) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, name, ext, err);
        try scatter(r, name, ext, saved, pieces.items, got);
        if (retained) |bytes| @memcpy(bytes[@intCast(offset)..][0..got.len], got);
    }
    if (hash.final() != o.trailer.payload_hash) return bad(r, name, ext, error.RowsHash);
    if (retained) |bytes| {
        retained = null;
        r.read_cache.rememberOwned(r.gpa, name, kind, bytes);
    }
    return o.trailer.payload + o.trailer.meta + @sizeOf(file.Trailer);
}

/// Scatter ordered prefetch fragments without retaining a whole-file payload.
fn drain(r: *Rows, f: *prefetch.Prefetch, rd: *prefetch.Read, plan: *const prefetch.Plan, saved: pc.Saved) !void {
    var ranges: std.ArrayList(image.Range) = .empty;
    defer ranges.deinit(r.gpa);
    var retained: ?[]u8 = null;
    defer if (retained) |bytes| r.gpa.free(bytes);
    const Retained = struct { bytes: []u8, name: Name, kind: file.Kind };
    var checked: ?Retained = null;
    defer if (checked) |owned| r.gpa.free(owned.bytes);
    var piece: usize = 0;
    var cursor: image.Cursor = .{};
    var done: u64 = 0;
    while (piece < plan.pieces.len and plan.pieces[piece].len == 0) piece += 1;
    while (true) {
        const incoming = f.next(rd) catch |err| {
            if (unavailable(r, err)) return unavailableFail(r);
            if (rd.failed_piece) |fp| {
                const p = plan.pieces[fp];
                return bad(r, p.name, prefetch.ext(p.kind), err);
            }
            return err;
        };
        if (checked) |owned| {
            checked = null;
            r.read_cache.rememberOwned(r.gpa, owned.name, owned.kind, owned.bytes);
        }
        const chunk = incoming orelse break;
        if (piece == plan.pieces.len or chunk.piece != piece or chunk.off != plan.pieces[piece].off + done) {
            f.recycle(rd, chunk);
            return error.RowsRead;
        }
        const p = plan.pieces[piece];
        if (done == 0) retained = r.read_cache.allocate(r.gpa, p.len);
        ranges.clearRetainingCapacity();
        const n = image.nextChunk(plan.rangesOf(p), &cursor, chunk.bytes.len, &ranges, r.gpa) catch |err| {
            f.recycle(rd, chunk);
            return err;
        };
        std.debug.assert(n == chunk.bytes.len);
        scatter(r, p.name, prefetch.ext(p.kind), saved, ranges.items, chunk.bytes) catch |err| {
            f.recycle(rd, chunk);
            return err;
        };
        if (retained) |bytes| @memcpy(bytes[@intCast(done)..][0..chunk.bytes.len], chunk.bytes);
        f.recycle(rd, chunk);
        done += n;
        if (done != p.len) continue;
        if (retained) |bytes| {
            retained = null;
            checked = .{ .bytes = bytes, .name = p.name, .kind = p.kind };
        }
        piece += 1;
        while (piece < plan.pieces.len and plan.pieces[piece].len == 0) piece += 1;
        cursor = .{};
        done = 0;
    }
    if (piece != plan.pieces.len) return error.RowsRead;
}

/// Whether a family refused what a file holds (words that differ, of another world or layout; a size or range unfit).
fn refused(err: anyerror) bool {
    return switch (err) {
        error.SnapshotSize, error.BadKeptRange, error.DiskWords, error.KeptWordsDiffer, error.DiskWorld, error.DiskLayout, error.DiskKdaForm => true,
        else => false,
    };
}

/// Whether an early header-check failure signals a missing or corrupt state file (not refusal or OOM).
fn headerCorrupt(err: anyerror) bool {
    return err == error.RowsHash or err == error.RowsRead or err == error.RowsMissing;
}

/// Whether `err` is storage or store unavailability (root gone, an empty mount point or another volume in its place).
fn unavailable(r: *const Rows, err: anyerror) bool {
    return err == error.RowsUnavailable or ((err == error.RowsMissing or err == error.RowsRead) and !@import("rows_home.zig").here(r));
}

/// Storage unavailability fails closed without unlinking files or wiping intact indexed states.
fn unavailableFail(r: *Rows) anyerror {
    r.counts.failed += 1;
    pc.note("imprint: cache directory unavailable (RowsUnavailable); keeping indexed states and falling back", .{});
    return error.RowsUnavailable;
}

/// A file's payload copied into `ranges` of `saved`; a refusal of its words is a failed check of the file.
fn scatter(r: *Rows, name: Name, ext: []const u8, saved: pc.Saved, ranges: []const image.Range, in: []const u8) !void {
    r.img.scatter(r.family.ptr, saved, ranges, in) catch |err| return if (refused(err)) bad(r, name, ext, err) else err;
}

/// A file that failed its checks deleted, with every state that names it; the error passed on.
fn bad(r: *Rows, name: Name, ext: []const u8, err: anyerror) anyerror {
    r.counts.failed += 1;
    pc.note("imprint: a disk {s} failed its check ({s}); it and the states naming it are forgotten", .{ if (std.mem.eql(u8, ext, ".blk")) "block" else "state", @errorName(err) });
    r.read_cache.invalidate(r.gpa, name, if (std.mem.eql(u8, ext, ".blk")) .block else .state);
    write.fence(r);
    rows_store.unlinkName(r.dir, name, ext);
    if (std.mem.eql(u8, ext, ".blk")) _ = r.blocks.remove(chain.stem(name));
    var i: usize = 0;
    var wants: std.ArrayList(write.Want) = .empty;
    defer wants.deinit(r.gpa);
    while (i < r.states.items.len) {
        const s = &r.states.items[i];
        var names = std.mem.eql(u8, &s.name, &name);
        if (!names) {
            wants.clearRetainingCapacity();
            r.wantsOf(r.gpa, s, &wants) catch {};
            for (wants.items) |w| names = names or std.mem.eql(u8, &w.name, &name);
        }
        if (!names) {
            i += 1;
            continue;
        }
        if (r.fetch) |f| f.forget(s.name); // a state that is gone takes its read ahead with it
        r.remove(i);
    }
    return err;
}

/// State `i`'s own file, trailer, and family header checked before kept RAM states go to make room for reading it.
fn present(r: *Rows, i: usize) !void {
    const st = r.states.items[i];
    var buf: [1200]u8 = undefined;
    const p = try file.path(&buf, r.dir, &chain.hex(st.name), ".st", false);
    var o = file.open(p, .state, st.name) catch |err| return if (unavailable(r, err)) unavailableFail(r) else bad(r, st.name, ".st", err);
    defer o.close();
    if (o.trailer.block != r.keying.block or o.trailer.at != st.at) return bad(r, st.name, ".st", error.RowsRead);
    if (r.img.header) |h| @import("rows_header.zig").check(r.dir, st.name, st.at, h) catch |err| {
        if (unavailable(r, err)) return unavailableFail(r);
        return if (headerCorrupt(err)) bad(r, st.name, ".st", err) else err;
    };
}

/// Record a failed cold disk recall for miss/why diagnostics when no longer state resumed.
fn noteDiskRestoreFailed(s: *pc.Store, prompt: []const u32, spans: []const modes.Span, at: u32) void {
    if (s.confidential_keep) return;
    const n = @as(usize, at) + s.rules.lookahead;
    if (at == 0 or n > prompt.len) return;
    s.ring.note(s.salt, prompt[0..n], at, .restore_failed);
    const why = @import("prompt_cache_why.zig");
    s.gone.note(prompt[0..n], at, why.queryKey(s, prompt[0..n], at, spans), .restore_failed);
}

/// A disk state reaching further than `have`, read back into a new RAM entry where that costs less than prefilling.
pub fn recall(s: *pc.Store, prompt: []const u32, born: u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry) ?*pc.Entry {
    if (s.disk) |r| if (r.eviction != null) return @import("prompt_cache_eviction_spill.zig").recall(s, prompt, born, starts, spans, have);
    var before: ?u32 = null;
    const out = attempt(s, prompt, born, starts, spans, have, &before) catch |err| blk: {
        if (err == error.RowsUnavailable) break :blk have;
        break :blk attempt(s, prompt, born, starts, spans, have, &before) catch have; // two failed reads: still the RAM state
    };
    if (before) |failed_at| {
        const resumed: u32 = if (out) |e| e.at else 0;
        if (failed_at > resumed) noteDiskRestoreFailed(s, prompt, spans, failed_at);
    }
    return out;
}

fn failed(before: *?u32, at: u32, err: anyerror, have: ?*pc.Entry) anyerror {
    const retry = before.* == null and err != error.RowsUnavailable;
    before.* = at;
    const then = if (retry) "trying one shorter kept state" else if (have != null) "resuming the shorter state kept in RAM" else "prefilling from the start";
    pc.note("disk restore of {d} tokens failed ({s}); {s}", .{ at, @errorName(err), then });
    return err;
}

fn attempt(s: *pc.Store, prompt: []const u32, born: u32, starts: []const u32, spans: []const modes.Span, have: ?*pc.Entry, before: *?u32) !?*pc.Entry {
    const r = s.disk orelse return have;
    write.reap(r);
    const choice = if (before.*) |at| select.shorter(s, prompt, starts, spans, have, at) else select.choose(s, prompt, starts, spans, have);
    const chosen = choice.restore orelse return have;
    const candidate = r.states.items[chosen];
    if (s.image_frame != 0 or !@import("cache_images.zig").diskSafe(candidate.tokens) or
        !@import("cache_images.zig").equal(&.{}, s.image_query orelse &.{}, @intCast(candidate.tokens.len))) return have;
    const name = candidate.name;
    const fail_at = candidate.at;
    const fail_len = candidate.tokens.len;
    const fail_key = pc.why.queryKey(s, candidate.tokens, fail_at, spans);
    const bytes = r.blankBytes(fail_at);
    if (bytes > s.budget or s.most == 0) return have;
    const promised: @import("prompt_cache_reserve.zig").Room = if (s.reservation_guard) |g| g.promised else .{};
    r.pinned_disk = name;
    defer r.pinned_disk = null;
    if (have) |h| pin.pinEntry(h);
    defer if (have) |h| pin.unpinEntry(h);
    if (!ready(s, fail_at, bytes)) present(r, chosen) catch |err| {
        pc.why.restoreFailed(s, prompt, fail_len, fail_at, fail_key);
        return failed(before, fail_at, err, have);
    }; // nothing goes to make room for a state whose file is gone
    if (r.spill != .off) r.touch(chosen); // the newest: the spills that make room for it push older states off first
    while (!ready(s, candidate.at, bytes)) {
        if (s.family.vtable.trim) |trim| {
            const spare = s.spare();
            trim(s.family.ptr, s.budget -| s.held -| bytes -| promised.bytes);
            if (s.spare() < spare) continue;
        }
        s.remove(pin.victimOthers(s, have, prompt, born, bytes +| promised.bytes, 1 +| promised.slots) orelse return have);
        s.counts.evicted += 1;
    }
    const i = r.find(name) orelse return have; // a spill that made room went past the disk cap and took it
    const st = r.states.items[i];
    const e = s.gpa.create(pc.Entry) catch return have;
    e.* = .{ .tokens = &.{}, .at = st.at, .saved = undefined, .bytes = bytes, .born = born, .used = s.clock, .last = &.{}, .shared = st.shared, .recalled = true };
    var ok = false;
    defer if (!ok) {
        @import("prompt_cache_lifetime.zig").freeTokens(s, e.tokens);
        s.gpa.free(e.decode_spans);
        @import("prompt_cache_lifetime.zig").freeTokens(s, e.last);
        s.gpa.destroy(e);
    };
    e.tokens = s.gpa.dupe(u32, st.tokens) catch return have;
    e.decode_spans = s.gpa.dupe(modes.Span, st.spans) catch return have;
    e.last = s.gpa.dupe(u32, prompt) catch return have;
    e.saved = read(r, i) catch |err| {
        pc.why.restoreFailed(s, prompt, fail_len, fail_at, fail_key);
        return failed(before, fail_at, err, have);
    };
    e.draftable = s.savedDraftable(e.saved);
    if (!s.draftCompatible(e)) {
        s.family.vtable.drop(s.family.ptr, e.saved);
        return have;
    }
    if (s.family.vtable.charged) |f| e.bytes = f(s.family.ptr, e.saved);
    @import("prompt_cache_index.zig").add(s, e) catch {
        s.family.vtable.drop(s.family.ptr, e.saved);
        return have;
    };
    @import("prompt_cache_policy.zig").link(s, e);
    ok = true;
    s.held += e.bytes;
    return e;
}

/// Room in `s` for a read state of `bytes` at `at` without evicting (a handover import makes room the same way).
pub fn ready(s: *const pc.Store, at: u32, bytes: u64) bool {
    const promised: @import("prompt_cache_reserve.zig").Room = if (s.reservation_guard) |g| g.promised else .{};
    if (s.held +| promised.bytes > s.budget or s.entries.items.len +| promised.slots >= s.most) return false;
    const f = s.family.vtable;
    // a pool without trim reads into spare storage that takes the state, as a keep would
    if (f.trim == null) if (f.reuses) |reuses| if (reuses(s.family.ptr, at))
        return promised.bytes == 0 or bytes +| promised.bytes <= s.spare();
    const room = s.budget - s.held - promised.bytes;
    const spare = s.spare();
    return spare <= room and bytes <= room - spare;
}

/// How much of a prompt the server resumes, and from where, with the estimated wait for the rest.
pub const Resume = struct {
    tokens: u32 = 0, // the prompt's tokens
    ram: u32 = 0, // tokens a kept state in RAM covers
    disk: u32 = 0, // tokens a state on disk covers
    disk_bytes: u64 = 0,
    from: enum { ram, disk, none } = .none,
    seconds: f64 = 0, // the estimated wait: the disk read, then prefilling what is left
};

/// Where `prompt`'s next request would resume, read on the engine thread.
pub fn resumable(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span) Resume {
    var out: Resume = .{ .tokens = @intCast(prompt.len) };
    const have = s.find(prompt, starts, spans);
    if (have) |e| out.ram = e.at;
    out.from = if (out.ram > 0) .ram else .none;
    const r = s.disk orelse return finishResume(s, out);
    const chosen = select.choose(s, prompt, starts, spans, have);
    if (chosen.disk) |i| {
        const st = r.states.items[i];
        out.disk = st.at;
        out.disk_bytes = st.own +| st.rows;
    }
    if (chosen.restore != null) {
        out.from = .disk;
        out.seconds = chosen.read_seconds;
    }
    return finishResume(s, out);
}

fn finishResume(s: *const pc.Store, x: Resume) Resume {
    var out = x;
    const start = if (out.from == .disk) out.disk else out.ram;
    const rate = if (s.disk) |r| r.prefill_rate else 0;
    if (select.knownRate(rate)) {
        const total = out.seconds + @as(f64, @floatFromInt(out.tokens -| start)) / rate;
        if (std.math.isFinite(total)) out.seconds = total;
    }
    return out;
}

// Times a read took, in milliseconds: the last, the smoothed and the histogram, and the wall time it landed.
fn noteReadLatency(r: *Rows, ns: i128) void {
    if (ns <= 0) return;
    const ms = @as(f64, @floatFromInt(ns)) / 1e6;
    r.file_io.read_ms_last = ms;
    r.file_io.read_ms_ema = if (r.file_io.read_ms_ema == 0) ms else 0.8 * r.file_io.read_ms_ema + 0.2 * ms;
    r.file_io.read_lat.observe(ms);
    r.file_io.last_read_ms = @import("rows_io.zig").wallMs();
}
