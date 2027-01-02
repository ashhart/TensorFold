//! A queued request's disk state read ahead while other streams run: it waits for the read, then restores from memory.
const std = @import("std");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const exports = @import("lane_export.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const prefetch = @import("rows_prefetch.zig");
const write = @import("rows_write.zig");
const Name = @import("rows_chain.zig").Name;

/// A queued job's read ahead: looked for once while others run, and the disk state it waits for.
pub const Ticket = struct { page_name: ?Name = null, page_looked: bool = false, looked: bool = false, name: ?Name = null, writing: ?Name = null, since: i128 = 0 };

/// Reads no queued request names go; then reads start for queued requests a disk state serves (the lock held).
pub fn queue(h: *LaneHost) void {
    if (h.page_disk) |d| {
        d.sweep(h, pageNamed);
        for (h.queued.items) |job| {
            if (job.fetch.page_looked or job.request.background or !keyed(job.request)) continue;
            job.fetch.page_looked = true;
            const r = job.request;
            var q: @import("prompt_radix.zig").Query = .of(r.cacheKey());
            q.salt = r.cacheSalt();
            q.starts = r.chunks;
            job.fetch.page_name = d.requestName(q);
            d.prefetch(q);
        }
    }
    const store = h.cache orelse return;
    const r = store.disk orelse return;
    if (r.eviction) |worker| {
        worker.sweep(h, named);
        if (prefetch.Limits.fromEnv().reads == 0) return;
        for (h.queued.items) |job| {
            if (job.fetch.looked or job.request.background or !keyed(job.request)) continue;
            const q = job.request;
            job.fetch.name = @import("prompt_cache_eviction_spill.zig").plan(store, readKey(h, store, q), q.chunks, h.spans(q), q.cacheSalt());
            // Startup indexing is asynchronous; a request arriving before it completes may run cold.
            job.fetch.looked = true;
            job.fetch.since = write.nowNs();
        }
        return;
    }
    if (r.fetch) |f| f.sweep(h, named);
    if (h.admitted.items.len == 0) return; // alone: its state is read where it is admitted, as before
    var fetcher: ?*prefetch.Prefetch = null;
    for (h.queued.items) |job| {
        if (job.fetch.looked or job.request.background or !keyed(job.request)) continue; // warm passes read where they run
        const f = fetcher orelse prefetch.ensure(r, h.io, .{ .ctx = h, .call = wake }) orelse return;
        fetcher = f;
        if (!f.on()) return; // TENSORFOLD_RESTORE_PREFETCH=0: nothing is looked up or read here
        write.reap(r);
        const q = job.request;
        const key = readKey(h, store, q);
        if (job.fetch.writing) |name| {
            if (r.worker) |w| if (w.names(name)) {
                if (write.nowNs() - job.fetch.since < f.limits.wait_ns) continue;
                job.fetch.looked = true;
                job.fetch.writing = null;
                continue;
            };
            job.fetch.writing = null;
        } else if (prefetch.writing(store, key, q.chunks, h.spans(q))) |name| {
            job.fetch.writing = name;
            job.fetch.since = write.nowNs();
            continue;
        }
        job.fetch.looked = true;
        job.fetch.name = f.start(r, @import("lane_cache_queue.zig").prefetchChoice(h, job, key) orelse continue);
    }
}

/// Whether queued `job` waits for its read: still going and inside the bound (the lock held).
pub fn held(h: *LaneHost, job: *const Job) bool {
    const r = (h.cache orelse return false).disk orelse return false;
    if (r.eviction) |worker| {
        const name = job.fetch.name orelse return false;
        return write.nowNs() - job.fetch.since < prefetch.Limits.fromEnv().wait_ns and worker.pending(name);
    }
    const f = r.fetch orelse return false;
    if (job.fetch.writing) |name| {
        if (write.nowNs() - job.fetch.since >= f.limits.wait_ns) return false;
        return if (r.worker) |w| w.names(name) else false;
    }
    const name = job.fetch.name orelse return false;
    return f.pendingSince(name, if (job.fetch.since == 0) null else job.fetch.since);
}

/// Stop notifications after engine drain; a blocked read keeps only its private memory.
pub fn stop(h: *LaneHost) void {
    const f = ((h.cache orelse return).disk orelse return).fetch orelse return;
    f.stopAt(write.nowNs());
}

fn pageNamed(ctx: *anyopaque, name: Name) bool {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    for (h.queued.items) |j| if (j.fetch.page_name) |n| if (std.mem.eql(u8, &n, &name)) return true;
    for (h.admitted.items) |j| if (j.fetch.page_name) |n| if (std.mem.eql(u8, &n, &name)) return true;
    return false;
}

fn named(h: *LaneHost, name: Name) bool {
    for (h.queued.items) |j| if (j.fetch.name) |n| if (std.mem.eql(u8, &n, &name)) return true;
    return false;
}

/// The key a queued request's read-ahead uses: the disk state its admission reads first, as `open` looks it up.
fn readKey(h: *LaneHost, store: *pc.Store, q: *const api.Request) []const u32 {
    const key = q.cacheKey(); // `lane_stream.open` looks a handoff up whole, so its cut on disk is read there first
    if (q.handoff == null) return key;
    const at: usize = if (store.find(key, q.chunks, h.spans(q))) |e| e.at else 0;
    return if (at + 1 >= q.prompt.len) exports.resumable(q) else key; // the cut in RAM: below() reads the state below
}

/// A request the host's lookup keys by its tokens alone (no pictures), as `lane_stream.open` looks it up.
fn keyed(r: *const api.Request) bool {
    return r.scope == 0 and r.mongrel_kv == null and !r.promptOnly() and r.prompt_logprobs == null and !r.untaught and r.images.len == 0 and r.audios.len == 0 and r.cacheKey().len > 0;
}

test "mongrelkv: disk fetch skips requests with staged MongrelKV state" {
    const staged: api.mongrelkv.StagedPage = .{ .format = .mkkv, .payload = .{ .mkkv = .{ .n_tokens = 4 } }, .n_tokens = 4 };
    const plain: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 4 };
    const with_mk: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 4, .mongrel_kv = &staged };
    try std.testing.expect(keyed(&plain));
    try std.testing.expect(!keyed(&with_mk));
}

/// A read finished: the engine thread, perhaps idle with every queued request waiting, looks again.
fn wake(ctx: *anyopaque) void {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    h.lock();
    defer h.unlock();
    h.wake.signal(h.io);
}

test {
    _ = @import("lane_host_fetch_test.zig");
}
