//! A small fixed cache of a backend plan per candidate folder (#4816): an unchanged folder is not planned again.
const std = @import("std");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

/// The backend planner a cache miss calls, exactly as the switch's own `plan_make`.
pub const Make = *const fn (a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan;

/// The planner's answer: a plan, or the words it refused with.
pub const Answer = union(enum) { plan: api.Plan, refused: []const u8 };

/// One cached folder: its directory digest, its file stamp, and the answer that stamp produced.
const Entry = struct {
    used: bool = false,
    dir: [32]u8 = @splat(0),
    stamp: [32]u8 = @splat(0),
    stored_ns: i64 = 0,
    arena: ?std.heap.ArenaAllocator = null,
    plan: ?api.Plan = null,
    problem: []const u8 = "",
    /// What a cached answer keeps: the scalars and the only strings the switch reads (open dir/type, unavailable).
    fn clear(e: *Entry) void {
        if (e.arena) |*a| a.deinit();
        e.* = .{};
    }
};

/// Four folders is enough for a handful of named targets; a fifth evicts the oldest slot round-robin.
pub const cap = 4;

pub const Cache = struct {
    mutex: std.Io.Mutex = .init,
    entries: [cap]Entry = .{ .{}, .{}, .{}, .{} },
    next: u8 = 0,
    /// How long a verdict stays usable: live free memory moves, so a cached admission is never trusted for long.
    ttl_ns: i64 = 5 * std.time.ns_per_s,
    /// The switch's own allocator, set by its first call, so a cached answer never lands on a process global.
    gpa: ?Allocator = null,

    /// The planner's answer for `dir` and `key`: a copy from the cache when both match and it is fresh, else `make`.
    pub fn plan(c: *Cache, a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, key: [32]u8, make: Make, open: api.Open, problem: *[]const u8) anyerror!Answer {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(dir, &digest, .{});
        c.mutex.lockUncancelable(io);
        if (c.gpa == null) c.gpa = gpa;
        c.mutex.unlock(io);
        if (try c.lookup(io, digest, key, a)) |answer| return answer;
        problem.* = "";
        // the caller's arena owns this answer; the cache keeps its own copy below
        const made = make(a, io, open, problem) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return .{ .refused = if (problem.*.len > 0) try a.dupe(u8, problem.*) else "the candidate's plan could not be computed" },
        };
        const answer: Answer = if (made) |p| .{ .plan = p } else .{ .refused = if (problem.*.len > 0) try a.dupe(u8, problem.*) else "the candidate's plan cannot be established" };
        c.store(io, digest, key, answer) catch {}; // a cache that cannot hold the answer still answered
        return answer;
    }

    fn lookup(c: *Cache, io: std.Io, digest: [32]u8, key: [32]u8, a: Allocator) !?Answer {
        c.mutex.lockUncancelable(io);
        defer c.mutex.unlock(io); // an OOM below must never keep the cache locked
        const now: i64 = @intCast(std.Io.Clock.awake.now(io).toNanoseconds());
        for (&c.entries) |*e| {
            if (!e.used or !std.mem.eql(u8, &e.dir, &digest) or !std.mem.eql(u8, &e.stamp, &key)) continue;
            if (now - e.stored_ns > c.ttl_ns) {
                e.clear(); // free the expired answer so the next store refreshes this slot instead of wedging it
                return null;
            }
            return if (e.plan) |p| .{ .plan = try copyPlan(a, p) } else .{ .refused = try a.dupe(u8, e.problem) };
        }
        return null;
    }

    fn store(c: *Cache, io: std.Io, digest: [32]u8, key: [32]u8, answer: Answer) !void {
        c.mutex.lockUncancelable(io);
        defer c.mutex.unlock(io);
        // a matching slot (a concurrent miss or an expired one) is refreshed in place, not left stale
        for (&c.entries) |*e| {
            if (e.used and std.mem.eql(u8, &e.dir, &digest) and std.mem.eql(u8, &e.stamp, &key))
                return c.fill(e, io, digest, key, answer);
        }
        const slot = &c.entries[c.next % cap];
        c.next +%= 1;
        try c.fill(slot, io, digest, key, answer);
    }

    fn fill(c: *Cache, slot: *Entry, io: std.Io, digest: [32]u8, key: [32]u8, answer: Answer) !void {
        slot.clear();
        slot.arena = .init(c.gpa orelse std.heap.smp_allocator);
        const ea = slot.arena.?.allocator();
        switch (answer) {
            .plan => |p| slot.plan = try copyPlan(ea, p),
            .refused => |why| slot.problem = try ea.dupe(u8, why),
        }
        slot.dir = digest;
        slot.stamp = key;
        slot.stored_ns = @intCast(std.Io.Clock.awake.now(io).toNanoseconds());
        slot.used = true;
    }

    /// Frees every cached answer; `detach` calls it once, before the switch itself goes.
    pub fn deinit(c: *Cache) void {
        for (&c.entries) |*e| e.clear();
    }

    /// Drops every answer: a test that changes the planner's own settings outside a folder edit.
    pub fn reset(c: *Cache) void {
        for (&c.entries) |*e| e.clear();
        c.next = 0;
    }
};

/// The whole key: the folder's files, the process ledger and the resident generation the plan was priced under.
pub fn stamp(a: Allocator, io: std.Io, dir: []const u8, owned: api.Owned, resident: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const files = folderStamp(a, io, dir);
    h.update(&files);
    h.update(std.mem.asBytes(&owned));
    h.update(resident);
    return h.finalResult();
}

/// The plan's scalars and only the strings the switch reads, so a cached copy owns no caller's arena.
fn copyPlan(a: Allocator, p: api.Plan) !api.Plan {
    return .{
        .open = .{
            .dir = try a.dupe(u8, p.open.dir),
            .model_type = try a.dupe(u8, p.open.model_type),
            .tp = p.open.tp,
            .rank = p.open.rank,
            .vision = if (p.open.vision != null) .{} else null,
        },
        .context = p.context,
        .weights = p.weights,
        .device_need = p.device_need,
        .host_need = p.host_need,
        .device = p.device,
        .host = p.host,
        .release = p.release,
        .persistent = p.persistent,
        .unavailable = try a.dupe(u8, p.unavailable),
    };
}

/// A folder's identity while unchanged: the directory itself and every entry's name, size, mtime and inode.
pub fn folderStamp(a: Allocator, io: std.Io, dir: []const u8) [32]u8 {
    _ = a;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(dir);
    const dir_st = std.Io.Dir.cwd().statFile(io, dir, .{}) catch {
        h.update("missing");
        return h.finalResult();
    };
    h.update(std.mem.asBytes(&dir_st.mtime.nanoseconds));
    h.update(std.mem.asBytes(&dir_st.inode));
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch {
        h.update("unreadable");
        return h.finalResult();
    };
    defer d.close(io);
    var it = d.iterate();
    var count: u64 = 0;
    while (it.next(io) catch null) |e| {
        h.update(e.name);
        h.update(std.mem.asBytes(&e.kind));
        const es = d.statFile(io, e.name, .{}) catch {
            h.update("missing");
            continue;
        };
        h.update(std.mem.asBytes(&es.size));
        h.update(std.mem.asBytes(&es.mtime.nanoseconds));
        h.update(std.mem.asBytes(&es.inode));
        count += 1;
    }
    h.update(std.mem.asBytes(&count));
    return h.finalResult();
}
