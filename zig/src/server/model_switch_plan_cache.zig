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

    /// The planner's answer for `dir` and `stamp`: a copy from the cache when both match, else a fresh `make`.
    pub fn plan(c: *Cache, a: Allocator, io: std.Io, dir: []const u8, key: [32]u8, make: Make, open: api.Open, problem: *[]const u8) anyerror!Answer {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(dir, &digest, .{});
        c.mutex.lockUncancelable(io);
        for (&c.entries) |*e| {
            if (!e.used or !std.mem.eql(u8, &e.dir, &digest) or !std.mem.eql(u8, &e.stamp, &key)) continue;
            const answer: Answer = if (e.plan) |p| .{ .plan = try copyPlan(a, p) } else .{ .refused = try a.dupe(u8, e.problem) };
            c.mutex.unlock(io);
            return answer;
        }
        c.mutex.unlock(io);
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

    fn store(c: *Cache, io: std.Io, digest: [32]u8, key: [32]u8, answer: Answer) !void {
        c.mutex.lockUncancelable(io);
        defer c.mutex.unlock(io);
        // a concurrent miss may have filled the same slot first: keep the first answer
        for (&c.entries) |*e| {
            if (e.used and std.mem.eql(u8, &e.dir, &digest) and std.mem.eql(u8, &e.stamp, &key)) return;
        }
        const slot = &c.entries[c.next % cap];
        c.next +%= 1;
        slot.clear();
        slot.arena = .init(std.heap.smp_allocator);
        const ea = slot.arena.?.allocator();
        switch (answer) {
            .plan => |p| slot.plan = try copyPlan(ea, p),
            .refused => |why| slot.problem = try ea.dupe(u8, why),
        }
        slot.dir = digest;
        slot.stamp = key;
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

/// A folder's identity while unchanged: the checkpoint files' size, mtime and inode, and the directory itself.
pub fn folderStamp(a: Allocator, io: std.Io, dir: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(dir);
    const names = [_][]const u8{ "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json" };
    for (names) |name| {
        h.update(name);
        const path = std.fs.path.join(a, &.{ dir, name }) catch {
            h.update("!oom");
            continue;
        };
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch {
            h.update("missing");
            continue;
        };
        h.update(std.mem.asBytes(&st.size));
        h.update(std.mem.asBytes(&st.mtime.nanoseconds));
        h.update(std.mem.asBytes(&st.inode));
    }
    return h.finalResult();
}
