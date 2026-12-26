//! A delete's records in the fact graph, each written to its file at once: when the file cannot be, nothing changes.
const std = @import("std");
const api = @import("engine_api");
const slide_graph = @import("slide_graph.zig");
const answers = @import("slide_answers.zig");
const Graph = slide_graph.Graph;
const Fact = slide_graph.Fact;
const Allocator = std.mem.Allocator;

/// Fact `id` in `state` (a delete's `deleting`, or `learned` again), written; on failure the graph is as it was.
pub fn record(g: *Graph, id: u32, state: slide_graph.State) !void {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const f = g.find(id) orelse return error.NoSuchFact;
    const was = f.state;
    const was_pin = f.pinned;
    errdefer {
        f.state = was;
        f.pinned = was_pin;
    }
    f.state = state;
    if (state == .deleted) f.pinned = false;
    try g.persist();
}

/// A fact deleted on request at `at` (ms), and why: its neurons no longer fire. Written, or nothing changes.
pub fn remove(g: *Graph, id: u32, at: i64, why: []const u8) !void {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const f = g.find(id) orelse return error.NoSuchFact;
    // what can fail before the fact changes is done first; a failed write then puts the whole fact back
    const message = try g.arena.allocator().dupe(u8, why);
    const was = f.*;
    errdefer f.* = was;
    f.state = .deleted;
    f.neurons = &.{};
    f.deleted = at;
    f.message = message;
    f.pinned = false;
    try g.persist();
}

pub const Brief = struct { state: slide_graph.State, pinned: bool };

/// The current state and pin flag of one fact, read under the graph lock.
pub fn brief(g: *Graph, id: u32) ?Brief {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const f = g.find(id) orelse return null;
    return .{ .state = f.state, .pinned = f.pinned };
}

/// Clears only a previously persisted pin on a deleted tombstone, leaving its state deleted; failures keep the pin.
pub fn repairPinnedTombstone(g: *Graph, id: u32) !void {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const f = g.find(id) orelse return error.NoSuchFact;
    if (f.state != .deleted or !f.pinned) return error.FactNotLearned;
    f.pinned = false;
    errdefer f.pinned = true;
    try g.persist();
}

/// Deletes `id` and returns each revived parent in `restored_ids` to learned in one graph write, or none of it.
pub fn removeAndRestore(g: *Graph, id: u32, at: i64, why: []const u8, restored_ids: []const u32, restored_note: []const u8) !void {
    return reconcile(g, id, at, why, restored_ids, restored_note, true);
}

/// Revives replaced parents and optionally marks `id` deleted; with `mark_target` false a newer target state stays.
pub fn reconcile(g: *Graph, id: u32, at: i64, why: []const u8, restored_ids: []const u32, restored_note: []const u8, mark_target: bool) !void {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const target = if (mark_target) g.find(id) else null;
    if (target == null and restored_ids.len == 0) return;
    const a = g.arena.allocator();
    const message = if (target != null) try a.dupe(u8, why) else "";
    const note = if (restored_ids.len > 0) try a.dupe(u8, restored_note) else "";
    const markers = try a.alloc(api.Neuron, restored_ids.len);
    const old = try g.gpa.alloc(Fact, restored_ids.len + 1);
    defer g.gpa.free(old);
    var n: usize = 0;
    if (target) |f| {
        old[n] = f.*;
        n += 1;
    }
    for (restored_ids, 0..) |rid, i| {
        if (rid == 0 or rid == id) continue; // id 0 is the empty sentinel and is never revived
        const f = g.find(rid) orelse continue;
        if (f.state != .replaced) continue; // only a replaced fact is revived, never a deleted one
        if (std.mem.indexOfScalar(u32, restored_ids[0..i], rid) != null) continue;
        old[n] = f.*;
        n += 1;
        markers[i] = .{ .layer = 0, .neuron = @intCast(rid & 0xffff), .key = .reply };
    }
    if (n == 0) return;
    errdefer for (old[0..n]) |f| {
        g.find(f.id).?.* = f;
    };
    for (restored_ids, 0..) |rid, i| {
        if (rid == 0 or rid == id) continue;
        const f = g.find(rid) orelse continue;
        if (f.state != .replaced) continue;
        f.state = .learned;
        f.neurons = markers[i .. i + 1];
        f.deleted = 0;
        f.message = note;
    }
    if (target) |f| {
        f.state = .deleted;
        f.neurons = &.{};
        f.deleted = at;
        f.message = message;
        f.pinned = false;
    }
    try g.persist();
}

/// Selected states written once; a failed allocation, lookup or file write changes none of them.
pub fn recordStates(g: *Graph, ids: []const u32, states: []const slide_graph.State) !void {
    if (ids.len != states.len) return error.BadSelection;
    return update(g, ids, states, null, "");
}

pub fn recordMany(g: *Graph, ids: []const u32, state: slide_graph.State) !void {
    const states = try g.gpa.alloc(slide_graph.State, ids.len);
    defer g.gpa.free(states);
    @memset(states, state);
    try recordStates(g, ids, states);
}

/// Every selected fact marked deleted in one graph write, or every original record restored.
pub fn removeMany(g: *Graph, ids: []const u32, at: i64, why: []const u8) !void {
    const states = try g.gpa.alloc(slide_graph.State, ids.len);
    defer g.gpa.free(states);
    @memset(states, .deleted);
    try update(g, ids, states, at, why);
}

fn update(g: *Graph, ids: []const u32, states: []const slide_graph.State, at: ?i64, why: []const u8) !void {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    const old = try g.gpa.alloc(Fact, ids.len);
    defer g.gpa.free(old);
    for (ids, 0..) |id, i| {
        if (std.mem.indexOfScalar(u32, ids[0..i], id) != null) return error.DuplicateFact;
        old[i] = (g.find(id) orelse return error.NoSuchFact).*;
    }
    const message = if (at != null) try g.arena.allocator().dupe(u8, why) else "";
    errdefer for (old) |f| {
        g.find(f.id).?.* = f;
    };
    for (ids, states) |id, state| {
        const f = g.find(id).?;
        f.state = state;
        if (state == .deleted) f.pinned = false;
        if (at) |when| {
            f.neurons = &.{};
            f.deleted = when;
            f.message = message;
        }
    }
    try g.persist();
}

/// Every fact as it stands, copied into `a`, for reading outside the lock.
pub fn snapshot(g: *Graph, a: Allocator) ![]Fact {
    g.mutex.lockUncancelable(g.io);
    defer g.mutex.unlock(g.io);
    return copyLocked(g, a);
}

/// A copied fact listing while the caller holds the graph lock, shared with its atomic audit view.
pub fn copyLocked(g: *Graph, a: Allocator) ![]Fact {
    const out = try a.alloc(Fact, g.facts.items.len);
    for (g.facts.items, out) |f, *o| {
        o.* = f;
        o.text = try a.dupe(u8, f.text);
        o.message = try a.dupe(u8, f.message);
        o.neurons = try a.dupe(api.Neuron, f.neurons);
        o.answers = try answers.dupe(a, f.answers);
        o.recall = try answers.dupe(a, f.recall);
        if (f.evaluation) |v| o.evaluation = try @import("slide_metrics_store.zig").copy(a, v);
        const qs = try a.alloc([]const u8, f.questions.len);
        for (f.questions, qs) |q, *c| c.* = try a.dupe(u8, q);
        o.questions = qs;
    }
    return out;
}

/// A lesson placed on a neuron a fact left `deleting` lists owns it: that listing drops it (under the lock).
pub fn takeOver(g: *Graph, f: *const Fact, taken: []const api.Neuron) void {
    for (g.facts.items) |*o| {
        // only a delete's neurons go free while the graph still lists them; a learned fact's never do
        if (o.id == f.id or o.state != .deleting or !overlaps(o.neurons, taken)) continue;
        // filtered where the graph's arena holds it: nothing to allocate, so no failure leaves a taken neuron listed
        const own = @constCast(o.neurons);
        var n: usize = 0;
        for (own) |x| if (!overlaps(&.{x}, taken)) {
            own[n] = x;
            n += 1;
        };
        o.neurons = own[0..n];
    }
}

/// Whether a neuron of `xs` sits where one of `ys` does (layer and index).
fn overlaps(xs: []const api.Neuron, ys: []const api.Neuron) bool {
    for (xs) |x| for (ys) |y| if (x.layer == y.layer and x.neuron == y.neuron) return true;
    return false;
}

test "a neuron a lesson takes from a deleting fact leaves its listing even when no memory is left" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var g = Graph.init(failing.allocator(), std.testing.io, null);
    defer g.deinit();
    const id = g.add("My sister is called Ana.", "chat", 100);
    g.mark(id, .learned);
    var many: [4096]api.Neuron = undefined; // a listing larger than an arena block has left
    for (&many, 0..) |*x, i| x.* = .{ .layer = @intCast(i / 64), .neuron = @intCast(i % 64), .key = .reply };
    g.placed(id, &many);
    try g.record(id, .deleting);
    const other = g.add("My dog is called Ginger.", "chat", 101);
    failing.fail_index = failing.alloc_index; // every allocation from here on fails
    const taken = [_]api.Neuron{.{ .layer = 0, .neuron = 0, .key = .reply }};
    takeOver(&g, g.find(other).?, &taken);
    failing.fail_index = std.math.maxInt(usize);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const f = (try g.snapshot(arena.allocator()))[0];
    try std.testing.expectEqual(@as(usize, many.len - 1), f.neurons.len);
    for (f.neurons) |x| try std.testing.expect(!(x.layer == 0 and x.neuron == 0));
}
