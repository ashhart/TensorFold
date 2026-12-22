//! A decode step recorded once per shape as a Level Zero graph and replayed: one graph for all of a step's launches.
const std = @import("std");
const xpu = @import("xpu");
const ze = xpu.ze;

/// The tap copies baked into a call: where the rows go, and each chain's slot and rows (the copies' sizes).
pub const Taps = struct { base: u64, plane: usize, rows: u32, visits: [3]u32, chains: u32, slots: [8]u8, lens: [8]u8 };

/// What the launches of a call are baked from: its rows' shape, head, taps and the chunk strides of its grids.
pub const Key = struct {
    taps: ?Taps,
    rows: u32,
    streams: u32,
    tiles: u32,
    max_rows: u32,
    heads: u32,
    head0: u32,
    record: bool,
    global_stride: u32,
    sliding_stride: u32,
};

const Fns = struct {
    begin: *const fn (ze.H, ?*const anyopaque) callconv(.c) u32,
    end: *const fn (ze.H, ?*const anyopaque, *ze.H) callconv(.c) u32,
    instantiate: *const fn (ze.H, ?*const anyopaque, *ze.H) callconv(.c) u32,
    append: *const fn (ze.H, ze.H, ?*const anyopaque, ze.H, u32, ?[*]ze.H) callconv(.c) u32,
    destroy_graph: *const fn (ze.H) callconv(.c) u32,
    destroy_exec: *const fn (ze.H) callconv(.c) u32,
    capturing: *const fn (ze.H) callconv(.c) u32,
};

/// zeCommandListIsGraphCaptureEnabledExt's answer when the list records nothing.
const query_false: u32 = 0x78000023;

/// `dead`: the driver refused this shape's graph once; it is queued launch by launch from then on.
const Entry = struct { key: Key, seen: u32 = 0, graph: ze.H = null, exec: ze.H = null, used: u64 = 0, dead: bool = false };

/// Shapes kept; the least recently played is dropped for a new one.
const max_entries = 48;

/// One stream's graphs: the process serves one card with one list, any other list plays nothing.
var fns: ?Fns = null;
var tried = false;
var bound: ze.H = null;
var entries: [max_entries]Entry = undefined;
var count: usize = 0;
var tick: u64 = 0;
var open: ?usize = null; // the entry being captured
var stuck = false; // a capture that would not end: the list may still record instead of running
/// Graphs captured and replays appended since the process started: what a driver reads to see replay fire.
pub var captured: u64 = 0;
pub var played: u64 = 0;
/// False: every call is queued launch by launch (a driver's queued half of a queued-against-replayed comparison).
pub var enabled = true;

fn load(s: xpu.Stream) ?Fns {
    if (tried) return fns;
    tried = true;
    var lib = s.ctx.d.lib;
    fns = .{
        .begin = lib.lookup(@FieldType(Fns, "begin"), "zeCommandListBeginGraphCaptureExt") orelse return null,
        .end = lib.lookup(@FieldType(Fns, "end"), "zeCommandListEndGraphCaptureExt") orelse return null,
        .instantiate = lib.lookup(@FieldType(Fns, "instantiate"), "zeGraphInstantiateExt") orelse return null,
        .append = lib.lookup(@FieldType(Fns, "append"), "zeCommandListAppendGraphExt") orelse return null,
        .destroy_graph = lib.lookup(@FieldType(Fns, "destroy_graph"), "zeGraphDestroyExt") orelse return null,
        .destroy_exec = lib.lookup(@FieldType(Fns, "destroy_exec"), "zeExecutableGraphDestroyExt") orelse return null,
        .capturing = lib.lookup(@FieldType(Fns, "capturing"), "zeCommandListIsGraphCaptureEnabledExt") orelse return null,
    };
    return fns;
}

fn usable(s: xpu.Stream) ?Fns {
    if (!enabled) return null;
    const f = load(s) orelse return null;
    if (bound == null) bound = s.list;
    return if (bound == s.list) f else null;
}

/// Every call starts here: once a capture would not end, the list runs nothing it is given and each call fails.
pub fn healthy() !void {
    if (stuck) return error.GraphCaptureStuck;
}

/// After a failed end: a list still capturing, or one that cannot say, would swallow every later launch.
fn checkEnded(f: Fns, s: xpu.Stream) void {
    if (f.capturing(s.list) != query_false) stuck = true;
}

fn find(key: Key) ?usize {
    for (entries[0..count], 0..) |e, i| if (std.meta.eql(e.key, key)) return i;
    return null;
}

fn destroy(f: Fns, e: *Entry) void {
    if (e.exec != null) _ = f.destroy_exec(e.exec);
    if (e.graph != null) _ = f.destroy_graph(e.graph);
    e.exec = null;
    e.graph = null;
}

/// Replays the graph of `key` when there is one; false when the call has to be queued launch by launch.
pub fn play(s: xpu.Stream, key: Key) !bool {
    const f = usable(s) orelse return false;
    const i = find(key) orelse return false;
    if (entries[i].exec == null) return false;
    tick += 1;
    entries[i].used = tick;
    try s.ctx.d.check(f.append(s.list, entries[i].exec, null, null, 0, null), "zeCommandListAppendGraphExt");
    played += 1;
    return true;
}

/// Starts capturing the launches that follow when `key` was seen before; true: capture, then `finish` or `drop`.
pub fn record(s: xpu.Stream, key: Key) bool {
    const f = usable(s) orelse return false;
    if (open != null) return false;
    const i = find(key) orelse blk: {
        if (count == max_entries) {
            var old: usize = 0;
            for (entries[0..count], 0..) |e, j| {
                if (e.used < entries[old].used) old = j;
            }
            destroy(f, &entries[old]);
            entries[old] = entries[count - 1];
            count -= 1;
        }
        entries[count] = .{ .key = key };
        count += 1;
        break :blk count - 1;
    };
    if (entries[i].dead) return false;
    entries[i].seen += 1;
    if (entries[i].seen < 2) return false;
    if (f.begin(s.list, null) != 0) return false;
    open = i;
    return true;
}

/// Ends the capture and queues the graph once; false: refused, queue the launches; an error: the list is unknown.
pub fn finish(s: xpu.Stream) !bool {
    const f = fns.?;
    const i = open.?;
    open = null;
    var e = &entries[i];
    if (f.end(s.list, null, &e.graph) != 0) {
        e.graph = null;
        e.dead = true;
        checkEnded(f, s);
        return if (stuck) error.GraphCaptureStuck else error.GraphCaptureDidNotEnd;
    }
    if (f.instantiate(e.graph, null, &e.exec) != 0) {
        destroy(f, e);
        e.dead = true;
        return false;
    }
    tick += 1;
    e.used = tick;
    s.ctx.d.check(f.append(s.list, e.exec, null, null, 0, null), "zeCommandListAppendGraphExt") catch |err| {
        destroy(f, e);
        e.dead = true;
        return err;
    };
    captured += 1;
    return true;
}

/// Leaves a capture that failed midway: what was recorded is thrown away.
pub fn drop(s: xpu.Stream) void {
    const f = fns orelse return;
    const i = open orelse return;
    open = null;
    var g: ze.H = null;
    if (f.end(s.list, null, &g) != 0) checkEnded(f, s) else if (g != null) _ = f.destroy_graph(g);
    entries[i].seen = 0;
}

/// Destroys every graph before the card's context goes, and forgets the driver: a later open looks it up again.
pub fn release(s: xpu.Stream) void {
    if (bound != null and bound != s.list) return;
    if (fns) |f| for (entries[0..count]) |*e| destroy(f, e);
    count = 0;
    bound = null;
    open = null;
    stuck = false;
    fns = null;
    tried = false;
}
