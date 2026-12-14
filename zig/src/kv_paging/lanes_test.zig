//! Eight lanes decoding under half the frames they need: attention outputs bit-equal to an unlimited-VRAM run.
const std = @import("std");
const cuda = @import("cuda");
const fake = @import("fake_device.zig");
const rig = @import("rig.zig");
const t = std.testing;
const gpa = t.allocator;

const lanes = 8;
const layers = 4;
const rows = 4; // tokens a page
const row = 16; // bytes a token a layer: k0, k1, v0, v1 as f32
const g = rig.geometry(layers, rows, row);
const lb = g.layerBytes();

/// When lane `i` decodes: lanes start staggered and lanes 2 and 5 pause, so idle and long lanes both exist.
fn decodes(i: usize, step: usize) bool {
    if (step < i * 3) return false;
    if ((i == 2 or i == 5) and step >= 30 and step < 50) return false;
    return true;
}

fn value(lane: usize, token: usize, layer: usize, j: usize) f32 {
    const h = (lane * 7919 + token * 104729 + layer * 1299709 + j * 15485863) % 2003;
    return @as(f32, @floatFromInt(h)) / 1001.0 - 1.0;
}

/// Attention over one lane's gathered rows for one layer, a tile a page with a running max and sum.
fn attend(gathered: []const u8, tokens: usize) [2]f32 {
    const q = [2]f32{ 0.75, -1.25 };
    var m: f32 = -std.math.inf(f32);
    var sum: f32 = 0;
    var acc = [2]f32{ 0, 0 };
    var page: usize = 0;
    while (page * rows < tokens) : (page += 1) {
        const n = @min(rows, tokens - page * rows);
        for (0..n) |r| {
            const x = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, gathered[(page * rows + r) * row ..][0..row]));
            const s = q[0] * x[0] + q[1] * x[1];
            const next = @max(m, s);
            const scale = @exp(m - next);
            const w = @exp(s - next);
            sum = sum * scale + w;
            acc = .{ acc[0] * scale + w * x[2], acc[1] * scale + w * x[3] };
            m = next;
        }
    }
    return .{ acc[0] / sum, acc[1] / sum };
}

const Run = struct {
    r: rig.Rig,
    ids: [lanes]u32 = undefined,
    tokens: [lanes]usize = @splat(0),
    sources: std.ArrayList([]u8) = .empty,
    out: cuda.DeviceBuffer,
    spills: usize = 0,

    fn deinit(run: *Run) void {
        for (run.sources.items) |s| gpa.free(s);
        run.sources.deinit(gpa);
        run.out.free();
        run.r.deinit();
    }

    /// One token for each decoding lane: its rows written into its tail, then every layer's walk read into `out`.
    fn step(run: *Run, n: usize, results: *std.ArrayList([2]f32)) !void {
        const p = run.r.pager;
        var walked: [lanes]u32 = undefined;
        var count: usize = 0;
        for (0..lanes) |i| {
            try p.setActive(run.ids[i], decodes(i, n));
            if (!decodes(i, n)) continue;
            if (run.tokens[i] % rows == 0) _ = p.append(run.ids[i]) catch |e| switch (e) {
                error.HostKvNoFrame => try run.makeRoom(run.ids[i]),
                else => return e,
            };
            const src = try gpa.alloc(u8, layers * row);
            try run.sources.append(gpa, src);
            const tail = try p.tail(run.ids[i]);
            for (0..layers) |l| {
                const x = std.mem.bytesAsSlice(f32, @as([]align(1) u8, src[l * row ..][0..row]));
                for (0..4) |j| x[j] = value(i, run.tokens[i], l, j);
                try run.r.write(tail + l * lb + (run.tokens[i] % rows) * row, src[l * row ..][0..row]);
            }
            run.tokens[i] += 1;
            walked[count] = run.ids[i];
            count += 1;
        }
        if (count == 0) return;
        try p.begin(walked[0..count]);
        var at: usize = 0;
        for (0..layers) |l| {
            const table = try p.layer(@intCast(l));
            for (table) |src| {
                try run.r.read(run.out.ptr + at, src, lb);
                at += lb;
            }
            try p.done(@intCast(l));
        }
        try p.end();
        fake.settle();
        at = 0;
        for (0..layers) |_| for (walked[0..count]) |id| {
            const i = std.mem.indexOfScalar(u32, &run.ids, id).?;
            const pages = p.pages(id).len;
            try results.append(gpa, attend(fake.bytes(run.out.ptr + at, pages * lb), run.tokens[i]));
            at += pages * lb;
        };
    }

    /// Frames ran out: spill the oldest cold pages, wait for the copies, then give `id` its new tail.
    fn makeRoom(run: *Run, id: u32) !void {
        const p = run.r.pager;
        const started = try p.spill(4);
        if (started == 0) return error.TestNoColdPages;
        run.spills += started;
        _ = try p.reap(true);
        _ = try p.append(id);
    }
};

fn simulate(order: fake.Order, frames: usize, host: usize, steps: usize, results: *std.ArrayList([2]f32)) !usize {
    var d = fake.driver();
    defer fake.deinit();
    fake.order = order;
    const plan = if (host == 0) rig.paged(g, frames, 0, 0) else rig.paged(g, frames, host, 1);
    var run: Run = .{ .r = try rig.Rig.init(&d, plan), .out = undefined };
    run.out = cuda.DeviceBuffer.alloc(&d, lanes * frames_needed(steps) * lb * layers) catch |e| {
        run.r.deinit();
        return e;
    };
    defer run.deinit();
    for (&run.ids) |*id| id.* = try run.r.pager.openLane();
    for (0..steps) |n| try run.step(n, results);
    try t.expectEqual(@as(usize, 0), fake.wild);
    const c = run.r.pager.census();
    try t.expect(c.device <= frames);
    return run.spills;
}

fn frames_needed(steps: usize) usize {
    return (steps + rows - 1) / rows;
}

test "eight lanes under half the frames attend bit-equal to an unlimited-VRAM run, in either stream order" {
    const steps = 80;
    var all: usize = 0;
    for (0..lanes) |i| {
        var n: usize = 0;
        for (0..steps) |s| n += @intFromBool(decodes(i, s));
        all += (n + rows - 1) / rows;
    }
    var want: std.ArrayList([2]f32) = .empty;
    defer want.deinit(gpa);
    try t.expectEqual(@as(usize, 0), try simulate(.first_stream_first, all, 0, steps, &want));
    for ([_]fake.Order{ .first_stream_first, .last_stream_first }) |order| {
        var got: std.ArrayList([2]f32) = .empty;
        defer got.deinit(gpa);
        const spilled = try simulate(order, all / 2, all, steps, &got);
        try t.expect(spilled >= all - all / 2); // every page past the frames went to the host at least once
        try t.expectEqual(want.items.len, got.items.len);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.items), std.mem.sliceAsBytes(got.items));
    }
}
