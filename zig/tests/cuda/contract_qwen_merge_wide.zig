//! TF_QWEN_MERGE_WIDE: tf_q35_attn_merge_wide against tf_q35_attn_merge on the same partials, every byte equal.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const qp = @import("contract_qwen_pages.zig");
const cs = @import("contract_qwen_merge_wide_cases.zig");

const hd = qp.hd;
const max_chunks = cs.max_chunks;
const poison: u16 = 0xffff;
const Case = cs.Case;
const cases = cs.cases;
const rowChunks = cs.rowChunks;

/// A control: last chunk's weight zeroed, a maximum raised, first and last chunk swapped, or 128 threads launched.
const Plant = enum { drop, shift, swap, half };

/// The last live row with two chunks or more: where the controls act, on head 2.
fn target(c: Case) ?usize {
    var t: ?usize = null;
    for (0..cs.live(c)) |r| if (rowChunks(c, r) >= 2) {
        t = r;
    };
    return t;
}

/// The last live row with three chunks or more: its head 3 holds the cancelling sum that the swap control must break.
fn swapTarget(c: Case) ?usize {
    var t: ?usize = null;
    for (0..cs.live(c)) |r| if (rowChunks(c, r) >= 3) {
        t = r;
    };
    return t;
}

const Host = struct { pm: []f32, pl: []f32, po: []f32 };

fn slot(c: Case, r: usize, h: usize) usize {
    return (r * c.heads + h) * max_chunks;
}

/// Random partials, chunks past a row's count included: maxima in [-8, 8), weights in (0, 100], values in [-1, 1).
fn fill(a: std.mem.Allocator, c: Case, seed: u64) !Host {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n = c.rows * c.heads * max_chunks;
    const h: Host = .{ .pm = try a.alloc(f32, n), .pl = try a.alloc(f32, n), .po = try a.alloc(f32, n * hd) };
    for (h.pm) |*x| x.* = rng.float(f32) * 16 - 8;
    for (h.pl) |*x| x.* = 100 * (1 - rng.float(f32));
    for (h.po) |*x| x.* = rng.float(f32) * 2 - 1;
    for (0..c.rows) |r| {
        const nch = rowChunks(c, r);
        if (c.weights == .sparse) for (0..c.heads) |hh| for (0..nch) |k| {
            const x = rng.float(f32);
            if (x >= 0.35) continue;
            const i = slot(c, r, hh) + k;
            h.pl[i] = if (x < 0.1) -1.0 else 0.0;
            h.pm[i] = if (x < 0.05) -std.math.inf(f32) else if (x < 0.08) std.math.nan(f32) else h.pm[i];
        };
        if (c.weights == .sparse and r == 0) for (0..nch) |k| {
            h.pl[slot(c, r, 0) + k] = 0;
        };
        if (c.weights == .sparse and r == 1) for (0..nch - 1) |k| {
            h.pl[slot(c, r, 1) + k] = 0;
        };
    }
    if (target(c)) |t| {
        const nch = rowChunks(c, t);
        const at = slot(c, t, 2);
        h.pl[at] = 50;
        h.pm[at] = 0;
        h.pl[at + nch - 1] = 50;
        h.pm[at + nch - 1] = 9; // past every other maximum, so the last chunk leads
    }
    if (swapTarget(c)) |t| {
        // equal weights, and value 0 of 1, 2^25, 0 ..., -2^25: in chunk order 0, with the first and last swapped 1
        const nch = rowChunks(c, t);
        const at = slot(c, t, 3);
        for (0..nch) |k| {
            h.pm[at + k] = 0;
            h.pl[at + k] = 1;
            h.po[(at + k) * hd] = if (k == 0) 1 else if (k == 1) 33554432 else if (k == nch - 1) -33554432 else 0;
        }
    }
    return h;
}

/// The merge's launch over `c`'s heads and rows.
fn merge(s: cuda.Stream, f: cuda.Function, threads: u32, c: Case, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |x| a.add(x);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(c.heads), .y = @intCast(c.rows) }, .block = .{ .x = threads } }, s, &a);
}

fn swapChunks(c: Case, h: Host) void {
    for (0..c.rows) |r| {
        const nch = rowChunks(c, r);
        if (nch < 2) continue;
        for (0..c.heads) |hh| {
            const i = slot(c, r, hh);
            std.mem.swap(f32, &h.pm[i], &h.pm[i + nch - 1]);
            std.mem.swap(f32, &h.pl[i], &h.pl[i + nch - 1]);
            for (0..hd) |d| std.mem.swap(f32, &h.po[i * hd + d], &h.po[(i + nch - 1) * hd + d]);
        }
    }
}

/// How many bf16 words of `x` and `y` differ.
fn differ(x: []const u8, y: []const u8) usize {
    var n: usize = 0;
    for (std.mem.bytesAsSlice(u16, x), std.mem.bytesAsSlice(u16, y)) |p, q| n += @intFromBool(p != q);
    return n;
}

const Red = struct { drop: bool = false, shift: bool = false, swap: bool = false, half: bool = false };

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen35);
    defer mod.unload();
    const warp = try mod.function("tf_q35_attn_merge");
    const wide = try mod.function("tf_q35_attn_merge_wide");
    var seen: [max_chunks + 1]bool = @splat(false);
    var red: Red = .{};
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var rig = rig_.Rig{ .gpu = gpu, .s = s };
        defer rig.deinit();
        const geo: qp.Geo = .{ .hid = 0, .nk = 0, .nv = 0, .qh = @intCast(c.heads), .kvh = qp.kv_heads, .nl = 0 };
        const h = try fill(a, c, 0x3e4ae + ci);
        const segs = try a.alloc(qp.Seg, c.lens.len);
        for (segs, c.lens) |*sg, len| sg.* = .{ .kv = 0, .cap = @intCast(len + 4), .len = @intCast(len), .row0 = 0, .rows = 1 };
        const rowseg = try a.alloc(i32, c.rows);
        const rowanc = try a.alloc(qp.Ancestor, c.rows);
        for (0..c.rows) |r| {
            rowseg[r] = @intCast(r % c.lens.len);
            rowanc[r] = .{ .bits = 0, .depth = @intCast(r % 3), .chain = 1 };
            seen[rowChunks(c, r)] = true;
        }
        const counts = [5]c_int{ 0, 0, @intCast(c.live orelse 0), 0, 0 }; // chunks, width, rows, windows, recorded
        const pm = try rig.input(std.mem.sliceAsBytes(h.pm));
        const pl = try rig.input(std.mem.sliceAsBytes(h.pl));
        const po = try rig.input(std.mem.sliceAsBytes(h.po));
        const segs_d = try rig.input(std.mem.sliceAsBytes(segs));
        const rowseg_d = try rig.input(std.mem.sliceAsBytes(rowseg));
        const rowanc_d = try rig.input(std.mem.sliceAsBytes(rowanc));
        const p: u64 = if (c.live != null) try rig.input(std.mem.sliceAsBytes(&counts)) else 0;
        const live = cs.live(c);
        const bytes = c.rows * c.heads * hd * 2;
        const live_bytes = live * c.heads * hd * 2;
        const want = try rig.output(bytes);
        const got = try rig.output(bytes);
        const before = try a.dupe(u8, try rig.inputBytes());
        try merge(s, warp, 32, c, .{ geo, pm, pl, po, segs_d, rowseg_d, rowanc_d, p, want });
        const old = try a.dupe(u8, try rig.bytes(want, bytes));
        for (std.mem.bytesAsSlice(u16, old[0..live_bytes])) |x| {
            try check.expect(x != poison, "qwen35 merge wide: the warp merge left a live value unwritten ({d} rows, case {d})", .{ c.rows, ci });
        }
        try merge(s, wide, 256, c, .{ geo, pm, pl, po, segs_d, rowseg_d, rowanc_d, p, got });
        const first = try rig.bytes(got, bytes);
        try check.sameBytes("qwen35 merge wide: outputs against the warp merge", first, old);
        // the rows past the device count: no block of either kernel wrote them, so every byte is still the fill
        for (first[live_bytes..]) |x| try check.expect(x == 0xff, "qwen35 merge wide: a row past the device count was written ({d} rows, {d} live, case {d})", .{ c.rows, live, ci });
        // a second launch into the first one's output: the same bytes again
        try merge(s, wide, 256, c, .{ geo, pm, pl, po, segs_d, rowseg_d, rowanc_d, p, got });
        try check.sameBytes("qwen35 merge wide: a repeat", try rig.bytes(got, bytes), old);
        if (target(c)) |t| {
            const pm_p = try rig.scratch(h.pm.len * 4);
            const pl_p = try rig.scratch(h.pl.len * 4);
            const swaps = swapTarget(c) != null and c.rows < 33; // the values are copied for the small cases only
            const po_p = try rig.scratch(if (swaps) h.po.len * 4 else 0);
            for ([_]Plant{ .drop, .shift, .swap, .half }) |plant| {
                if (plant == .swap and !swaps) continue;
                const m = try a.dupe(f32, h.pm);
                const l = try a.dupe(f32, h.pl);
                const o = if (plant == .swap) try a.dupe(f32, h.po) else h.po;
                const nch = rowChunks(c, t);
                switch (plant) {
                    .drop => l[slot(c, t, 2) + nch - 1] = 0,
                    .shift => m[slot(c, t, 2)] = 9,
                    .swap => swapChunks(c, .{ .pm = m, .pl = l, .po = o }),
                    .half => {},
                }
                try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = pm_p, .len = m.len * 4 }).upload(0, std.mem.sliceAsBytes(m));
                try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = pl_p, .len = l.len * 4 }).upload(0, std.mem.sliceAsBytes(l));
                if (plant == .swap) try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = po_p, .len = o.len * 4 }).upload(0, std.mem.sliceAsBytes(o));
                const out = try rig.output(bytes);
                try merge(s, wide, if (plant == .half) 128 else 256, c, .{ geo, pm_p, pl_p, if (plant == .swap) po_p else po, segs_d, rowseg_d, rowanc_d, p, out });
                const n = differ(try rig.bytes(out, bytes), old);
                try check.expect(n > 0, "qwen35 merge wide: a planted {t} still gave the warp merge's bytes (control missed, {d} rows, case {d})", .{ plant, c.rows, ci });
                switch (plant) {
                    .drop => red.drop = red.drop or n > 0,
                    .shift => red.shift = red.shift or n > 0,
                    .swap => red.swap = red.swap or n > 0,
                    .half => red.half = red.half or n > 0,
                }
            }
        }
        try check.expect(try rig.intact() and !rig.overlap() and std.mem.eql(u8, before, try rig.inputBytes()), "qwen35 merge wide: a launch changed an input or guard", .{});
        std.debug.print("PASS qwen35 merge wide {t}: {d} heads, {d} rows ({d} live), streams of {any} keys: every byte of the warp merge twice, guards\n", .{ c.weights, c.heads, c.rows, live, c.lens });
    }
    for ([_]usize{ 1, 2, 63, 64 }) |n| try check.expect(seen[n], "qwen35 merge wide: no row had {d} chunks", .{n});
    try check.expect(red.drop and red.shift and red.swap and red.half, "qwen35 merge wide: a control never fired", .{});
    std.debug.print("PASS qwen35 merge wide: controls RED as planted (last chunk dropped, a maximum raised, first and last chunk swapped, 128 threads)\n", .{});
}
