//! Bit-exact compact CUDA QSA history storage tests: savings, round-trip, snapshots, rewind, replay and controls.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const layout = @import("state_layout.zig");
const admission = @import("native_admission.zig");
const qsa = @import("cuda_attention.zig");
const compact = @import("cuda_qsa_compact.zig");
const snap_mod = @import("snapshot.zig");
const sim = @import("cuda_qsa_compact_sim.zig");

const State = sim.State;
const Snap = snap_mod.Snapshot(sim.SimBackend);

fn makeConfig(ratio: usize, budget: usize, cap: usize) !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &p);
    c.layers = 1;
    c.kinds[0] = .indexed_attention;
    c.ple[0] = false;
    c.ple_count = 0;
    c.vocab = 64;
    c.context = cap;
    c.heads = 2;
    c.kv_heads = 1;
    c.head_dim = 256;
    c.index_heads = 2;
    c.index_dim = 128;
    c.index_budget = budget;
    c.index_ratio = ratio;
    c.rotary = 64;
    return c;
}

/// Deterministic projections with deliberate tied indexer keys so tie-breaking is exercised on every sparse step.
fn fillProjections(g: qsa.Geometry, start: usize, rows: usize, out: []align(16) u8) void {
    const pw = g.projectionWidth();
    const vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out));
    const ik_col = pw - g.index_dim;
    for (0..rows) |r| {
        const pos = start + r;
        const row = vals[r * pw ..][0..pw];
        for (0..ik_col) |col| {
            const mix = (pos * 131 + col * 17 + (pos ^ col) * 7) % 1024;
            const f: f32 = (@as(f32, @floatFromInt(mix)) - 512.0) / 512.0;
            row[col] = sim.f32ToBf(f);
        }
        const tie_group = pos / g.ratio;
        const mirror = if (tie_group % 3 == 2) tie_group - 1 else tie_group;
        const offset_in_block = pos % g.ratio;
        for (0..g.index_dim) |d| {
            const sym_pos = mirror * g.ratio + offset_in_block;
            const mix = (sym_pos * 97 + d * 29 + 13) % 512;
            const f: f32 = (@as(f32, @floatFromInt(mix)) - 256.0) / 256.0;
            row[ik_col + d] = sim.f32ToBf(f);
        }
    }
}

fn stepPair(
    d: *const sim.SimCuda.Driver,
    b: *sim.SimBackend,
    w: sim.Weights,
    g: qsa.Geometry,
    full: *State,
    comp: *State,
    tokens: []const u32,
    last_only: bool,
    keep_count: ?usize,
    gate: bool,
) !void {
    const rows = tokens.len;
    const proj = try a.alignedAlloc(u8, .@"16", rows * g.projectionWidth() * 2);
    defer a.free(proj);
    try full.beginMode(rows, last_only);
    try comp.beginMode(rows, last_only);
    fillProjections(g, full.base_pos, rows, proj);
    const out_full = try sim.runStep(a, d, b, w, g, full, 0, proj, rows, gate, null);
    defer out_full.deinit(a);
    const out_comp = try sim.runStep(a, d, b, w, g, comp, 0, proj, rows, gate, null);
    defer out_comp.deinit(a);
    try t.expectEqualSlices(u16, out_full.out, out_comp.out);
    try t.expectEqualSlices(f32, out_full.scores, out_comp.scores);
    try t.expectEqualSlices(i32, out_full.ids, out_comp.ids);
    try t.expectEqualSlices(i32, out_full.nkr, out_comp.nkr);
    try t.expectEqualSlices(i32, out_full.spr, out_comp.spr);
    try full.captured(0);
    try comp.captured(0);
    try full.advanced(tokens);
    try comp.advanced(tokens);
    if (keep_count) |k| {
        try full.keep(k);
        try comp.keep(k);
    } else {
        try full.abort();
        try comp.abort();
    }
    try assertStateParity(g, full, comp);
}

fn assertStateParity(g: qsa.Geometry, full: *const State, comp: *const State) !void {
    try t.expectEqual(full.pos, comp.pos);
    const lf = full.layout.layers[0];
    const lc = comp.layout.layers[0];
    const kv_bytes = full.pos * g.kv * 256 * 2;
    const kf = try full.kv(lf.key);
    const kc = try comp.kv(lc.key);
    try t.expectEqualSlices(u8, kf.buffer[kf.offset..][0..kv_bytes], kc.buffer[kc.offset..][0..kv_bytes]);
    const vf = try full.kv(lf.value);
    const vc = try comp.kv(lc.value);
    try t.expectEqualSlices(u8, vf.buffer[vf.offset..][0..kv_bytes], vc.buffer[vc.offset..][0..kv_bytes]);
    const pool_bytes = (full.pos / g.ratio) * g.index_dim * 2;
    const pf = try full.kv(lf.pooled);
    const pc = try comp.kv(lc.pooled);
    try t.expectEqualSlices(u8, pf.buffer[pf.offset..][0..pool_bytes], pc.buffer[pc.offset..][0..pool_bytes]);
    if (g.ratio > 1) {
        const tail_rows = full.pos % g.ratio;
        const row_bytes = g.index_dim * 2;
        const base_tok = (full.pos / g.ratio) * g.ratio;
        const raw_f = try full.kv(lf.index);
        const tail_c = try comp.current(lc.index);
        try t.expectEqualSlices(u8, raw_f.buffer[raw_f.offset + base_tok * row_bytes ..][0 .. tail_rows * row_bytes], tail_c.buffer[tail_c.offset..][0 .. tail_rows * row_bytes]);
        for (tail_c.buffer[tail_c.offset + tail_rows * row_bytes ..][0 .. tail_c.len - tail_rows * row_bytes]) |byte| {
            try t.expectEqual(@as(u8, 0), byte);
        }
    }
}

test "Qwen4 CUDA QSA compact: exact byte accounting, alignment, ratio=1 and 4K..1M per-session savings" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/ultra-pinned.json"), &p);
    defer c.deinit();
    const g = try qsa.Geometry.of(&c, &p);
    try t.expectEqual(@as(usize, 1024), try compact.stageBytes(g, 1));
    try t.expectEqual(@as(usize, 4864), try compact.stageBytes(g, 16));
    try t.expectEqual(@as(usize, 525056), try compact.stageBytes(g, 2048));
    try t.expectEqual(@as(usize, 2097920), try compact.stageBytes(g, 8192));
    for ([_]usize{ 4096, 32768, 65536, 131072, 262144, 1048576 }) |cap| {
        const full = try layout.Layout.of(&c, cap);
        const comp = try layout.Layout.ofCompact(&c, cap);
        try t.expect(!full.compact_index and comp.compact_index);
        try t.expectEqual(@as(usize, 7680), comp.state_bytes - full.state_bytes);
        try t.expectEqual(cap * 2560, full.kv_bytes - comp.kv_bytes);
        const full_dev = try full.deviceBytes(admission.serving_window);
        const comp_dev = try comp.deviceBytes(admission.serving_window);
        try t.expectEqual(cap * 2560 - 138240, full_dev - comp_dev);
        const full_snap = try full.savedBytes(&c, cap);
        const comp_snap = try comp.savedBytes(&c, cap);
        try t.expectEqual(cap * 2560 - 7680, full_snap - comp_snap);
        for (comp.layers[0..c.layers]) |layer| {
            const state_ranges = [_]layout.Range{ layer.conv, layer.recurrent, layer.ple, layer.index };
            const kv_ranges = [_]layout.Range{ layer.key, layer.value, layer.pooled };
            for ([_][]const layout.Range{ &state_ranges, &kv_ranges }) |ranges| {
                for (ranges, 0..) |x, i| {
                    if (x.bytes != 0) try t.expectEqual(@as(usize, 0), x.offset % 16);
                    for (ranges[i + 1 ..]) |y| {
                        if (x.bytes == 0 or y.bytes == 0) continue;
                        try t.expect(x.offset + x.bytes <= y.offset or y.offset + y.bytes <= x.offset);
                    }
                }
            }
        }
    }
    var c1 = try makeConfig(1, 4, 64);
    defer c1.deinit();
    const l1 = try layout.Layout.ofCompact(&c1, 64);
    try t.expectEqual(@as(usize, 0), l1.layers[0].index.bytes);
    try t.expectEqual(@as(usize, 0), l1.state_bytes);
}

test "Qwen4 CUDA QSA compact: bit-exact pooling, ties, partial blocks and page boundaries across ratios" {
    var d: sim.SimCuda.Driver = .{};
    var b: sim.SimBackend = .{ .a = a };
    const configs = [_]struct { ratio: usize, budget: usize, cap: usize, chunks: []const usize }{
        .{ .ratio = 1, .budget = 4, .cap = 32, .chunks = &.{ 1, 3, 2, 5, 1, 4 } },
        .{ .ratio = 2, .budget = 4, .cap = 32, .chunks = &.{ 1, 2, 3, 1, 4, 5, 2 } },
        .{ .ratio = 4, .budget = 8, .cap = 280, .chunks = &.{ 1, 2, 3, 5, 1, 4, 7, 232, 3, 2, 1 } },
        .{ .ratio = 8, .budget = 16, .cap = 64, .chunks = &.{ 3, 5, 1, 7, 8, 9, 2, 6 } },
    };
    var toks: [280]u32 = undefined;
    for (&toks, 0..) |*v, i| v.* = @intCast(i % 63);
    for (configs) |spec| {
        var c = try makeConfig(spec.ratio, spec.budget, spec.cap);
        defer c.deinit();
        var p: cfg.Problem = .{};
        const g = try qsa.Geometry.of(&c, &p);
        const w = try sim.Weights.init(a, g);
        defer w.deinit(a);
        var full = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, spec.cap), 16, std.math.maxInt(u64));
        defer full.close() catch unreachable;
        var comp = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, spec.cap), 16, std.math.maxInt(u64));
        defer comp.close() catch unreachable;
        try full.reset();
        try comp.reset();
        var at: usize = 0;
        for (spec.chunks, 0..) |len, i| {
            const last_only = len > 16;
            try stepPair(&d, &b, w, g, &full, &comp, toks[at..][0..len], last_only, len, i % 2 == 0);
            at += len;
        }
        var single_full = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, spec.cap), 16, std.math.maxInt(u64));
        defer single_full.close() catch unreachable;
        var single_comp = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, spec.cap), 16, std.math.maxInt(u64));
        defer single_comp.close() catch unreachable;
        try single_full.reset();
        try single_comp.reset();
        try stepPair(&d, &b, w, g, &single_full, &single_comp, toks[0..at], true, at, false);
        try assertStateParity(g, &full, &single_comp);
    }
    try t.expectEqual(@as(usize, 0), b.live);
}

test "Qwen4 CUDA QSA compact: speculative keep, abort, reset reuse and concurrent streams stay bit-exact" {
    var d: sim.SimCuda.Driver = .{};
    var b: sim.SimBackend = .{ .a = a };
    var c = try makeConfig(4, 8, 64);
    defer c.deinit();
    var p: cfg.Problem = .{};
    const g = try qsa.Geometry.of(&c, &p);
    const w = try sim.Weights.init(a, g);
    defer w.deinit(a);
    {
        var fa = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, 64), 8, std.math.maxInt(u64));
        defer fa.close() catch unreachable;
        var ca = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
        defer ca.close() catch unreachable;
        var fb = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, 64), 8, std.math.maxInt(u64));
        defer fb.close() catch unreachable;
        var cb = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
        defer cb.close() catch unreachable;
        for (0..2) |_| {
            try fa.reset();
            try ca.reset();
            try fb.reset();
            try cb.reset();
            try stepPair(&d, &b, w, g, &fa, &ca, &.{ 1, 2, 3, 4, 5 }, false, 5, false);
            try stepPair(&d, &b, w, g, &fb, &cb, &.{ 9, 8, 7 }, false, 3, false);
            for ([_]usize{ 0, 1, 2, 3, 4, 5 }) |keep_n| {
                try stepPair(&d, &b, w, g, &fa, &ca, &.{ 11, 12, 13, 14, 15 }, false, keep_n, false);
                try assertStateParity(g, &fb, &cb);
            }
            try stepPair(&d, &b, w, g, &fa, &ca, &.{ 21, 22, 23, 24, 25 }, false, null, false);
            try stepPair(&d, &b, w, g, &fb, &cb, &.{ 31, 32, 33, 34 }, false, 2, true);
            try stepPair(&d, &b, w, g, &fa, &ca, &.{ 41, 42, 43 }, false, 3, true);
            try stepPair(&d, &b, w, g, &fb, &cb, &.{ 51, 52, 53, 54, 55 }, false, null, false);
            try stepPair(&d, &b, w, g, &fb, &cb, &.{ 56, 57, 58 }, false, 3, false);
        }
    }
    try t.expectEqual(@as(usize, 0), b.live);
}

test "Qwen4 CUDA QSA compact: cross-capacity snapshots, layout refusal, rewind and capture guards" {
    var d: sim.SimCuda.Driver = .{};
    var b: sim.SimBackend = .{ .a = a };
    var c = try makeConfig(4, 8, 64);
    defer c.deinit();
    var p: cfg.Problem = .{};
    const g = try qsa.Geometry.of(&c, &p);
    const w = try sim.Weights.init(a, g);
    defer w.deinit(a);
    var cold_full = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, 64), 8, std.math.maxInt(u64));
    defer cold_full.close() catch unreachable;
    var cold_comp = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
    defer cold_comp.close() catch unreachable;
    var src = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 32), 8, std.math.maxInt(u64));
    defer src.close() catch unreachable;
    var dst = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
    defer dst.close() catch unreachable;
    var toks: [24]u32 = undefined;
    for (&toks, 0..) |*v, i| v.* = @intCast(1 + i);
    try cold_full.reset();
    try cold_comp.reset();
    try stepPair(&d, &b, w, g, &cold_full, &cold_comp, &toks, true, toks.len, false);
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 13, 19 }) |cut| {
        try src.reset();
        try dst.reset();
        if (cut > 0) {
            try cold_full.reset();
            try stepPair(&d, &b, w, g, &cold_full, &src, toks[0..cut], true, cut, false);
        }
        var snap = try Snap.open(a, &src, @splat(9), try Snap.charge(&src));
        defer snap.close() catch unreachable;
        try snap.capture(&src, @splat(9));
        const before_copies = b.copies;
        try t.expectError(error.Qwen4SnapshotLayout, snap.restore(&cold_full, @splat(9)));
        try t.expectEqual(before_copies, b.copies);
        try snap.restore(&dst, @splat(9));
        try cold_full.reset();
        if (cut > 0) {
            var tmp_comp = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
            defer tmp_comp.close() catch unreachable;
            try tmp_comp.reset();
            try stepPair(&d, &b, w, g, &cold_full, &tmp_comp, toks[0..cut], true, cut, false);
        }
        try stepPair(&d, &b, w, g, &cold_full, &dst, toks[cut..], true, toks.len - cut, false);
        try assertStateParity(g, &cold_full, &dst);
    }
    var full_snap = try Snap.open(a, &cold_full, @splat(3), try Snap.charge(&cold_full));
    defer full_snap.close() catch unreachable;
    try full_snap.capture(&cold_full, @splat(3));
    const copies_before = b.copies;
    try t.expectError(error.Qwen4SnapshotLayout, full_snap.restore(&dst, @splat(3)));
    try t.expectEqual(copies_before, b.copies);
    try src.reset();
    try cold_full.reset();
    try stepPair(&d, &b, w, g, &cold_full, &src, toks[0..10], true, 10, false);
    const tail_before = try a.dupe(u8, (try src.current(src.layout.layers[0].index)).buffer[(try src.current(src.layout.layers[0].index)).offset..][0..src.layout.layers[0].index.bytes]);
    defer a.free(tail_before);
    try t.expectError(error.Qwen4StatePhase, src.rewind(5));
    try t.expectEqual(@as(usize, 10), src.pos);
    try t.expectEqualSlices(u8, tail_before, (try src.current(src.layout.layers[0].index)).buffer[(try src.current(src.layout.layers[0].index)).offset..][0..src.layout.layers[0].index.bytes]);
    try src.rewind(9);
    try cold_full.rewind(9);
    try assertStateParity(g, &cold_full, &src);
    try stepPair(&d, &b, w, g, &cold_full, &src, toks[9..15], false, 6, false);
    try src.rewind(8);
    try cold_full.rewind(8);
    try assertStateParity(g, &cold_full, &src);
    try stepPair(&d, &b, w, g, &cold_full, &src, toks[8..16], false, 8, false);
    try src.begin(1);
    try t.expectError(error.Qwen4StateMissingRow, src.advanced(&.{1}));
    try src.abort();
}

test "Qwen4 CUDA QSA compact: deterministic graph replay and planted corrupt/truncation controls" {
    var d: sim.SimCuda.Driver = .{};
    var b: sim.SimBackend = .{ .a = a };
    var c = try makeConfig(4, 8, 64);
    defer c.deinit();
    var p: cfg.Problem = .{};
    const g = try qsa.Geometry.of(&c, &p);
    const w = try sim.Weights.init(a, g);
    defer w.deinit(a);
    var comp = try State.openWithLayout(a, &b, &c, try layout.Layout.ofCompact(&c, 64), 8, std.math.maxInt(u64));
    defer comp.close() catch unreachable;
    var full = try State.openWithLayout(a, &b, &c, try layout.Layout.of(&c, 64), 8, std.math.maxInt(u64));
    defer full.close() catch unreachable;
    try comp.reset();
    try full.reset();
    try stepPair(&d, &b, w, g, &full, &comp, &.{ 1, 2, 3, 4, 5, 6 }, false, 6, false);
    var snap = try Snap.open(a, &comp, @splat(5), try Snap.charge(&comp));
    defer snap.close() catch unreachable;
    try snap.capture(&comp, @splat(5));
    const proj = try a.alignedAlloc(u8, .@"16", 6 * g.projectionWidth() * 2);
    defer a.free(proj);
    fillProjections(g, 6, 6, proj);
    const fixed_ws = try a.alignedAlloc(u8, .@"16", 1 << 20);
    defer a.free(fixed_ws);
    var first_out: ?[]u16 = null;
    defer if (first_out) |o| a.free(o);
    for (0..3) |_| {
        try snap.restore(&comp, @splat(5));
        try comp.begin(6);
        const res = try sim.runStep(a, &d, &b, w, g, &comp, 0, proj, 6, false, fixed_ws);
        defer res.deinit(a);
        try comp.captured(0);
        try comp.advanced(&.{ 7, 8, 9, 10, 11, 12 });
        try comp.keep(6);
        if (first_out) |want| try t.expectEqualSlices(u16, want, res.out) else first_out = try a.dupe(u16, res.out);
    }
    try snap.restore(&comp, @splat(5));
    const tail = try comp.current(comp.layout.layers[0].index);
    tail.buffer[tail.offset + 1] ^= 0x10;
    try comp.begin(6);
    const corrupt = try sim.runStep(a, &d, &b, w, g, &comp, 0, proj, 6, false, fixed_ws);
    defer corrupt.deinit(a);
    try comp.captured(0);
    try comp.advanced(&.{ 7, 8, 9, 10, 11, 12 });
    try comp.keep(6);
    try full.begin(6);
    const ref = try sim.runStep(a, &d, &b, w, g, &full, 0, proj, 6, false, null);
    defer ref.deinit(a);
    try full.captured(0);
    try full.advanced(&.{ 7, 8, 9, 10, 11, 12 });
    try full.keep(6);
    const pf = try full.kv(full.layout.layers[0].pooled);
    const pc = try comp.kv(comp.layout.layers[0].pooled);
    try t.expect(!std.mem.eql(u8, pf.buffer[pf.offset..][0 .. 3 * g.index_dim * 2], pc.buffer[pc.offset..][0 .. 3 * g.index_dim * 2]));
    var trunc_snap = snap;
    trunc_snap.payload_bytes -= 2;
    try t.expectError(error.Qwen4SnapshotLayout, trunc_snap.restore(&comp, @splat(5)));
    const cp: qsa.Call = .{ .rows = 2, .start = 6, .capacity = 64, .eps = 1e-6, .compact_index = true };
    const cz = try qsa.sizes(g, cp);
    var bufs: [23]sim.SimCuda.DeviceBuffer = undefined;
    var views: [23]sim.K.View = undefined;
    for (&bufs, &views, cz.bytes, 0..) |*buf, *v, n, i| {
        buf.* = .{ .d = &d, .ptr = (i + 1) * 0x1000000, .len = n };
        v.* = .{ .buffer = buf, .len = n };
    }
    const launches_before = sim.SimCuda.launches;
    var bad = views;
    bad[11].len -= 2;
    try t.expectError(error.Qwen4AttentionBuffer, sim.kernels(&d).encode(.{ .d = &d }, g, cp, bad));
    bad = views;
    bad[1].len = 4;
    try t.expectError(error.Qwen4AttentionBuffer, sim.kernels(&d).encode(.{ .d = &d }, g, cp, bad));
    bad = views;
    bad[11] = views[12];
    try t.expectError(error.Qwen4AttentionAlias, sim.kernels(&d).encode(.{ .d = &d }, g, cp, bad));
    try t.expectEqual(launches_before, sim.SimCuda.launches);
}
