//! ERNIE shared verify on a cut, with virtual ranks or an actual pair. No server or drafter is required.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");
const Model = ernie.model.Model;
const Stream = ernie.model.Stream;
const Batch = ernie.batch;
const tp = @import("ernie5_5_tp.zig");

fn view(m: *Model, ptr: u64, len: usize) cuda.DeviceBuffer {
    return .{ .d = m.d, .ptr = ptr, .len = len, .borrowed = true };
}

fn read(m: *Model, ptr: u64, dst: []u8) !void {
    try m.s.synchronize();
    try m.checkPeer();
    try view(m, ptr, dst.len).download(0, dst);
}

fn put(m: *Model, ptr: u64, src: []const u8) !void {
    try m.s.synchronize();
    try view(m, ptr, src.len).upload(0, src);
}

/// Copy only live rows, taps where a window writes them. The six planes have the full window stride even at width one.
fn capture(a: std.mem.Allocator, m: *Model, offset: usize, n: usize, half: bool) ![]u8 {
    const taps = m.taps.?;
    const rb = if (m.mine(0)) taps.rowBytes() else 0;
    const wide = @as(usize, m.w.config.hidden) * m.w.config.hc.streams * 2;
    const logits: usize = if (half) 6 * 4 else 4 * m.w.config.vocab;
    const out = try a.alloc(u8, n * (rb + wide + logits));
    try read(m, taps.buf + offset * rb, out[0 .. n * rb]);
    try read(m, m.res[0] + offset * wide, out[n * rb ..][0 .. n * wide]);
    const tail = out[n * (rb + wide) ..];
    if (half) {
        for (0..6) |j| try read(m, m.hp + j * 8 * 4, tail[j * n * 4 ..][0 .. n * 4]);
    } else try read(m, m.logits, tail);
    return out;
}

fn windows(m: *Model, widths: []const usize, reverse: bool) !void {
    var arena = std.heap.ArenaAllocator.init(m.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var refs: [4][]u8 = undefined;
    var kept: [4][]u8 = undefined;
    var states: [4]Stream = undefined;
    var live: [4]*Stream = undefined;
    var b: Batch = .{};
    var count: usize = 0;
    defer for (live[0..count]) |st| m.close(st);
    for (0..widths.len) |i| {
        const lane = if (reverse) widths.len - i - 1 else i;
        const n = widths[lane];
        const prefix = [_]u32{ 98, 16, 200, 31 };
        var tokens: [8]u32 = undefined;
        for (&tokens, 0..) |*t, j| t.* = @intCast(31 * lane + 3 * j + 1);
        const half = lane % 2 == 0;
        try b.add(lane, lane + 1, tokens[0..n], half);
        var st = try m.openFor(16);
        defer m.close(&st);
        try m.feed(&st, prefix[0 .. lane + 1]);
        try m.verifyRows(&st, tokens[0..n], half);
        refs[i] = try capture(a, m, 0, n, half);
        try m.rewind(&st, lane + 2);
        try m.feedWindow(&st, &.{ 41, 99 });
        kept[i] = try capture(a, m, 0, 2, false);
        states[i] = try m.openFor(16);
        live[i] = &states[i];
        count += 1;
        try m.feed(live[i], prefix[0 .. lane + 1]);
    }
    const streams = live[0..count];
    try check.expect(m.accepts(&b, streams), "valid batch refused", .{});
    try m.batchBody(&b, streams);
    for (b.parts(), 0..) |p, i| {
        try m.head(streams[i], p.offset, p.n, p.half);
        const got = try capture(a, m, p.offset, p.n, p.half);
        try check.sameBytes("batch tap, residual and head", got, refs[i]);
        // Only rank 0 keeps a verify window's taps: the other rank writes a split prompt chunk's rows alone.
        if (i > 0 and m.mine(0)) {
            const rb = m.taps.?.rowBytes();
            const other = try a.alloc(u8, rb);
            try read(m, m.taps.?.buf, other);
            try check.expect(!std.mem.eql(u8, other, refs[i][0..rb]), "wrong tap lane escaped", .{});
        }
    }
    // Check that the last layer needs the window's own post coefficients.
    if (b.rows == 32) {
        const bytes: usize = m.w.config.hidden * m.w.config.hc.streams * 2;
        const want = try a.alloc(u8, bytes);
        const got = try a.alloc(u8, bytes);
        try read(m, m.res[0], want);
        for ([_]bool{ true, false }) |wrong| {
            var mix = m.mix;
            if (wrong) {
                const streams_per_row: usize = m.w.config.hc.streams;
                const skip = b.parts()[1].offset * streams_per_row * @sizeOf(f32);
                mix.post += skip;
                mix.comb += skip * streams_per_row;
            }
            try ernie.forward.mhcPost(m.kernels(), m.s, mix, m.x, m.res[1], m.res[0], 1);
            try read(m, m.res[0], got);
            try check.expect(std.mem.eql(u8, got, want) != wrong, "post control wrong={}", .{wrong});
        }
    }
    for (b.parts(), streams, 0..) |p, st, i| {
        try m.rewind(st, p.pos + 1);
        try m.feedWindow(st, &.{ 41, 99 });
        try check.sameBytes("batch rewind and suffix", try capture(a, m, 0, 2, false), kept[i]);
    }
}

/// Starts whose two rounds cross a compressor block's end, the rings' (159 and 256), a page's or DSA's first choice.
const borders = [_][4]usize{ .{ 126, 250, 508, 2174 }, .{ 155, 5, 1021, 634 } };
const kept_rows = 3;

/// Four streams alone, then in shared rounds of full windows in either order: the same logits and the same kept state.
fn edges(gpu: check.Gpu, shared: *const Model) !void {
    var m = try Model.init(gpu.gpa, gpu.d, shared.s, shared.w, shared.k, 32, 2560, true);
    defer m.deinit();
    m.peer = shared.peer;
    m.batch_ffn = true;
    try m.page(5 * ernie.model.Paging.pages(2560));
    m.shufflePages(3);
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const v = m.w.config.vocab;
    const tokens = try a.alloc(u32, 2560);
    for (tokens, 0..) |*id, i| id.* = @intCast((i * 7919 + 31) % @min(v, 100000));
    for (borders, 0..) |starts, set| {
        var rows: [4][2][]u8 = undefined;
        var states: [4][]const u8 = undefined;
        for (starts, 0..) |at, i| {
            var st = try m.openFor(2560);
            defer m.close(&st);
            try m.feed(&st, tokens[i..][0..at]);
            for (0..2) |turn| {
                try m.feedWindow(&st, tokens[500 * turn + 40 * i ..][0..8]);
                rows[i][turn] = try a.alloc(u8, 8 * v * 4);
                try read(&m, m.logits, rows[i][turn]);
                try m.rewind(&st, at + (turn + 1) * kept_rows);
            }
            states[i] = (try ernie.snap.save(a, &m, &st, st.len)).bytes;
        }
        for ([_]bool{ false, true }) |reverse| {
            var all: [4]Stream = undefined;
            var live: [4]*Stream = undefined;
            var opened: usize = 0;
            defer for (live[0..opened]) |st| m.close(st);
            for (&all, &live, 0..) |*st, *p, j| {
                const i = if (reverse) 3 - j else j;
                st.* = try m.openFor(2560);
                p.* = st;
                opened += 1;
                try m.feed(st, tokens[i..][0..starts[i]]);
            }
            const got = try a.alloc(u8, 8 * v * 4);
            for (0..2) |turn| {
                var b: Batch = .{};
                for (live, 0..) |st, j| {
                    const i = if (reverse) 3 - j else j;
                    try b.add(j, st.len, tokens[500 * turn + 40 * i ..][0..8], false);
                }
                try check.expect(m.accepts(&b, &live), "edge round refused", .{});
                try m.batchBody(&b, &live);
                for (b.parts(), live, 0..) |p, st, j| {
                    const i = if (reverse) 3 - j else j;
                    try m.head(st, p.offset, p.n, false);
                    try read(&m, m.logits, got);
                    try check.sameBytes("edge round's logits", got, rows[i][turn]);
                    try m.rewind(st, starts[i] + (turn + 1) * kept_rows);
                }
            }
            for (live, 0..) |st, j| {
                const i = if (reverse) 3 - j else j;
                try check.sameBytes("edge round's kept state", (try ernie.snap.save(a, &m, st, st.len)).bytes, states[i]);
            }
        }
        std.debug.print("ernie5_5-batch: streams from {any}: two shared rounds, {d} rows kept of each, as alone (set {d})\n", .{ starts, kept_rows, set });
    }
}

/// Prefixes of one input matrix, compared with one call per row in the same layer.
fn projections(m: *Model, li: usize) !void {
    const layer = &m.w.layers[li];
    var arena = std.heap.ArenaAllocator.init(m.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const c = &m.w.config;
    const hidden: usize = c.hidden;
    const rb = hidden * 2;
    const input = try a.alloc(u8, 32 * rb);
    try read(m, m.w.embed + 21 * rb, input);
    const Plane = struct { ptr: u64, bytes: usize, owners: usize = 1 };
    const planes = [_]Plane{
        .{ .ptr = m.x, .bytes = rb },
        .{ .ptr = m.sb.halves, .bytes = hidden * 4, .owners = 2 },
        .{ .ptr = m.mb.ids, .bytes = c.moe.topk * 4 },
        .{ .ptr = m.mb.wts, .bytes = c.moe.topk * 4 },
        .{ .ptr = m.mb.halves, .bytes = c.moe.latent * 4, .owners = 2 },
        .{ .ptr = m.mb.shalves, .bytes = hidden * 4, .owners = 2 },
    };
    var refs: [planes.len][]u8 = undefined;
    for (planes, &refs) |p, *r| r.* = try a.alloc(u8, 32 * p.bytes * p.owners);
    const tmp = try a.alloc(u8, 32 * hidden * 4);
    for (0..64) |step| {
        const solo = step < 32;
        const n = if (solo) 1 else step - 31;
        const first = if (solo) step else 0;
        try put(m, m.h, input[first * rb ..][0 .. n * rb]);
        try m.ffn(m.kernels(), li, n, null, null);
        for (planes, refs, 0..) |p, ref, i| {
            if (i != 0 and (i == 1) != (layer.ffn == .dense)) continue;
            const bytes = p.bytes * n;
            for (0..p.owners) |owner| {
                const want = ref[(owner * 32 + first) * p.bytes ..][0..bytes];
                try read(m, p.ptr + owner * bytes, tmp[0..bytes]);
                if (solo) @memcpy(want, tmp[0..bytes]) else try check.sameBytes("FFN output, routes or owner sum", tmp[0..bytes], want);
            }
        }
    }
}

/// All rows hit the same ten experts. A wrong output slot across the tile edge must be visible before the sum.
fn slots(m: *Model, f: *const ernie.weights.Moe) !void {
    const c = &m.w.config;
    const b = m.mb;
    const owner = if (m.peer) |p| p.rank else 0;
    const bytes = @as(usize, c.moe.latent) * 4;
    var ids: [320]u32 = undefined;
    var weights: [320]f32 = undefined;
    for (&ids, &weights, 0..) |*id, *w, i| {
        id.* = @intCast(owner * (c.moe.experts / 2) + i % c.moe.topk);
        w.* = 0.1;
    }
    try put(m, b.ids, std.mem.sliceAsBytes(&ids));
    try put(m, b.wts, std.mem.sliceAsBytes(&weights));
    const want = try m.gpa.alloc(u8, 32 * bytes);
    defer m.gpa.free(want);
    const got = try m.gpa.alloc(u8, want.len);
    defer m.gpa.free(got);
    for ([_]usize{ 32, 1, 15, 16, 17, 31 }) |n| {
        try ernie.forward.moeRank(m.kernels(), m.moeKernels(), m.s, c, f, b, owner, n);
        try read(m, b.halves + owner * n * bytes, got[0 .. n * bytes]);
        if (n == 32) @memcpy(want, got) else try check.sameBytes("expert tile boundary", got[0 .. n * bytes], want[0 .. n * bytes]);
    }
    const left = b.y + 15 * 10 * bytes;
    const right = left + 10 * bytes;
    const original = try m.gpa.alloc(u8, 2 * bytes);
    defer m.gpa.free(original);
    try read(m, left, original[0..bytes]);
    try read(m, right, original[bytes..]);
    const x = m.moeKernels();
    for ([_]bool{ true, false }) |swap| {
        try put(m, left, if (swap) original[bytes..] else original[0..bytes]);
        try put(m, right, if (swap) original[0..bytes] else original[bytes..]);
        try x.moe.combine(m.s, .{ .y = b.y, .wts = b.wts, .own = b.own, .out = b.halves, .rows = 31, .slots = 10, .dims = c.moe.latent });
        try read(m, b.halves, got[0 .. 31 * bytes]);
        try check.expect(std.mem.eql(u8, want[0 .. 31 * bytes], got[0 .. 31 * bytes]) != swap, "slot control swap={}", .{swap});
    }
}

/// Compare both layouts with the whole head on the same residual rows, including the row sent to the next draw.
fn sampledHeads(m: *Model) !void {
    try ernie.halves.prepare(m);
    const tmp = m.sampled_parts;
    const pitch = @as(usize, m.w.config.vocab) * @sizeOf(f32);
    const want = try m.gpa.alloc(u8, m.heads() * pitch);
    defer m.gpa.free(want);
    const got = try m.gpa.alloc(u8, want.len);
    defer m.gpa.free(got);
    var tokens: [ernie.model.window_rows]u32 = undefined;
    for (&tokens, 0..) |*id, i| id.* = @intCast(41 + 13 * i);
    for (1..tokens.len + 1) |n| {
        const bytes = n * pitch;
        var st = try m.openFor(n + 1);
        defer m.close(&st);
        @memset(want[0..bytes], 0xff);
        try put(m, tmp, want[0..bytes]);
        try m.feed(&st, &.{31});
        try read(m, tmp, got[0..pitch]);
        try check.sameBytes("prompt touched the verify halves", got[0..pitch], want[0..pitch]);

        st.purpose = .price;
        try m.feedWindow(&st, tokens[0..n]);
        try read(m, tmp, got[0..bytes]);
        try check.sameBytes("pricing touched the verify halves", got[0..bytes], want[0..bytes]);
        try read(m, m.logits, want[0..bytes]);
        st.purpose = .serve;
        try m.head(&st, 0, n, false);
        try read(m, m.logits, got[0..bytes]);
        try check.sameBytes("sampled FP32 window", got[0..bytes], want[0..bytes]);

        try read(m, tmp, got[0..bytes]);
        const half = pitch / 2;
        for (0..2) |rank| for (0..n) |row| {
            const src = (rank * n + row) * half;
            const dst = row * pitch + rank * half;
            try check.sameBytes("gathered vocabulary half", got[src..][0..half], want[dst..][0..half]);
        };
    }
}

pub fn run(gpu: check.Gpu, ckpt: []const u8, rank: c_int, world: c_int) !void {
    if ((world != 1 and world != 2) or rank < 0 or rank >= world) return error.BadRank;
    var lib: ?cuda.nccl.Library = if (world == 2) try cuda.nccl.Library.open() else null;
    defer if (lib) |*l| l.close();
    var net: ?ernie.tp.fabric.nccl.Nccl = if (lib) |*l| try tp.communicator(gpu, l, rank) else null;
    defer if (net) |*n| n.deinit();
    var w = if (world == 2) try ernie.weights.loadHalf(gpu.gpa, gpu.io, gpu.d, ckpt, null, @intCast(rank)) else try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, ckpt, null);
    defer w.deinit();
    const routed = w.config.layers - w.config.moe.dense_layers;
    if (routed == 0 or w.config.moe.dense_layers != 1) return error.ExpectedMixedCut;
    if (w.tfq6Layers() != 0 and (w.tfq6Layers() != routed or w.tfq6A8() != routed)) return error.ExpectedA8;
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    if (w.tfq6Layers() != 0) {
        const moe = w.config.moe;
        try k.withTfq6(gpu.d, 32 * moe.topk);
        if (!ernie.forward.routed_act_fp32) {
            const width = @max(moe.latent, moe.inter);
            try check.expect(width <= cuda.tfq6.moe_rt.xq_max_width, "A8 projection too wide for X ahead", .{});
            try k.tfq.?.reserveMoeXq(32 * moe.topk, width);
        }
    }
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try Model.init(gpu.gpa, gpu.d, s, &w, &k, 32, 128, true);
    defer m.deinit();
    if (net) |*n| m.peer = .{ .comm = n.iface(), .rank = @intCast(rank) };
    m.batch_ffn = true;
    try m.tap(&.{ 0, 1, w.config.layers - 1 });
    try m.page(8);
    m.shufflePages(7);
    if (m.peer != null) try sampledHeads(&m);
    for (0..w.layers.len) |li| try projections(&m, li);
    try slots(&m, &w.layers[w.layers.len - 1].ffn.moe);
    for ([_][]const usize{ &.{ 1, 1 }, &.{ 1, 2 }, &.{ 1, 3 }, &.{ 1, 7 }, &.{ 1, 8 }, &.{ 7, 8 }, &.{ 8, 8 }, &.{ 1, 8, 3, 5 }, &.{ 7, 7, 7, 7 }, &.{ 5, 8, 8, 8 }, &.{ 6, 8, 8, 8 }, &.{ 7, 8, 8, 8 }, &.{ 8, 8, 8, 8 } }) |widths| {
        try windows(&m, widths, false);
        try windows(&m, widths, true);
    }
    try edges(gpu, &m);
    if (m.peer) |p| {
        // Both watchers must expect a closed line before either rank can leave.
        cuda.tp_watch.ended();
        try p.comm.barrier();
    }
    try m.checkPeer();
    check.pass("ernie5_5-batch rank {d}/{d}, {d} layers, {d} A8: FFN rows 1..32, windows, taps, heads and rewind", .{ rank, world, w.config.layers, w.tfq6A8() });
}
