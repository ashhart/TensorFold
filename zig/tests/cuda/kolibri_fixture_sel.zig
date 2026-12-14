//! The selection's shared bytes on CUDA (fixture_sel.zig): checked against core index_rows, written to sel.out.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const Gpu = check.Gpu;

const fs = kolibri1.fixture.sel;
const sr = cuda.sparse_rows;
const O = fs.Out;
const hk = fs.ks / 128;

/// sel.out and its manifest line; 1 when off core's rule, heads' lists differ, or a reader lists as its owner.
pub fn run(gpu: Gpu, a: std.mem.Allocator, out: std.Io.Dir, man: *std.Io.Writer) !usize {
    const d = try fs.build(a);
    const pos = try a.alloc(i32, fs.rows);
    for (pos, fs.pos) |*p, x| p.* = @intCast(x);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var rows = try sr.SparseRows.load(gpu.d);
    defer rows.unload();
    var topk = try cuda.topk_rows.TopkRows.load(gpu.d);
    defer topk.unload();
    const lists_hk = fs.sets * fs.rows * hk * (fs.cap + 1); // every key head's list, then counts
    const sizes = [_]usize{ d.q.len * 2, d.k.len * 2, fs.rows * 4, fs.rows * 4, O.words * 4, lists_hk * 4 };
    var bufs: [sizes.len]cuda.DeviceBuffer = undefined;
    var made: usize = 0;
    defer for (bufs[0..made]) |*b| b.free();
    for (&bufs, sizes) |*b, n| {
        b.* = try cuda.DeviceBuffer.alloc(gpu.d, n);
        made += 1;
    }
    const words = try a.alloc(u32, O.words);
    @memset(words, 0);
    try bufs[0].upload(0, std.mem.sliceAsBytes(d.q));
    try bufs[1].upload(0, std.mem.sliceAsBytes(d.k));
    try bufs[2].upload(0, std.mem.sliceAsBytes(pos));
    const slots: [fs.rows]i32 = @splat(0); // one stream: slot 0
    try bufs[3].upload(0, std.mem.sliceAsBytes(&slots));
    try bufs[4].upload(0, std.mem.sliceAsBytes(words));
    const w = bufs[4].ptr;
    const cache: sr.Cache = .{ .k = bufs[1].ptr, .ks = fs.ks, .ctx = fs.keys };
    for (0..fs.sets) |set| {
        const at = set * fs.rows;
        const sh: sr.Scores = .{ .rows = fs.rows, .h = fs.heads, .qs = fs.qs, .ld = fs.keys, .sink = fs.sink, .local = fs.local, .scale = fs.scale, .round_q = true };
        try rows.runScores(s, bufs[0].ptr + at * fs.qs * 2, cache, bufs[2].ptr, bufs[3].ptr, w + (O.scores + at * fs.keys) * 4, w + (O.counts + at) * 4, sh);
        try topk.run(s, w + (O.scores + at * fs.keys) * 4, w + (O.counts + at) * 4, w + (O.top + at * fs.topk) * 4, w + (O.picked + at) * 4, .{ .rows = fs.rows, .ld = fs.keys, .k = fs.topk });
        const l: sr.Lists = .{ .rows = fs.rows, .k = fs.topk, .sink = fs.sink, .local = fs.local, .hk = hk, .cap = fs.cap };
        const lb = bufs[5].ptr;
        try rows.runLists(s, bufs[2].ptr, bufs[3].ptr, w + (O.top + at * fs.topk) * 4, w + (O.picked + at) * 4, cache, lb + at * hk * fs.cap * 4, lb + (fs.sets * fs.rows * hk * fs.cap + at * hk) * 4, l);
    }
    try s.synchronize();
    try bufs[4].download(0, std.mem.sliceAsBytes(words));
    const all = try a.alloc(i32, lists_hk);
    try bufs[5].download(0, std.mem.sliceAsBytes(all));
    for (0..fs.sets * fs.rows) |r| { // key head 0's list and count into sel.out
        @memcpy(words[O.lists + r * fs.cap ..][0..fs.cap], @as([]const u32, @ptrCast(all[r * hk * fs.cap ..][0..fs.cap])));
        words[O.lcounts + r] = @bitCast(all[fs.sets * fs.rows * hk * fs.cap + r * hk]);
    }
    var off: usize = 0;
    const sc = try a.alloc(f32, fs.keys);
    const top = try a.alloc(i32, fs.topk);
    const list = try a.alloc(i32, fs.cap);
    for (0..fs.sets) |set| for (0..fs.rows) |i| {
        const r = set * fs.rows + i;
        const x = try fs.reference(a, d, set, i, .exact, sc, top, list);
        const got_s: []const f32 = @ptrCast(words[O.scores + r * fs.keys ..][0..x.n]);
        for (got_s, sc[0..x.n]) |g, want| off += @intFromBool(@as(u32, @bitCast(g)) != @as(u32, @bitCast(want)));
        off += @intFromBool(words[O.counts + r] != x.n or words[O.picked + r] != x.picked or words[O.lcounts + r] != x.listed);
        off += @intFromBool(!std.mem.eql(u32, words[O.top + r * fs.topk ..][0..fs.topk], @ptrCast(top)));
        off += @intFromBool(!std.mem.eql(u32, words[O.lists + r * fs.cap ..][0..x.listed], @ptrCast(list[0..x.listed])));
        for (1..hk) |h| off += @intFromBool(!std.mem.eql(i32, all[(r * hk + h) * fs.cap ..][0..x.listed], all[r * hk * fs.cap ..][0..x.listed]));
    };
    var same: usize = 0; // past the capacity a reader row lists its own keys, not its owner row's
    for (1..fs.rows) |i| same += @intFromBool(std.mem.eql(u32, words[O.lists + i * fs.cap ..][0..fs.cap], words[O.lists + (fs.rows + i) * fs.cap ..][0..fs.cap]));
    const bytes = std.mem.sliceAsBytes(words);
    try out.writeFile(gpu.io, .{ .sub_path = "sel.out", .data = bytes });
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    try man.print("file sel.out {d} {s}\n", .{ bytes.len, &std.fmt.bytesToHex(h, .lower) });
    std.debug.print("RESULT kolibri1 fixture sel: {d} rows x {d} sets, {d} off core's rule, {d} reader rows list as their owner\n", .{ fs.rows, fs.sets, off, same });
    return @intFromBool(off != 0 or same != 0);
}
