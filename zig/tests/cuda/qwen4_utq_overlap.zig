//! Compare every BF16 logit with and without the UTQ side stream at each admitted width.
const std = @import("std");
const C = @import("cuda");
const q = @import("qwen4").family;
const check = @import("check.zig");
const G = q.cuda_gpu.Gpu(C);
const E = q.engine.Engine(G);
const Capture = struct {
    out: []u8,
    pub fn encode(c: Capture, g: *G, logits: E.Tensor, _: []const E.Segment) !void {
        if (logits.kind != .bf16 or try logits.bytes() != c.out.len) return error.LogitShape;
        try g.backend.read(logits.buffer, logits.offset, c.out);
    }
};

fn collect(e: *E, p: *q.Problem, out: []u8) !void {
    var offset: usize = 0;
    for (1..17) |rows| {
        const slot = try e.lease();
        var ids: [16]u32 = undefined;
        for (ids[0..rows], 0..) |*id, i| id.* = @intCast(1024 + rows * 31 + i);
        const bytes = rows * e.c.vocab * 2;
        try e.forward(&.{.{ .state = &slot.state, .tokens = ids[0..rows] }}, Capture{ .out = out[offset..][0..bytes] }, p);
        try e.keep(slot, rows);
        try e.release(slot);
        offset += bytes;
    }
    if (offset != out.len) return error.LogitShape;
}

pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 1) return error.Qwen4DeviceArguments;
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var storage: G.Storage = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var p: q.Problem = .{};
    const e = try E.open(gpu.gpa, gpu.io, args[0], &storage, .{ .capacity = 64, .window = 16, .streams = 1, .budget = (try gpu.ctx.memInfo()).free }, &p, @import("qwen4_tests.zig").Loader{});
    defer e.close() catch {};
    const u = if (e.gpu.utq) |*v| v else return error.MissingUtqWeights;
    const lane = u.lane orelse return error.MissingUtqLane;
    const want = try gpu.gpa.alloc(u8, (16 * 17 / 2) * e.c.vocab * 2);
    defer gpu.gpa.free(want);
    const got = try gpu.gpa.alloc(u8, want.len);
    defer gpu.gpa.free(got);
    e.gpu.setUtqVerify(true);
    {
        u.lane = null;
        defer u.lane = lane;
        try collect(e, &p, want);
        try storage.drain();
        // A serial capture must never satisfy an overlap lookup.
        if (e.gpu.decode_graph) |*graphs| graphs.clear();
    }
    try collect(e, &p, got);
    try check.sameBytes("UTQ overlap vs serial", got, want);
    try collect(e, &p, got);
    try check.sameBytes("UTQ overlap capture vs serial", got, want);
    const graphs = if (e.gpu.decode_graph) |*v| v else return error.MissingUtqGraph;
    const before = graphs.stats.replays;
    try collect(e, &p, got);
    try check.sameBytes("UTQ overlap replay vs serial", got, want);
    for (before, graphs.stats.replays) |prev, now| {
        if (now <= prev) return error.MissingUtqGraphReplay;
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(got, &digest, .{});
    check.pass("UTQ rows 1..16 serial=overlap=replay {d} BF16 logits sha256={x}", .{ got.len / 2, &digest });
}
