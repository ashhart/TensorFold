//! Teacher-forced whole-vocabulary comparisons on the serving engine, including the row after a mixed keep.
const std = @import("std");
const C = @import("cuda");
const q = @import("qwen4").family;
const G = q.cuda_gpu.Gpu(C);
const E = q.engine.Engine(G);
const check = @import("check.zig");
const Capture = struct {
    bytes: []u8,
    pub fn encode(self: Capture, g: *G, logits: E.Tensor, _: []const E.Segment) !void {
        if (logits.kind != .bf16 or try logits.bytes() != self.bytes.len) return error.LogitShape;
        try g.backend.read(logits.buffer, logits.offset, self.bytes);
    }
};

const Mode = enum { solo, serial, batch };

fn collect(e: *E, p: *q.Problem, n: usize, mode: Mode, out: []u8) !void {
    const stage = e.gpu.batch.stage;
    if (mode == .serial) e.gpu.batch.stage = null;
    defer e.gpu.batch.stage = stage;
    var slots: [32]*E.Slot = undefined;
    for (slots[0..n]) |*s| s.* = try e.lease();
    var ids: [32][3]u32 = undefined;
    var segments: [32]E.Segment = undefined;
    var off: usize = 0;
    for (0..3) |step| {
        for (slots[0..n], 0..) |s, i| {
            const rows: usize = if (step == 1 and i % 2 == 0) 3 else 1;
            for (&ids[i], 0..) |*id, j| id.* = @intCast(1000 + 127 * i + 7 * step + j);
            segments[i] = .{ .state = &s.state, .tokens = ids[i][0..rows] };
        }
        const width = if (mode == .solo) 1 else n;
        var first: usize = 0;
        while (first < n) : (first += width) {
            const group = segments[first..][0..width];
            var bytes: usize = 0;
            for (group) |seg| bytes += seg.tokens.len * e.c.vocab * 2;
            try e.forward(group, Capture{ .bytes = out[off..][0..bytes] }, p);
            off += bytes;
            for (group, first..) |seg, i| try e.keep(slots[i], seg.tokens.len);
        }
    }
    if (off != out.len) return error.LogitShape;
    for (slots[0..n]) |s| try e.release(s);
}

pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 1) return error.Qwen4DeviceArguments;
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var b: G.Storage = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var p: q.Problem = .{};
    const e = try E.open(gpu.gpa, gpu.io, args[0], &b, .{ .capacity = 32, .window = 4, .streams = 32, .budget = (try gpu.ctx.memInfo()).free }, &p, @import("qwen4_tests.zig").Loader{});
    defer e.close() catch {};
    const batch = &e.gpu.batch;
    if (batch.stage == null or batch.chain == null or batch.attn == null or batch.conv == null or batch.tails == null)
        return error.BatchUnavailable;
    for ([_]usize{ 2, 4, 8, 16, 32 }) |n| {
        const want = try gpu.gpa.alloc(u8, 4 * n * e.c.vocab * 2);
        defer gpu.gpa.free(want);
        const got = try gpu.gpa.alloc(u8, want.len);
        defer gpu.gpa.free(got);
        try collect(e, &p, n, .solo, want);
        try collect(e, &p, n, .serial, got);
        try check.sameBytes("serial vs solo logits", got, want);
        try collect(e, &p, n, .batch, got);
        try check.sameBytes("batch vs solo logits", got, want);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(got, &digest, .{});
        check.pass("B={d} solo=serial=batch {d} BF16 logits sha256={x}", .{ n, got.len / 2, &digest });
    }
}
