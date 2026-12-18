const std = @import("std");
const life = @import("scratch_lifetime.zig");
const qsa = @import("cuda_attention.zig");
const cuda = @import("cuda_scratch.zig");
const admission = @import("native_admission.zig");
const cfg = @import("config.zig");
const t = std.testing;

test "Qwen4 scratch lifetime: inclusive endpoints, holes, zero extents and deterministic first fit" {
    const requests = [_]life.Request{
        .{ .bytes = 17, .first = 0, .last = 2 },
        .{ .bytes = 16, .first = 2, .last = 3 },
        .{ .bytes = 17, .first = 3, .last = 4 },
        .{ .bytes = 0, .first = 0, .last = 8 },
        .{ .bytes = 7, .alignment = 8, .first = 0, .last = 2 },
    };
    var offsets: [requests.len]usize = undefined;
    const stats = try life.plan(&requests, &offsets);
    try t.expectEqualSlices(usize, &.{ 0, 32, 0, 0, 24 }, &offsets);
    try t.expectEqual(@as(usize, 48), stats.peak);
    var repeat: [requests.len]usize = @splat(99);
    try t.expectEqual(stats, try life.plan(&requests, &repeat));
    try t.expectEqualSlices(usize, &offsets, &repeat);
    offsets[1] = offsets[0];
    try t.expectError(error.ScratchLiveAlias, life.validate(&requests, &offsets, stats.peak));
    offsets = repeat;
    offsets[2] = offsets[1];
    try t.expectError(error.ScratchLiveAlias, life.validate(&requests, &offsets, stats.peak + 16));
}

test "Qwen4 scratch lifetime: planted alignment, interval, extent and overflow controls are rejected" {
    var requests = [_]life.Request{.{ .bytes = 16, .first = 0, .last = 0 }};
    var offsets: [1]usize = .{0};
    for ([_]usize{ 0, 3, 24 }) |alignment| {
        requests[0].alignment = alignment;
        try t.expectError(error.ScratchAlignment, life.plan(&requests, &offsets));
    }
    requests[0].alignment = 16;
    requests[0].first = 1;
    try t.expectError(error.ScratchInterval, life.plan(&requests, &offsets));
    requests[0].first = 0;
    try t.expectError(error.ScratchCount, life.plan(&requests, &.{}));
    try t.expectError(error.ScratchCount, life.validate(&requests, &.{}, 16));
    try t.expectError(error.ScratchAlignment, life.validate(&requests, &.{1}, 32));
    try t.expectError(error.ScratchExtent, life.validate(&requests, &.{16}, 31));
    try t.expectError(error.Overflow, life.validate(&requests, &.{std.math.maxInt(usize) - 15}, std.math.maxInt(usize)));
    try t.expectError(error.Overflow, life.aligned(std.math.maxInt(usize), 16));
    try t.expectError(error.ScratchAlignment, life.aligned(0, 0));
    requests[0].bytes = std.math.maxInt(usize);
    const two = [_]life.Request{ requests[0], requests[0] };
    var pair: [2]usize = undefined;
    try t.expectError(error.Overflow, life.plan(&two, &pair));
    try t.expectEqual(life.Stats{}, try life.plan(&.{}, &.{}));
}

test "Qwen4 scratch lifetime: seeded interval sweeps never alias a live byte" {
    var rng = std.Random.DefaultPrng.init(0x517aace);
    const random = rng.random();
    for (0..128) |_| {
        var requests: [32]life.Request = undefined;
        for (&requests) |*r| {
            const first = random.uintLessThan(usize, 16);
            r.* = .{ .bytes = random.uintLessThan(usize, 129), .alignment = @as(usize, 1) << random.uintLessThan(u5, 7), .first = first, .last = first + random.uintLessThan(usize, 6) };
        }
        var offsets: [requests.len]usize = undefined;
        const stats = try life.plan(&requests, &offsets);
        try t.expect(stats.peak <= stats.separate);
        for (0..22) |phase| for (requests, offsets, 0..) |r, at, i| {
            if (r.bytes == 0 or phase < r.first or phase > r.last) continue;
            for (requests[0..i], offsets[0..i]) |other, before| {
                if (other.bytes == 0 or phase < other.first or phase > other.last) continue;
                try t.expect(at + r.bytes <= before or before + other.bytes <= at);
            }
        };
    }
}

fn replay(l: cuda.Layout) !void {
    const storage = try t.allocator.alloc(u8, l.stats.peak + 32);
    defer t.allocator.free(storage);
    @memset(storage, 0xa5);
    for (0..@backingInt(cuda.Phase.consume) + 1) |phase| {
        for (l.requests, l.offsets, 0..) |r, offset, i| {
            if (r.bytes == 0 or r.first != phase) continue;
            @memset(storage[16 + offset ..][0..r.bytes], @intCast(i + 1));
        }
        for (l.requests, l.offsets, 0..) |r, offset, i| {
            if (r.bytes == 0 or phase < r.first or phase > r.last) continue;
            for (storage[16 + offset ..][0..r.bytes]) |byte| if (byte != i + 1) return error.LiveByteChanged;
        }
    }
    try t.expectEqualSlices(u8, &@as([16]u8, @splat(0xa5)), storage[0..16]);
    try t.expectEqualSlices(u8, &@as([16]u8, @splat(0xa5)), storage[storage.len - 16 ..]);
}

test "Qwen4 scratch lifetime: QSA dense, sparse, gate, trace and context seams preserve all live bytes" {
    const g: qsa.Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    for ([_]usize{ 1, 16, 64, 256, 512, 2048 }) |rows| {
        for ([_]usize{ 0, 2048, 2051, 32768 - rows }) |start| {
            for ([_]bool{ false, true }) |gate| for ([_]bool{ false, true }) |retain| {
                const p: qsa.Call = .{ .rows = rows, .start = start, .capacity = 32768, .eps = 1e-6, .gate = gate, .phase_scratch = true, .retain_scratch = retain };
                const z = try qsa.sizes(g, p);
                const layout = try cuda.layout(z, p);
                try t.expect(layout.stats.peak <= layout.stats.separate);
                try replay(layout);
                var planted = layout;
                planted.offsets[7] = planted.offsets[1];
                try t.expectError(error.ScratchLiveAlias, life.validate(&planted.requests, &planted.offsets, planted.stats.peak));
                try t.expectError(error.LiveByteChanged, replay(planted));
                if (!gate) try t.expectEqual(@as(usize, 0), layout.requests[11].bytes + layout.requests[12].bytes);
                if (!z.sparse) for (3..7) |i| try t.expectEqual(@as(usize, 0), layout.requests[i].bytes);
            };
        }
    }
}

test "Qwen4 scratch lifetime: TFQ prefill reservation savings at representative batch sizes" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    const g = try admission.check(&c, .cuda, &problem);
    for ([_]usize{ 16, 64, 256, 512, 2048 }) |rows| {
        const shape: admission.ScratchShape = .{ .rows = rows, .call_rows = rows, .logit_rows = 16, .streams = 1, .capacity = 32768 };
        const before = try admission.conservativeScratchBytes(&c, g, .cuda, shape);
        const after = (try admission.Plan.make(&c, .cuda, 0, .{ .capacity = 32768, .prefill_window = rows, .budget = std.math.maxInt(u64) }, &problem)).scratch;
        try t.expect(after < before);
        const p: qsa.Call = .{ .rows = rows, .start = 32768 - rows, .capacity = 32768, .eps = c.eps, .gate = false, .phase_scratch = true };
        const l = try cuda.layout(try qsa.sizes(g, p), p);
        try t.expect(l.stats.peak < l.stats.separate);
        std.debug.print("Qwen4 scratch M={d} before={d} after={d} saved={d} qsa_separate={d} qsa_peak={d}\n", .{ rows, before, after, before - after, l.stats.separate, l.stats.peak });
    }
    const bad: admission.ScratchShape = .{ .rows = 16, .call_rows = 33, .logit_rows = 16, .streams = 1, .capacity = 32 };
    try t.expectError(error.Qwen4ScratchShape, admission.scratchBytes(&c, g, .cuda, bad));
}

test "Qwen4 scratch lifetime: CUDA reclaims only after writeback, retaining residual and failed work" {
    const B = @import("state_test.zig").Backend;
    const Scratch = @import("arena.zig").Arena(B);
    const G = struct {
        pub const Storage = B;
        pub const kind = admission.Backend.cuda;
        fail: bool = false,
        pub fn writeback(g: *@This(), h: Scratch.Tensor, branch: Scratch.Tensor, injection: Scratch.Tensor, out: Scratch.Tensor) !void {
            if (g.fail) return error.PlantedWriteback;
            try t.expectEqual(h.offset, out.offset);
            try t.expect(branch.offset >= h.offset + try h.bytes());
            try t.expect(injection.offset >= branch.offset + try branch.bytes());
            @memset(out.buffer[out.offset..][0..try out.bytes()], 0x3f);
        }
    };
    var b: B = .{};
    var scratch = try Scratch.open(&b, 4096, 4096);
    defer scratch.close() catch unreachable;
    const residual = try scratch.take(16, 8, .bf16);
    const mark = scratch.used;
    var g: G = .{};
    var p: cfg.Problem = .{};
    var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &g, .model = undefined, .scratch = &scratch, .host = t.allocator, .problem = &p, .hidden = residual, .layer_mark = mark };
    for (0..3) |_| {
        const branch = try scratch.take(16, 2, .bf16);
        const injection = try scratch.take(16, 2, .bf16);
        g.fail = true;
        const before = scratch.used;
        try t.expectError(error.PlantedWriteback, ops.writeback(residual, branch, injection));
        try t.expectEqual(before, scratch.used);
        g.fail = false;
        _ = try ops.writeback(residual, branch, injection);
        try t.expectEqual(mark, scratch.used);
        for (residual.buffer[0..mark]) |byte| try t.expectEqual(@as(u8, 0x3f), byte);
    }
    try t.expectEqual(@as(usize, 1), b.allocs);
}

test "Qwen4 scratch lifetime: an MTP head borrowing the target arena keeps its previous window floor" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    const g = try admission.check(&c, .cuda, &problem);
    var shape: admission.ScratchShape = .{ .rows = 16, .call_rows = 16, .logit_rows = 16, .streams = 1, .capacity = 32768 };
    const planned = try @import("cuda_scratch_budget.zig").bytes(&c, g, shape);
    c.mtp_layers = 0;
    try t.expectEqual(planned, try admission.scratchBytes(&c, g, .cuda, shape));
    c.mtp_layers = 1;
    const charged = try admission.scratchBytes(&c, g, .cuda, shape);
    shape.logit_rows = 1;
    const floor = try admission.conservativeScratchBytes(&c, g, .cuda, shape);
    try t.expect(planned < floor);
    try t.expectEqual(floor, charged);
}
