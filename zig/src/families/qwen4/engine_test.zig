//! Constructor and shared-forward ownership use a recording backend; these are not numeric inference tests.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
pub const B = struct {
    pub const Buffer = []align(16) u8;
    pub const Mapped = struct { buffer: Buffer };
    const PendingCopy = struct { to: Buffer, to_off: usize, from: Buffer, from_off: usize, bytes: usize };
    held: usize = 0,
    allocs: usize = 0,
    fail_drain: bool = false,
    drain_hook: ?struct { ctx: *anyopaque, call: *const fn (*anyopaque) void } = null,
    queue: ?struct { ctx: *anyopaque, drain: *const fn (*anyopaque, bool) anyerror!void } = null,
    last_only_supported: bool = false,
    verify_projection: bool = false,
    saw_verify_projection: bool = false,
    drains_before_failure: ?usize = null,
    fail_alloc: usize = 0, // tests: the allocation that would be number `fail_alloc` fails (0: none)
    defer_copies: bool = false,
    pending_copies: std.ArrayList(PendingCopy) = .empty,
    copies: usize = 0,
    writes: usize = 0,
    mapped_bytes: usize = 0,
    maps: usize = 0,
    reads: usize = 0, // host reads: each waits for queued device work on a real backend
    longest: u64 = std.math.maxInt(u64), // the most bytes one buffer of the device holds
    drains: usize = 0,
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn longestBuffer(b: *const B) u64 {
        return b.longest;
    }
    pub fn allocate(b: *B, n: usize) !Buffer {
        if (b.fail_alloc == b.allocs + 1) return error.PlantedAllocation;
        const out = try a.alignedAlloc(u8, .@"16", n);
        b.held += n;
        b.allocs += 1;
        return out;
    }
    pub fn upload(b: *B, bytes: []const u8) !Buffer {
        const out = try b.allocate(bytes.len);
        @memcpy(out, bytes);
        return out;
    }
    pub fn mapEmbedding(b: *B, bytes: []const u8) !Mapped {
        const buffer = try b.upload(bytes);
        b.mapped_bytes += bytes.len;
        b.maps += 1;
        return .{ .buffer = buffer };
    }
    pub fn unmapEmbedding(b: *B, mapped: Mapped) void {
        b.mapped_bytes -= mapped.buffer.len;
        b.release(mapped.buffer);
    }
    pub fn release(b: *B, bytes: Buffer) void {
        b.held -= bytes.len;
        a.free(bytes);
    }
    pub fn drain(b: *B) !void {
        return b.drainQueue(false);
    }
    pub fn drainForTeardown(b: *B) !void {
        return b.drainQueue(true);
    }
    fn drainQueue(b: *B, teardown: bool) !void {
        if (b.drain_hook) |hook| hook.call(hook.ctx);
        if (b.fail_drain) return error.PlantedDrain;
        if (b.drains_before_failure) |left| {
            if (left == 0) {
                b.drains_before_failure = null;
                return error.PlantedDrain;
            }
            b.drains_before_failure = left - 1;
        }
        if (b.queue) |q| try q.drain(q.ctx, teardown);
        for (b.pending_copies.items) |pending| @memcpy(pending.to[pending.to_off..][0..pending.bytes], pending.from[pending.from_off..][0..pending.bytes]);
        b.pending_copies.clearRetainingCapacity();
        b.drains += 1;
    }
    pub fn deinit(b: *B) void {
        b.pending_copies.deinit(a);
    }
    pub fn zero(_: *B, to: Buffer, off: usize, n: usize) !void {
        @memset(to[off..][0..n], 0);
    }
    pub fn copy(b: *B, to: Buffer, to_off: usize, from: Buffer, from_off: usize, n: usize) !void {
        b.copies += 1;
        if (b.defer_copies) {
            try b.pending_copies.append(a, .{ .to = to, .to_off = to_off, .from = from, .from_off = from_off, .bytes = n });
            return;
        }
        @memcpy(to[to_off..][0..n], from[from_off..][0..n]);
    }
    pub fn read(b: *B, from: Buffer, off: usize, out: []u8) !void {
        b.reads += 1;
        @memcpy(out, from[off..][0..out.len]);
    }
    pub fn write(b: *B, to: Buffer, off: usize, bytes: []const u8) !void {
        b.writes += 1;
        @memcpy(to[off..][0..bytes.len], bytes);
    }
};
const Model = @import("model.zig").Model(B);
const Arena = @import("arena.zig").Arena(B);
const Tensor = Arena.Tensor;
pub const G = RecordingGpu(if (@hasDecl(@import("root"), "metal_prefill_widths")) .metal else .cuda);
pub fn RecordingGpu(comptime backend: @import("native_admission.zig").Backend) type {
    return struct {
        pub const Storage = B;
        pub const kind = backend;
        pub const projection_rows = @import("core").weight_only.max_rows;
        b: *B,
        project_rows: usize = 0,
        projects: usize = 0,
        fail_rows: usize = 0, // the first projection of at least this many rows fails (0: none)
        begins: usize = 0,
        submits: usize = 0,
        ops: usize = 0,
        order: u64 = 0,
        profile: ?@import("profile.zig").Profile = null,
        cuts: [64]@import("profile.zig").Group = undefined,
        cut_count: usize = 0,
        clock: f64 = 0,
        flushes: usize = 0,
        pub fn supportsLastStateOnly(g: *const @This()) bool {
            return g.b.last_only_supported;
        }
        /// Each queued operation folds its kind into an order hash, so a split forward must repeat the same sequence.
        fn op(g: *@This(), id: u64) void {
            g.ops += 1;
            g.order = g.order *% 1099511628211 +% id;
        }
        pub fn setVerifyProjection(g: *@This(), enabled: bool) void {
            g.b.verify_projection = enabled;
        }
        pub fn profileNow(g: *@This()) f64 {
            g.clock += 1;
            return g.clock;
        }
        pub fn profileCut(g: *@This()) !f64 {
            g.cuts[g.cut_count] = g.profile.?.current.?;
            g.cut_count += 1;
            return 0.5;
        }
        pub const flush_every = 1;
        pub fn flush(g: *@This()) !void {
            g.flushes += 1;
        }
        pub fn deinitDrained(_: *@This()) void {}
        // Routed fixtures: packed experts read nothing and add nothing; only the shared graph around them runs.
        pub fn usesTfp6(_: std.mem.Allocator, _: std.Io, _: []const u8) bool {
            return true;
        }
        pub fn tfp6Bytes(_: anytype, _: std.mem.Allocator, _: std.Io, _: []const u8, _: *const cfg.Config, _: usize, _: *cfg.Problem) !usize {
            return 0;
        }
        pub fn loadTfp6(_: *@This(), _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: *cfg.Problem) !void {}
        pub fn sharedExpertForward(_: *@This(), _: usize, _: Tensor, _: Tensor, out: Tensor) !void {
            try zero(out);
        }
        pub fn expertsForward(_: *@This(), _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, y: Tensor) !void {
            try zero(y);
        }
        pub fn begin(g: *@This()) !void {
            g.begins += 1;
        }
        pub fn submit(g: *@This()) !void {
            g.submits += 1;
        }
        pub fn discard(_: *@This()) void {}
        fn zero(x: Tensor) !void {
            @memset(x.buffer[x.offset..][0..try x.bytes()], 0);
        }
        pub fn project(g: *@This(), w: Model.Matrix, x: Tensor, y: Tensor) !void {
            try t.expectEqual(@as(usize, @intCast(w.params.k)), x.width);
            try t.expectEqual(x.rows, y.rows);
            if (x.rows < 1 or x.rows > projection_rows) { // the kernel's own check
                std.debug.print("WeightOnlyShape: {d} rows x {d} into {d}\n", .{ x.rows, x.width, w.params.n });
                return error.WeightOnlyShape;
            }
            g.projects += 1;
            if (g.b.verify_projection) g.b.saw_verify_projection = true;
            if (g.fail_rows != 0 and x.rows >= g.fail_rows) {
                g.fail_rows = 0;
                return error.PlantedProjection;
            }
            g.project_rows = @max(g.project_rows, x.rows);
            g.op(1);
            try zero(y);
        }
        pub fn hcNorm(g: *@This(), _: Model.Norm, _: Tensor, _: Tensor, y: Tensor, _: f32) !void {
            g.op(2);
            try zero(y);
        }
        pub fn hcActivation(g: *@This(), _: Tensor, y: Tensor, _: usize, injection: bool) !void {
            g.op(if (injection) 3 else 4);
            try zero(y);
        }
        pub fn hcMix(g: *@This(), _: Tensor, _: Tensor, y: Tensor, _: Tensor) !void {
            g.op(5);
            try zero(y);
        }
        pub fn writeback(g: *@This(), _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {
            g.op(6);
        }
        pub fn swiglu(g: *@This(), _: Tensor, _: Tensor, y: Tensor) !void {
            g.op(7);
            try zero(y);
        }
        pub fn delta(g: *@This(), _: Model.Linear, state: anytype, layer: usize, _: Tensor, y: Tensor, _: Tensor) !void {
            g.op(8);
            try zero(y);
            const l = state.layout.layers[layer];
            for (0..y.rows) |r| for ([_]@import("state_layout.zig").Range{ l.conv, l.recurrent }) |range| {
                const src = try state.current(range);
                const dst = try state.row(r, range);
                try g.b.copy(dst.buffer, dst.offset, src.buffer, src.offset, src.len);
            };
        }
        pub fn indexed(g: *@This(), _: *Arena, _: Model.Indexed, _: anytype, _: usize, _: Tensor, y: Tensor) !void {
            g.op(9);
            try zero(y);
        }
        pub fn ple(g: *@This(), _: *Arena, _: Model.Ple, state: anytype, layer: usize, _: Tensor, h: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {
            g.op(10);
            const range = state.layout.layers[layer].ple;
            const src = try state.current(range);
            for (0..h.rows) |r| {
                const dst = try state.row(r, range);
                try g.b.copy(dst.buffer, dst.offset, src.buffer, src.offset, src.len);
            }
        }
    };
}
pub const Loader = struct {
    pub fn load(_: Loader, _: std.mem.Allocator, b: *B, _: *const cfg.Config, _: *cfg.Problem) !G {
        return .{ .b = b };
    }
};
test "Qwen4 engine owner: whole-path budget before allocation, shared rows, exact slot keeps and failed drain retention" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = @embedFile("fixtures/native-dense.json");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const E = @import("engine.zig").Engine(G);
    var b: B = .{};
    var o: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = 2, .budget = 0 };
    try t.expectError(error.Qwen4PathDoesNotFit, E.open(a, std.testing.io, path, &b, o, &p, Loader{}));
    try t.expectEqual(@as(usize, 0), b.allocs);
    o.budget = std.math.maxInt(u64);
    o.config_digest = @splat(0);
    try t.expectError(error.UnsupportedQwen4, E.open(a, std.testing.io, path, &b, o, &p, Loader{}));
    try t.expectEqual(@as(usize, 0), b.allocs);
    try t.expectEqualStrings("config.json changed during admission", p.name());
    o.config_digest = null;
    const e = try E.open(a, std.testing.io, path, &b, o, &p, Loader{});
    try t.expect(e.weights.input.buffer == null);
    try t.expectEqual(@as(usize, 0), b.maps);
    const left = try e.lease();
    const right = try e.lease();
    try t.expectError(error.Qwen4NoStreamSlot, e.lease());
    const begins = e.gpu.begins;
    try t.expectError(error.TokenOutOfRange, e.forward(&.{.{ .state = &left.state, .tokens = &.{999} }}, E.NoDraw{}, &p));
    try t.expectEqual(begins, e.gpu.begins);
    try t.expect(e.healthy());
    try e.forward(&.{ .{ .state = &left.state, .tokens = &.{ 3, 5 } }, .{ .state = &right.state, .tokens = &.{7} } }, E.NoDraw{}, &p);
    try t.expect(e.scratch.peak <= e.plan.scratch);
    try t.expect(b.held <= e.plan.device);
    try t.expectEqual(@as(usize, 3), e.gpu.project_rows);
    try t.expectEqual(@as(usize, 1), e.gpu.submits);
    try e.keep(left, 1);
    try e.keep(right, 1);
    try t.expectEqual(@as(usize, 1), left.state.pos);
    try t.expect(!left.has_logits);
    try t.expect(right.has_logits);
    const resident_release_drains = b.drains;
    try e.release(left);
    try t.expectEqual(resident_release_drains, b.drains);
    try t.expectEqual(left, try e.lease());
    try t.expectEqual(@as(usize, 0), left.state.pos);
    const held = b.held;
    e.fail();
    try t.expectError(error.Qwen4EngineFailed, e.release(left));
    try t.expect(left.leased);
    b.fail_drain = true;
    try t.expectError(error.PlantedDrain, e.close());
    try t.expectEqual(held, b.held);
    b.fail_drain = false;
    try e.close();
    try t.expectEqual(@as(usize, 0), b.held);
}

test "Qwen4 features: untraced Metal optional readout refuses before allocation or owner mutation" {
    const E = @import("engine.zig").Engine(RecordingGpu(.metal));
    var b: B = .{};
    var e: E = .{ .a = a, .backend = &b, .o = .{ .capacity = 32, .budget = 0 }, .slots = &.{} };
    e.c = undefined;
    e.c.layers = 2;
    try t.expect(e.trace == null);
    try t.expectError(error.Qwen4MetalReadoutUnsupported, e.keepFeatureSet(&.{0}, true));
    try t.expectEqual(@as(usize, 0), b.allocs + b.copies + b.held);
    try t.expect(!e.features and !e.tap_readout and e.tap_count == 0);
    e.c.hidden = 256;
    e.c.streams = 4;
    try e.keepFeatures(&.{0});
    try t.expect(e.features and !e.tap_readout and e.tap_count == 1);
    try t.expectEqual(@as(usize, 0), b.allocs + b.copies + b.held);
    try t.expectError(error.Qwen4MetalReadoutUnsupported, e.keepFeatureSet(&.{0}, true));
    try t.expect(e.features and !e.tap_readout and e.tap_count == 1);
}

test "Qwen4 engine owner: O(1) slot ownership rejects foreign, unleased, past-end, and unaligned pointers" {
    const E = @import("engine.zig").Engine(G);
    var b: B = .{};
    var slots: [4]E.Slot = undefined;
    for (&slots) |*slot| {
        slot.* = .{ .state = undefined, .last = &.{}, .leased = false };
    }
    var empty: E = .{ .a = a, .backend = &b, .o = .{ .capacity = 32, .budget = 0 }, .slots = &.{} };
    var foreign: E.State = undefined;
    try t.expectError(error.Qwen4ForeignStream, empty.slotOf(&foreign));

    var e: E = .{ .a = a, .backend = &b, .o = .{ .capacity = 32, .budget = 0 }, .slots = &slots };
    slots[0].leased = true;
    slots[2].leased = true;
    slots[3].leased = true;
    try t.expectEqual(&slots[0], try e.slotOf(&slots[0].state));
    try t.expectEqual(&slots[2], try e.slotOf(&slots[2].state));
    try t.expectEqual(&slots[3], try e.slotOf(&slots[3].state));
    try t.expectError(error.Qwen4ForeignStream, e.slotOf(&slots[1].state));
    try t.expectError(error.Qwen4ForeignStream, e.slotOf(&foreign));

    const base = @intFromPtr(&slots[0].state);
    const past_end: *E.State = @ptrFromInt(base + slots.len * @sizeOf(E.Slot));
    try t.expectError(error.Qwen4ForeignStream, e.slotOf(past_end));
    const before_base: *E.State = @ptrFromInt(base - @alignOf(E.State));
    try t.expectError(error.Qwen4ForeignStream, e.slotOf(before_base));
    const misaligned: *E.State = @ptrFromInt(base + @alignOf(E.State));
    try t.expectError(error.Qwen4ForeignStream, e.slotOf(misaligned));
}
