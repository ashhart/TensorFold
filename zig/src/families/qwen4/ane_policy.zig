//! The fp16 Neural Engine prompt share is selected explicitly, on any chip whose ANE answers.
const std = @import("std");
pub const default_columns: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity with the GPU path.
pub const exact_output_qualified = false;
/// 32 MiB stays the measured bound; this family's programs hold no more and it remains a safe price.
pub const build_runtime_overhead: ?u64 = 32 << 20;

/// A share owns whole 512-column groups of the projection and always leaves the GPU a compilable tail.
pub fn requested(n: u32, intermediate: usize) bool {
    if (n == 0 or n >= intermediate or n % 512 != 0) return false;
    return (intermediate - n) % 64 == 0;
}

pub fn columns(value: ?[]const u8, intermediate: usize) !u32 {
    const n = if (value) |text| try std.fmt.parseInt(u32, text, 10) else default_columns;
    if (n != 0 and !requested(n, intermediate)) return error.BadAneColumns;
    return n;
}

test "ANE policy: the default is off and an explicit column count selects the opt-in" {
    try std.testing.expectEqual(@as(u32, 0), try columns(null, 6144));
    try std.testing.expectEqual(@as(u32, 0), try columns("0", 6144));
    try std.testing.expectEqual(@as(u32, 2048), try columns("2048", 6144));
    try std.testing.expect(!requested(0, 6144));
    try std.testing.expect(requested(2048, 6144));
    try std.testing.expect(!exact_output_qualified);
}

test "ANE policy: malformed, oversized and off-pipeline overrides keep refusing" {
    try std.testing.expectError(error.InvalidCharacter, columns("", 6144));
    try std.testing.expectError(error.Overflow, columns("-1", 6144));
    try std.testing.expectError(error.InvalidCharacter, columns("no", 6144));
    try std.testing.expectError(error.Overflow, columns("4294967296", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("12", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("6144", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("6208", 6144));
}

test "ANE share default-off: Metal ANE-capable engine stays disabled and matches baseline logits bit-for-bit" {
    const t = std.testing;
    const a = t.allocator;
    const cfg = @import("config.zig");
    const n = @import("../../../tests/qwen4/numeric_gpu.zig");
    const MetalAne = struct {
        pub const Storage = n.B;
        pub const kind: @import("native_admission.zig").Backend = .metal;
        pub const has_ane = true;
        inner: n.G,
        share: ?*const struct { columns: u32 } = null,
        drain_calls: usize = 0,
        pub fn begin(g: *@This()) !void {
            return g.inner.begin();
        }
        pub fn submit(g: *@This()) !void {
            return g.inner.submit();
        }
        pub fn discard(g: *@This()) void {
            g.inner.discard();
        }
        pub fn deinitDrained(g: *@This()) void {
            g.inner.deinitDrained();
        }
        pub fn loadShare(_: *@This(), _: std.mem.Allocator, _: *@import("reader.zig").Reader, _: u32) !void {
            return error.UnexpectedAneCall;
        }
        pub fn shareStart(_: *@This(), _: usize, _: n.Tensor) !?[2]u64 {
            return error.UnexpectedAneCall;
        }
        pub fn projectTail(_: *@This(), _: n.Model.Matrix, _: usize, _: n.Tensor, _: n.Tensor) !void {
            return error.UnexpectedAneCall;
        }
        pub fn shareMerge(_: *@This(), _: [2]u64, _: n.Tensor, _: n.Tensor, _: n.Tensor) !void {
            return error.UnexpectedAneCall;
        }
        pub fn shareDrain(g: *@This()) !void {
            if (g.share != null) return error.UnexpectedAneCall;
            g.drain_calls += 1;
        }
        pub fn project(g: *@This(), w: n.Model.Matrix, x: n.Tensor, y: n.Tensor) !void {
            return g.inner.project(w, x, y);
        }
        pub fn hcNorm(g: *@This(), nm: n.Model.Norm, x: n.Tensor, sums: n.Tensor, y: n.Tensor, eps: f32) !void {
            return g.inner.hcNorm(nm, x, sums, y, eps);
        }
        pub fn hcActivation(g: *@This(), x: n.Tensor, y: n.Tensor, streams: usize, injection: bool) !void {
            return g.inner.hcActivation(x, y, streams, injection);
        }
        pub fn hcMix(g: *@This(), up: n.Tensor, x: n.Tensor, y: n.Tensor, sums: n.Tensor) !void {
            return g.inner.hcMix(up, x, y, sums);
        }
        pub fn writeback(g: *@This(), x: n.Tensor, branch: n.Tensor, injection: n.Tensor, y: n.Tensor) !void {
            return g.inner.writeback(x, branch, injection, y);
        }
        pub fn swiglu(g: *@This(), gate: n.Tensor, up: n.Tensor, y: n.Tensor) !void {
            return g.inner.swiglu(gate, up, y);
        }
        pub fn delta(g: *@This(), w: n.Model.Linear, state: anytype, layer: usize, x: n.Tensor, y: n.Tensor, sums: n.Tensor) !void {
            return g.inner.delta(w, state, layer, x, y, sums);
        }
        pub fn indexed(g: *@This(), sc: *n.Scratch, w: n.Model.Indexed, state: anytype, layer: usize, x: n.Tensor, y: n.Tensor) !void {
            return g.inner.indexed(sc, w, state, layer, x, y);
        }
        pub fn ple(g: *@This(), sc: *n.Scratch, w: n.Model.Ple, state: anytype, layer: usize, pr: n.Tensor, h: n.Tensor, gt: n.Tensor, nm: n.Tensor, cin: n.Tensor) !void {
            return g.inner.ple(sc, w, state, layer, pr, h, gt, nm, cin);
        }
    };
    const MetalAneLoader = struct {
        pub fn load(_: @This(), _: std.mem.Allocator, b: *n.B, c: *const cfg.Config, _: *cfg.Problem) !MetalAne {
            return .{ .inner = .{ .b = b, .c = c } };
        }
    };
    const BaseE = @import("engine.zig").Engine(n.G);
    const AneE = @import("engine.zig").Engine(MetalAne);
    const Cap = struct {
        out: []u16,
        pub fn encode(c: @This(), _: anytype, logits: n.Tensor, _: anytype) !void {
            @memcpy(c.out, n.bits(logits));
        }
    };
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
    try @import("reader_fixture.zig").writeNonzero(tmp, mem, &c);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const opts: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64) };
    try t.expectEqual(@as(u32, 0), opts.ane_columns);
    var b0: n.B = .{};
    const e0 = try BaseE.open(a, std.testing.io, path, &b0, opts, &p, n.Loader{});
    defer e0.close() catch unreachable;
    var b1: n.B = .{};
    const e1 = try AneE.open(a, std.testing.io, path, &b1, opts, &p, MetalAneLoader{});
    defer e1.close() catch unreachable;
    try t.expectEqual(@as(u32, 0), e1.o.ane_columns);
    try t.expectEqual(@as(u64, 0), e1.plan.ane);
    try t.expect(e1.gpu.share == null);
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6 }; // > streams (2), so prompt MLP would split if ANE were enabled
    const out0 = try mem.alloc(u16, tokens.len * e0.c.vocab);
    const out1 = try mem.alloc(u16, tokens.len * e1.c.vocab);
    const s0 = try e0.lease();
    const s1 = try e1.lease();
    try e0.forward(&.{.{ .state = &s0.state, .tokens = &tokens }}, Cap{ .out = out0 }, &p);
    try e1.forward(&.{.{ .state = &s1.state, .tokens = &tokens }}, Cap{ .out = out1 }, &p);
    try t.expectEqual(@as(usize, 1), e1.gpu.drain_calls);
    try t.expectEqualSlices(u16, out0, out1);
}
