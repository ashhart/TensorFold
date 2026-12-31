// Host unit tests for NemoChonk CUDA serve_engine runtime env, snapshot relay cleanup, and error diagnostics.
const std = @import("std");
const se = @import("serve_engine.zig");

const A = std.mem.Allocator;

test "serve_engine: RuntimeEnv reads defaults without panic and rejects invalid TP graph / RoCE cap values" {
    const t = std.testing;
    const Map = struct {
        tp_graphs: ?[]const u8 = null,
        head_screen: ?[]const u8 = null,
        roce_kb: ?[]const u8 = null,
        pub fn get(self: @This(), name: []const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "TF_NEMOCHONK_TP_GRAPHS")) return self.tp_graphs;
            if (std.mem.eql(u8, name, "TF_NEMOCHONK_HEAD_SCREEN")) return self.head_screen;
            if (std.mem.eql(u8, name, "TF_ROCE_MAX_KB")) return self.roce_kb;
            return null;
        }
    };
    const def = try se.RuntimeEnv.readFrom(Map{}, true);
    try t.expect(def.use_tp_graphs);
    try t.expect(def.use_head_screen);
    try t.expectEqual(@as(usize, 4096), def.roce_kb);

    const custom = try se.RuntimeEnv.readFrom(Map{ .tp_graphs = "0", .head_screen = "0", .roce_kb = "512" }, false);
    try t.expect(!custom.use_tp_graphs);
    try t.expect(!custom.use_head_screen);
    try t.expectEqual(@as(usize, 512), custom.roce_kb);

    try t.expectError(error.InvalidEnvironment, se.RuntimeEnv.readFrom(Map{ .tp_graphs = "2" }, true));
    try t.expectError(error.InvalidEnvironment, se.RuntimeEnv.readFrom(Map{ .head_screen = "2" }, true));
    try t.expectError(error.InvalidEnvironment, se.RuntimeEnv.readFrom(Map{ .roce_kb = "0" }, true));
    try t.expectError(error.InvalidEnvironment, se.RuntimeEnv.readFrom(Map{ .roce_kb = "4194304" }, true));
    try t.expectError(error.InvalidEnvironment, se.RuntimeEnv.readFrom(Map{ .roce_kb = "bad" }, true));
}

test "serve_engine: snapshot save frees snapshot once on df2 failure and on TP relay failure" {
    const t = std.testing;
    const MockSnap = struct {
        buf: []u8,
        extra: ?[]u8 = null,
        frees: *usize,
        pub fn deinit(s: *@This(), a: A) void {
            s.frees.* += 1;
            if (s.extra) |x| a.free(x);
            a.free(s.buf);
            a.destroy(s);
        }
    };
    const Ops = struct {
        a: A,
        frees: *usize,
        fail_extra: bool = false,
        fail_relay: bool = false,
        pub fn saveBase(o: @This()) !*MockSnap {
            const s = try o.a.create(MockSnap);
            errdefer o.a.destroy(s);
            const buf = try o.a.alloc(u8, 32);
            s.* = .{ .buf = buf, .frees = o.frees };
            return s;
        }
        pub fn attachExtra(o: @This(), s: *MockSnap) !void {
            if (o.fail_extra) return error.DFlashSaveFailed;
            s.extra = try o.a.alloc(u8, 16);
        }
        pub fn relay(o: @This(), _: *MockSnap) !void {
            if (o.fail_relay) return error.PeerRelayFailed;
        }
    };

    var frees: usize = 0;
    try t.expectError(error.DFlashSaveFailed, se.saveSnapWithRelay(MockSnap, t.allocator, Ops{ .a = t.allocator, .frees = &frees, .fail_extra = true }));
    try t.expectEqual(@as(usize, 1), frees);

    frees = 0;
    try t.expectError(error.PeerRelayFailed, se.saveSnapWithRelay(MockSnap, t.allocator, Ops{ .a = t.allocator, .frees = &frees, .fail_relay = true }));
    try t.expectEqual(@as(usize, 1), frees);

    frees = 0;
    const ok = try se.saveSnapWithRelay(MockSnap, t.allocator, Ops{ .a = t.allocator, .frees = &frees });
    try t.expectEqual(@as(usize, 0), frees);
    ok.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), frees);
}

test "serve_engine: words explains EXL3 and TP refusal errors" {
    const t = std.testing;
    try t.expect(se.words(null, error.UnsupportedTpExl3) != null);
    try t.expect(se.words(null, error.MixedExl3FfnPair) != null);
    try t.expect(se.words(null, error.Exl3KernelsNotLoaded) != null);
    try t.expect(se.words(null, error.CheckpointBytesDiffer) != null);
}
