//! The actual fast loader's off path and partial pack ownership on a recording device.
const std = @import("std");
const t = std.testing;
const fast = @import("metal_dflash2_fast.zig");
const mega = @import("dflash2_ops_fast.zig");
const fixtures = @import("qwen27_dflash").fixtures;

const Metal = struct {
    const State = struct { calls: usize = 0, live: usize = 0, tensor: bool = true };
    pub const Device = struct {
        state: *State,
        pub fn tensorUnits(d: @This()) bool {
            return d.state.tensor;
        }
        pub fn buffer(d: @This(), _: usize, _: u32) !Buffer {
            d.state.calls += 1;
            d.state.live += 1;
            return .{ .state = d.state };
        }
    };
    pub const Buffer = struct {
        state: *State,
        pub fn contents(_: @This()) [*]u8 {
            unreachable;
        }
        pub fn deinit(b: @This()) void {
            b.state.live -= 1;
        }
    };
    pub const Queue = struct {
        enabled: bool,
        pub fn isMetal4(q: @This()) bool {
            return q.enabled;
        }
    };
    pub const CommandSession = struct {};
    pub const ResourceOptions = struct {
        pub const shared = 1;
        pub const untracked = 2;
    };
    pub const CompileOptions = struct {
        pub fn mlx() @This() {
            return .{};
        }
    };
    pub const Pipeline = struct {
        state: *State,
        pub fn init(d: Device, _: Library, _: []const u8, _: bool) !@This() {
            d.state.calls += 1;
            d.state.live += 1;
            return .{ .state = d.state };
        }
        pub fn deinit(p: @This()) void {
            p.state.live -= 1;
        }
        pub fn maxThreads(_: @This()) usize {
            return 1024;
        }
        pub fn simdWidth(_: @This()) usize {
            return 32;
        }
    };
    pub const Library = struct {
        pub fn fromSource(d: Device, _: []const u8, _: CompileOptions) !@This() {
            d.state.calls += 1;
            return .{};
        }
        pub fn deinit(_: @This()) void {}
    };
};
const Top = struct {
    pub const contract = @import("core").bf16_topk;
};

test "Qwen4 DFlash2 fast: actual loader leaves off and non-tensor devices untouched" {
    const B = @import("metal_storage.zig").Backend(Metal);
    const F = fast.Fast(Metal, Top);
    inline for (.{ false, true }) |queue| inline for (.{ false, true }) |tensor| {
        var state: Metal.State = .{ .tensor = tensor };
        var b: B = .{ .device = .{ .state = &state }, .queue = .{ .enabled = queue } };
        var f = F.load(t.allocator, &b);
        if (queue and tensor) {
            try t.expect(f.hasMegaFused());
            try t.expect(state.calls > 0);
        } else {
            try t.expect(!f.hasMegaFused());
            try t.expectEqual(@as(usize, 0), state.calls);
        }
        f.deinit();
        try t.expectEqual(@as(usize, 0), state.live);
    };
}

const Pack = struct {
    calls: usize = 0,
    live: usize = 0,
    fail_at: ?usize = null,
};
const RecordingNax = struct {
    pub const Weight = struct {
        state: *Pack,
        pub fn deinit(v: @This()) void {
            v.state.live -= 1;
        }
    };
    pub const Bf16Src = struct { bytes: []const u8, n: usize };
    pub fn packBf16ConcatToQ8(state: *Pack, _: []const Bf16Src, _: usize) !Weight {
        const call = state.calls;
        state.calls += 1;
        if (state.fail_at) |at| if (call == at) return error.PlantedPackFailure;
        state.live += 1;
        return .{ .state = state };
    }
};
const K = struct {
    pub const NaxEngine = RecordingNax;
    engine: RecordingNax = .{},
    pub fn hasMegaFused(_: *@This()) bool {
        return true;
    }
    pub fn naxEngine(k: *@This()) ?*const RecordingNax {
        return &k.engine;
    }
};
const E = struct { backend: *struct { device: *Pack } };

test "Qwen4 DFlash2 fast: every failed production pack frees all earlier owned weights" {
    var store = try fixtures.Store.init(t.allocator);
    defer store.deinit();
    var graph = try store.graph(t.allocator);
    defer graph.deinit();
    graph.config.hidden = 2048;
    graph.config.intermediate = 6144;
    graph.config.heads = 16;
    graph.config.kv_heads = 2;
    graph.config.head_dim = 128;
    graph.config.rank = 32;
    var k: K = .{};
    for (0..34) |at| {
        var state: Pack = .{ .fail_at = if (at < 33) at else null };
        var backend: @typeInfo(@FieldType(E, "backend")).pointer.child = .{ .device = &state };
        var engine: E = .{ .backend = &backend };
        var owner = .{ .k = &k, .e = &engine };
        const weights = mega.Mega(E, K).init(&owner, &graph);
        if (at < 33) {
            try t.expect(weights == null);
            try t.expectEqual(at + 1, state.calls);
        } else {
            try t.expectEqual(@as(usize, 33), state.calls);
            weights.?.deinit();
        }
        try t.expectEqual(@as(usize, 0), state.live);
    }
}
