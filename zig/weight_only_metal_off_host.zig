//! Production constructors and dispatch traces against frozen main; physical output equality is a Metal gate.
const std = @import("std");
const t = std.testing;
const wo = @import("core").weight_only;
const Current = @import("core").weight_only_metal_adapter(wo, M);
const Main = @import("tests/fixtures/weight_only_metal_main.zig").Adapter(wo, M);
const plan = @import("src/families/qwen4/metal_tfq6_plan.zig");
const frozen = @import("src/families/qwen4/metal_tfq6_plan_main.zig");
const expert = @import("src/families/qwen4/metal_tfq6.zig");
const C = struct {
    extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
    extern "c" fn unsetenv([*:0]const u8) c_int;
};
const variables = [_][:0]const u8{ "TF_WO_SPLIT", "TF_QWEN4_EXPERT_BLOCKS", "TF_QWEN4_FAST_PROJ", "TF_QWEN4_FUSED_ARGMAX" };
const Saved = struct {
    values: [variables.len]?[:0]u8,
    fn take() !Saved {
        var saved: Saved = .{ .values = @splat(null) };
        errdefer for (saved.values) |value| {
            if (value) |v| t.allocator.free(v);
        };
        const environment = @import("sys").environment;
        const prior = [_]?[]const u8{
            environment.rawText("TF_WO_SPLIT"),        environment.rawText("TF_QWEN4_EXPERT_BLOCKS"),
            environment.rawText("TF_QWEN4_FAST_PROJ"), environment.rawText("TF_QWEN4_FUSED_ARGMAX"),
        };
        for (prior, &saved.values) |raw, *value|
            if (raw) |text| {
                value.* = try t.allocator.dupeSentinel(u8, text, 0);
            };
        return saved;
    }
    fn restore(s: Saved) void {
        for (variables, s.values) |name, value| {
            if (value) |v| {
                _ = C.setenv(name, v, 1);
                t.allocator.free(v);
            } else _ = C.unsetenv(name);
        }
    }
};
fn setting(name: [:0]const u8, value: ?[:0]const u8) !void {
    try t.expectEqual(@as(c_int, 0), if (value) |v| C.setenv(name, v, 1) else C.unsetenv(name));
}
const Event = struct { kind: u8, a: u64 = 0, b: u64 = 0, c: u64 = 0 };
const M = struct {
    var events: [512]Event = undefined;
    var used: usize = 0;
    var live: usize = 0;
    var tensor = false;
    var selected: u64 = 0;
    /// A pipeline this device cannot make.
    var refuse: ?[]const u8 = null;
    fn event(kind: u8, a: u64, b: u64, c: u64) void {
        events[used] = .{ .kind = kind, .a = a, .b = b, .c = c };
        used += 1;
    }
    pub const ResourceOptions = struct {
        pub const private: ResourceOptions = .{};
    };
    pub const Device = struct {
        id: usize = 1,
        pub fn tensorUnits(_: Device) bool {
            return tensor;
        }
        pub fn buffer(_: Device, len: usize, _: ResourceOptions) !Buffer {
            event(11, len, 0, 0);
            live += 1;
            return .{ .id = 99 };
        }
    };
    pub const CompileOptions = struct {
        language: usize = 400,
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, text: []const u8, options: CompileOptions) !Library {
            if (text.len == 0) return error.EmptySource;
            event(1, options.language, 0, 0);
            return .{};
        }
        pub fn deinit(_: Library) void {
            event(2, 0, 0, 0);
        }
    };
    pub const Pipeline = struct {
        symbol: u64,
        pub fn init(_: Device, _: Library, name: []const u8, indirect: bool) !Pipeline {
            try t.expect(!indirect);
            if (refuse) |v| if (std.mem.eql(u8, v, name)) return error.PipelineRefused;
            const symbol = std.hash.Wyhash.hash(0, name);
            event(3, symbol, 0, 0);
            live += 1;
            return .{ .symbol = symbol };
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 256;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn deinit(p: Pipeline) void {
            live -= 1;
            event(4, p.symbol, 0, 0);
        }
    };
    pub const Buffer = struct {
        id: usize,
        pub fn deviceId(_: Buffer) usize {
            return 1;
        }
        pub fn length(_: Buffer) usize {
            return 1 << 28;
        }
        pub fn gpuAddress(b: Buffer) usize {
            return b.id << 32;
        }
        pub fn deinit(b: Buffer) void {
            live -= 1;
            event(12, b.id, 0, 0);
        }
    };
    pub const Size = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(x: usize, y: usize, z: usize) Size {
            return .{ .width = x, .height = y, .depth = z };
        }
    };
    pub const ComputeEncoder = struct {
        pub fn deviceId(_: ComputeEncoder) usize {
            return 1;
        }
        pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
            selected = p.symbol;
            event(5, p.symbol, 0, 0);
        }
        pub fn setBuffer(_: ComputeEncoder, b: Buffer, offset: usize, index: usize) void {
            event(6, b.id, offset, index);
        }
        pub fn setBytes(_: ComputeEncoder, bytes: []const u8, index: usize) void {
            event(7, std.hash.Wyhash.hash(0, bytes), bytes.len, index);
        }
        pub fn dispatchGroups(_: ComputeEncoder, grid: Size, threads: Size) void {
            event(8, grid.width, grid.height, grid.depth);
            event(9, threads.width, threads.height, threads.depth);
        }
        pub fn barrier(_: ComputeEncoder) void {
            event(10, 0, 0, 0);
        }
    };
};

fn compare(p: wo.Params) !void {
    const sizes = try wo.validate(p);
    const lens = [_]usize{ sizes.x, sizes.weight, sizes.scales, sizes.biases, sizes.out };
    var main_views: [5]Main.View = undefined;
    var current_views: [5]Current.View = undefined;
    for (&main_views, &current_views, lens, 1..) |*old, *now, len, id| {
        old.* = .{ .buffer = .{ .id = id }, .len = len };
        now.* = .{ .buffer = .{ .id = id }, .len = len };
    }
    M.used = 0;
    var baseline = try Main.Kernels.load(.{}, "frozen main source", false);
    try baseline.encode(.{}, p, main_views[0], main_views[1], main_views[2], main_views[3], main_views[4]);
    baseline.deinit();
    const n = M.used;
    var expected: [512]Event = undefined;
    @memcpy(expected[0..n], M.events[0..n]);
    try t.expectEqual(@as(usize, 0), M.live);
    M.used = 0;
    var current = try Current.Kernels.load(.{}, "current production source", false);
    try t.expect(current.woPipe(.split) == null and current.split_bad_groups == null);
    try t.expectEqual(@as(usize, 1), current.count);
    try current.encode(.{}, p, current_views[0], current_views[1], current_views[2], current_views[3], current_views[4]);
    current.deinit();
    try t.expectEqual(@as(usize, 0), M.live);
    try t.expectEqual(n, M.used);
    try t.expectEqualDeep(expected[0..n], M.events[0..M.used]);
}

test "small-row frozen main: actual unset/0 constructors, allocations and dispatch at both block settings" {
    if (@import("builtin").os.tag == .windows or @sizeOf(usize) < 8) return error.SkipZigTest;
    const saved = try Saved.take();
    defer saved.restore();
    try setting("TF_QWEN4_FAST_PROJ", "0");
    try setting("TF_QWEN4_FUSED_ARGMAX", "0");
    for ([_]?[:0]const u8{ null, "0" }) |split| for ([_]?[:0]const u8{ null, "0", "1" }) |blocks| {
        try setting("TF_WO_SPLIT", split);
        try setting("TF_QWEN4_EXPERT_BLOCKS", blocks);
        for ([_]bool{ false, true }) |tensor| {
            M.tensor = tensor;
            const wants = if (blocks) |raw| raw[0] == '1' else false;
            if (wants and !tensor) {
                try t.expectError(error.InvalidEnvironment, expert.blocksEnabled(tensor));
                try t.expectError(error.InvalidEnvironment, expert.blockScratch(256, 512, 8, tensor, false));
                continue;
            }
            const on = try expert.blocksEnabled(tensor);
            try t.expectEqual(wants, on);
            for ([_]usize{ 1, 2, 8, 9, 32, 33 }) |rows| {
                const bytes = plan.switchScratch(256, 512, rows, on, false);
                if (!on) try t.expectEqual(frozen.switchScratch(256, 512, rows, false, false, tensor), bytes) else try t.expect(bytes > 0);
                for ([_]wo.Format{ .bf16, .mlx4, .mlx8, .fp8, .f16 }) |format|
                    try compare(.{ .rows = @intCast(rows), .n = 7, .k = 192, .format = format, .group = 64, .scale_kind = .bf16 });
            }
        }
    };
}

test "small-row production readers: malformed and blank flags refuse before any pipeline allocation" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const saved = try Saved.take();
    defer saved.restore();
    try setting("TF_QWEN4_FAST_PROJ", "0");
    try setting("TF_QWEN4_FUSED_ARGMAX", "0");
    for ([_][:0]const u8{ "", " ", "\t", "\n", "true", "2", " 1" }) |raw| {
        try setting("TF_WO_SPLIT", raw);
        M.used = 0;
        try t.expectError(error.InvalidEnvironment, Current.Kernels.load(.{}, "current source", false));
        try t.expectEqual(@as(usize, 0), M.used);
        try setting("TF_QWEN4_EXPERT_BLOCKS", raw);
        const blank = std.mem.trim(u8, raw, " \t\n").len == 0;
        if (blank) try t.expect(!try expert.blocksEnabled(true)) else try t.expectError(error.InvalidEnvironment, expert.blocksEnabled(true));
    }
}

fn viewsFor(p: wo.Params) ![5]Current.View {
    const sizes = try wo.validate(p);
    var views: [5]Current.View = undefined;
    for (&views, [_]usize{ sizes.x, sizes.weight, sizes.scales, sizes.biases, sizes.out }, 1..) |*view, len, id|
        view.* = .{ .buffer = .{ .id = id }, .len = len };
    return views;
}

test "small-row split: production launches each split kernel its plan names and loads faults only for contracts" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const saved = try Saved.take();
    defer saved.restore();
    try setting("TF_QWEN4_FAST_PROJ", "0");
    try setting("TF_QWEN4_FUSED_ARGMAX", "0");
    try setting("TF_WO_SPLIT", "1");
    const cases = .{
        .{ 2, 7, 192, "tf_weight_only_split" },      .{ 9, 7, 192, "tf_weight_only_split" },
        .{ 9, 256, 192, "tf_weight_only_tile" },     .{ 9, 256, 2048, "tf_weight_only_parts_sum" },
        .{ 9, 7, 160, "tf_weight_only_projection" },
    };
    M.used = 0;
    var current = try Current.Kernels.load(.{}, "current source", false);
    try t.expect(current.splitSet() != null and current.split_bad_groups == null and current.scratch != null);
    inline for (cases) |c| {
        const p: wo.Params = .{ .rows = c[0], .n = c[1], .k = c[2], .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const v = try viewsFor(p);
        try current.encode(.{}, p, v[0], v[1], v[2], v[3], v[4]);
        try t.expectEqual(std.hash.Wyhash.hash(0, c[3]), M.selected);
    }
    current.deinit();
    M.used = 0;
    var controls = try Current.Kernels.loadWithOptions(.{}, "contract source", true, .{ .wo = .{ .split = true } });
    try t.expect(controls.splitSet() != null and controls.split_bad_groups != null);
    inline for (cases, 0..) |c, i| if (i < 4) {
        const p: wo.Params = .{ .rows = c[0], .n = c[1], .k = c[2], .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const v = try viewsFor(p);
        try t.expect(try controls.encodeSplit(controls.split_bad_groups.?, .{}, p, v[0], v[1], v[2], v[3], v[4], 0));
        try t.expectEqual(std.hash.Wyhash.hash(0, c[3] ++ "_bad_groups"), M.selected);
    };
    controls.deinit();
    try t.expectEqual(@as(usize, 0), M.live);
}

test "small-row split: the kernel and its contract record hold the partials the planner fills" {
    const declared = std.fmt.comptimePrint("threadgroup float part[{d}];", .{wo.split.partial_floats});
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("kernels/metal/core/weight_only_split.metal"), declared));
    var records: usize = 0;
    for (@import("core").contract.registry.all_metal) |record| if (std.mem.startsWith(u8, record.name, "weight-only tf_weight_only_split")) {
        try t.expectEqual(@as(usize, wo.split.partial_floats * @sizeOf(f32)), record.tg_memory);
        records += 1;
    };
    try t.expectEqual(@as(usize, 2), records);
}

test "small-row split: one missing kernel turns the set off, and an oversized column stride is refused" {
    const p: wo.Params = .{ .rows = 2, .n = 7, .k = 192, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const v = try viewsFor(p);
    M.used = 0;
    M.refuse = "tf_weight_only_tile";
    var partial = try Current.Kernels.loadWithOptions(.{}, "current source", false, .{ .wo = .{ .split = true } });
    M.refuse = null;
    try t.expect(partial.splitSet() == null);
    try partial.encode(.{}, p, v[0], v[1], v[2], v[3], v[4]);
    try t.expectEqual(std.hash.Wyhash.hash(0, "tf_weight_only_projection"), M.selected);
    partial.deinit();
    M.used = 0;
    var full = try Current.Kernels.loadWithOptions(.{}, "current source", false, .{ .wo = .{ .split = true } });
    try t.expect(try full.encodeColumns(.{}, p, v[0], v[1], v[2], v[3], v[4], 7));
    for ([_]usize{ 6, 8, std.math.maxInt(c_int), std.math.maxInt(c_int) + 1, std.math.maxInt(usize) }) |stride|
        try t.expectError(error.WeightOnlyShape, full.encodeColumns(.{}, p, v[0], v[1], v[2], v[3], v[4], stride));
    full.deinit();
    try t.expectEqual(@as(usize, 0), M.live);
}
