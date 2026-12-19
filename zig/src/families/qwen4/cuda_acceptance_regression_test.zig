//! Record target dispatch and exercise CUDA RoPE cache retries through the production adapters.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const sf = @import("cuda_safetensors_experts.zig");
const rope = @import("dflash2_rope.zig");

const C = struct {
    pub const Driver = struct {};
    pub const Module = void;
    pub const Function = u8;
    pub const Stream = struct { d: *const Driver, handle: u8 = 0 };
    pub const Context = struct {
        d: *const Driver,
        pub fn makeCurrent(_: @This()) !void {}
    };
    pub const norms = struct {
        pub const Norms = void;
    };
    pub const block_attention = struct {
        pub const BlockAttention = void;
    };
    var live: usize = 0;
    var allocations: usize = 0;
    var table_writes: usize = 0;
    var position_writes: usize = 0;
    var launches: usize = 0;
    var fail_table = false;
    var fail_positions = false;
    pub const DeviceBuffer = struct {
        d: *const Driver,
        ptr: u64,
        len: usize,
        fn bytes(b: @This()) []u8 {
            return @as([*]u8, @ptrFromInt(b.ptr))[0..b.len];
        }
        pub fn alloc(d: *const Driver, n: usize) !@This() {
            const data = try a.alloc(u8, n);
            @memset(data, 0xa5);
            live += 1;
            allocations += 1;
            return .{ .d = d, .ptr = @intFromPtr(data.ptr), .len = n };
        }
        pub fn free(b: *@This()) void {
            a.free(b.bytes());
            live -= 1;
        }
        pub fn at(b: @This(), offset: usize) !u64 {
            if (offset > b.len) return error.Invalid;
            return b.ptr + offset;
        }
        pub fn uploadAsync(b: @This(), offset: usize, data: []const u8, _: u8) !void {
            if (b.len == 4096) {
                position_writes += 1;
                @memcpy(b.bytes()[offset..][0..data.len], data);
                if (fail_positions) {
                    fail_positions = false;
                    return error.OutOfMemory;
                }
            } else {
                table_writes += 1;
                if (fail_table) {
                    fail_table = false;
                    return error.OutOfMemory;
                }
                @memcpy(b.bytes()[offset..][0..data.len], data);
            }
        }
    };
    pub const Args = struct {
        pub fn add(_: *@This(), _: anytype) void {}
    };
    pub const launch = struct {
        const Dim = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
        const Config = struct { grid: Dim, block: Dim, shared: u32 = 0 };
        pub fn launch(_: Function, _: Config, _: Stream, _: *Args) !void {
            launches += 1;
        }
    };
    pub const grouped = struct {
        pub const Plan = struct {};
        var routed_tile: usize = 0;
        pub fn maxItems(pairs: usize, experts_n: usize, tile: usize) usize {
            return @min(pairs, experts_n) + pairs / tile;
        }
        pub const Router = struct {
            pub fn route(_: @This(), _: Stream, _: u64, _: usize, _: usize, tile: usize, _: Plan) !void {
                routed_tile = tile;
            }
        };
    };
    pub const experts = struct {
        pub const Format = enum { nvfp4, fp8g, bf16 };
        pub const Layer = struct { format: Format };
        pub const Rows = struct { x: u64, stride: usize, slots: usize };
        pub const Epi = enum { up, down_bf16 };
        pub const Nvfp4Experts = struct {};
        pub const Fp8Experts = struct {};
        pub const Bf16Experts = struct {};
        var calls: usize = 0;
        var prompt_calls: usize = 0;
        var epilogues: [2]Epi = undefined;
        pub fn promptTile(_: Format) usize {
            return 64;
        }
        pub const Grouped = struct {
            nvfp4: ?*const Nvfp4Experts = null,
            fp8g: ?*const Fp8Experts = null,
            bf16: ?*const Bf16Experts = null,
            fn record(epi: Epi) void {
                epilogues[calls] = epi;
                calls += 1;
            }
            pub fn decode(_: @This(), _: Stream, epi: Epi, _: Rows, _: Layer, _: grouped.Plan, _: u64, _: usize, _: usize, tile: usize, _: i32) !void {
                try t.expectEqual(@as(usize, 16), tile);
                record(epi);
            }
            pub fn prompt(_: @This(), _: Stream, epi: Epi, _: Rows, _: Layer, _: grouped.Plan, _: u64, _: usize, _: usize, tile: usize, _: i32) !void {
                try t.expectEqual(@as(usize, 64), tile);
                prompt_calls += 1;
                record(epi);
            }
        };
    };
};

const B = @import("cuda_storage.zig").Backend(C);
const T = @import("arena.zig").Arena(B).Tensor;
const K = @import("cuda_dflash2_kernels.zig").Kernels(C);

fn tensor(d: *const C.Driver, rows: usize, width: usize, kind: @import("arena.zig").Kind) T {
    const bytes = rows * width * kind.bytes();
    return .{ .buffer = .{ .d = d, .ptr = 0x10000, .len = bytes }, .offset = 0, .rows = rows, .width = width, .kind = kind, .allocation_bytes = bytes };
}

test "Qwen4 safetensors experts: both target epilogues keep NVFP4 decode across the prompt threshold" {
    const E = sf.Experts(C);
    var d: C.Driver = .{};
    var be: B = .{ .driver = &d, .stream = .{ .d = &d } };
    var gpu = .{ .backend = &be };
    var layers: [1]@typeInfo(@FieldType(E, "layers")).pointer.child = undefined;
    var e: E = .{ .a = a, .router_mod = {}, .router = .{}, .kernels = .{ .nvfp4 = .{} }, .plan_buf = undefined, .plan = .{}, .route_fn = 1, .mix_fn = 2, .layers = &layers, .max_rows = 2048, .experts = 256, .hidden = 128, .intermediate = 128, .row_major = false };
    for (std.enums.values(C.experts.Format)) |format| {
        e.kernels = switch (format) {
            .nvfp4 => .{ .nvfp4 = .{} },
            .fp8g => .{ .fp8g = .{} },
            .bf16 => .{ .bf16 = .{} },
        };
        layers[0].view = .{ .format = format };
        for ([_]usize{ 1, 8, 16, 32, 63, 64, 65, 96, 128, 512, 2048 }) |rows| {
            C.experts.calls = 0;
            C.experts.prompt_calls = 0;
            const x = tensor(&d, rows, 128, .bf16);
            const scores = tensor(&d, rows, 256, .bf16);
            const picks = tensor(&d, rows, 8, .i32);
            const weights = tensor(&d, rows, 8, .bf16);
            const gate = tensor(&d, rows, 1, .bf16);
            const acts = tensor(&d, rows, 8 * 128, .bf16);
            try e.forward(&gpu, 0, x, scores, gate, x, picks, weights, acts, acts, x);
            const prompt = format != .nvfp4 and rows >= 64;
            try t.expectEqual(@as(usize, if (prompt) 64 else 16), C.grouped.routed_tile);
            try t.expectEqual(@as(usize, if (prompt) 2 else 0), C.experts.prompt_calls);
            try t.expectEqualSlices(C.experts.Epi, &.{ .up, .down_bf16 }, &C.experts.epilogues);
            try t.expectEqual(@as(usize, 2), C.experts.calls);
        }
    }
}

fn expectTable(k: *K, positions: []const u64) !void {
    const words = try rope.build(a, positions, 128, 1e7);
    defer a.free(words);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(words), k.rope_table.buffer.?.bytes()[0 .. words.len * 4]);
    const uploaded = std.mem.bytesAsSlice(i32, k.small.bytes()[0 .. positions.len * 4]);
    for (uploaded, positions) |got, want| try t.expectEqual(@as(i32, @intCast(want)), got);
}

test "Qwen4 DFlash2 CUDA RoPE: failed growing upload and position writes invalidate the previous key" {
    const Failure = enum { growing_table, reused_table, positions };
    const small_pos = [_]u64{7};
    const big_pos = [_]u64{ 101, 102, 103, 104, 105, 106, 107, 108 };
    for (std.enums.values(Failure)) |failure| {
        var d: C.Driver = .{};
        const context: C.Context = .{ .d = &d };
        var be: B = .{ .driver = &d, .stream = .{ .d = &d }, .context = &context };
        var k: K = .{ .a = a, .b = &be, .draft = {}, .topk_module = {}, .rows_module = {}, .conv_fn = 0, .rope_fn = 3, .heads_fn = 0, .topk_fn = 0, .rows_fn = 0, .norms = {}, .attention = {}, .small = try be.allocate(4096) };
        defer be.release(k.small);
        defer k.rope_table.deinit(&be);
        const one = tensor(&d, 1, 128, .bf16);
        const eight = tensor(&d, 8, 128, .bf16);
        try k.rope(one, &small_pos, 1, 128, 1e7, one);
        try expectTable(&k, &small_pos);
        if (failure == .reused_table) {
            try k.rope(eight, &big_pos, 1, 128, 1e7, eight);
            try k.rope(one, &small_pos, 1, 128, 1e7, one);
        }
        const allocations = C.allocations;
        const launches = C.launches;
        C.fail_table = failure != .positions;
        C.fail_positions = failure == .positions;
        try t.expectError(error.OutOfMemory, k.rope(eight, &big_pos, 1, 128, 1e7, eight));
        try t.expectEqual(launches, C.launches);
        try t.expectEqual(@as(usize, 0), k.last_pos_len);
        try t.expectEqual(allocations + @intFromBool(failure == .growing_table), C.allocations);
        const writes = C.table_writes;
        const pos_writes = C.position_writes;
        try k.rope(one, &small_pos, 1, 128, 1e7, one);
        try t.expectEqual(writes + 1, C.table_writes);
        try t.expectEqual(pos_writes + 1, C.position_writes);
        try expectTable(&k, &small_pos);
        try k.rope(one, &small_pos, 1, 128, 1e7, one);
        try t.expectEqual(writes + 1, C.table_writes);
        try t.expectEqual(pos_writes + 1, C.position_writes);
        try t.expectEqual(launches + 2, C.launches);
        try k.rope(eight, &big_pos, 1, 128, 1e7, eight);
        try expectTable(&k, &big_pos);
    }
    try t.expectEqual(@as(usize, 0), C.live);
}
