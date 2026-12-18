const std = @import("std");
const t = std.testing;
const C = @import("cuda");
const family = @import("qwen4").family;
const prefill = family.ple_prefill;
const Gpu = family.cuda_gpu.Gpu(C);
const Model = family.model.Model(Gpu.Storage);

const Driver = struct {
    const Copy = struct { to: u64, from: []const u8 };
    var a: std.mem.Allocator = undefined;
    var held: [64]?[]align(16) u8 = @splat(null);
    var copies: [64]Copy = undefined;
    var pending: usize = 0;
    var allocs: usize = 0;
    var frees: usize = 0;
    var early: usize = 0;
    var fail_copy: bool = false;
    var fail_event: bool = false;
    var fail_wait: bool = false;
    var source: usize = 0;
    var allocator_failed: bool = false;

    fn alloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) C.abi.Result {
        const bytes = a.alignedAlloc(u8, .@"16", len) catch {
            allocator_failed = true;
            return C.abi.error_not_ready;
        };
        for (&held) |*slot| if (slot.* == null) {
            slot.* = bytes;
            out.* = bytes.ptr;
            allocs += 1;
            return 0;
        };
        a.free(bytes);
        return C.abi.error_not_ready;
    }
    fn free(ptr: ?*anyopaque) callconv(.c) C.abi.Result {
        for (copies[0..pending]) |item| if (@intFromPtr(item.from.ptr) == @intFromPtr(ptr)) {
            early += 1;
        };
        for (&held) |*slot| if (slot.*) |bytes| {
            if (@intFromPtr(bytes.ptr) == @intFromPtr(ptr)) {
                a.free(bytes);
                slot.* = null;
                frees += 1;
                return 0;
            }
        };
        return 1;
    }
    fn copy(to: u64, from: ?*const anyopaque, len: usize, _: C.abi.Stream) callconv(.c) C.abi.Result {
        source = @intFromPtr(from);
        if (fail_copy) return C.abi.error_not_ready;
        copies[pending] = .{ .to = to, .from = @as([*]const u8, @ptrCast(from.?))[0..len] };
        pending += 1;
        return 0;
    }
    fn sync(_: C.abi.Stream) callconv(.c) C.abi.Result {
        if (fail_wait) return C.abi.error_not_ready;
        for (copies[0..pending]) |item| {
            const dst: [*]u8 = @ptrFromInt(item.to);
            @memcpy(dst[0..item.from.len], item.from);
        }
        pending = 0;
        return 0;
    }
    fn event(out: *C.abi.Event, _: c_uint) callconv(.c) C.abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn record(_: C.abi.Event, _: C.abi.Stream) callconv(.c) C.abi.Result {
        return if (fail_event) C.abi.error_not_ready else 0;
    }
    fn query(_: C.abi.Event) callconv(.c) C.abi.Result {
        return if (pending != 0) C.abi.error_not_ready else 0;
    }
    fn eventSync(_: C.abi.Event) callconv(.c) C.abi.Result {
        return sync(null);
    }
    fn destroy(_: C.abi.Event) callconv(.c) C.abi.Result {
        return 0;
    }
    fn current(_: C.abi.Context) callconv(.c) C.abi.Result {
        return 0;
    }
    fn init(allocator: std.mem.Allocator) C.Driver {
        a = allocator;
        pending = 0;
        allocs = 0;
        frees = 0;
        early = 0;
        source = 0;
        allocator_failed = false;
        fail_copy = false;
        fail_event = false;
        fail_wait = false;
        var d: C.Driver = undefined;
        d.api.cuMemHostAlloc = alloc;
        d.api.cuMemFreeHost = free;
        d.api.cuMemcpyHtoDAsync_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        d.api.cuEventCreate = event;
        d.api.cuEventRecord = record;
        d.api.cuEventQuery = query;
        d.api.cuEventSynchronize = eventSync;
        d.api.cuEventDestroy_v2 = destroy;
        d.api.cuCtxSetCurrent = current;
        return d;
    }
    fn settle(d: *const C.Driver) void {
        fail_wait = false;
        C.copy_source.synchronizeStream(d, null) catch unreachable;
        C.copy_source.dropSpares(d, C.copy_source.current());
        std.debug.assert(allocs == frees and early == 0);
    }
};

const Table = struct {
    filled: usize = 0,
    ids: [512]usize = undefined,
    count: usize = 0,
    fail: bool = false,
    pub fn lookupPleBatch(s: *Table, _: []const u8, ids: []const usize, _: usize, _: usize, width: usize, out: []u16, _: *family.Problem) !void {
        s.filled = @intFromPtr(out.ptr);
        if (s.fail) return error.PlantedLookup;
        @memcpy(s.ids[0..ids.len], ids);
        s.count = ids.len;
        for (ids, 0..) |id, i| for (out[i * width ..][0..width], 0..) |*v, j| {
            v.* = @truncate(id *% 37 +% j *% 4099);
        };
    }
    pub fn rowBytes(_: *Table, _: []const u8, _: usize, _: usize, _: *family.Problem) !?[]const u8 {
        return null;
    }
    pub fn rowRegion(_: *Table, _: []const u8, _: usize, _: usize, _: *family.Problem) !?[]const u8 {
        return null;
    }
    pub fn lookup(_: *Table, _: []const u8, _: usize, _: []u16, _: *family.Problem) !void {
        return error.UnexpectedScalarLookup;
    }
};

const Prefix = struct {
    pub fn history(_: *const Prefix) []const u32 {
        return &.{ 7, 11 };
    }
};
const Segment = struct { state: *const Prefix, tokens: []const u32 };
const tokens = [_]u32{ 3, 5, 2, 7, 11, 17, 3, 19, 23, 29, 5, 7, 2, 11, 17, 19 };
const multipliers = [_]u64{ 0xfedcba9876543211, 0x123456789abcdef1, 0x7fffffffffffffed };
const sizes = [_]u64{ 701, 709, 719, 727 };
const offsets = [_]usize{ 0, 701, 1410, 2129 };

fn weight(c: *const family.Config) Model.Ple {
    return .{ .key = undefined, .value = undefined, .key_norm = undefined, .query_norm = undefined, .conv_norm = undefined, .conv = undefined, .table = "t", .policy = .{
        .ngram = c.ngram,
        .heads_per_ngram = c.ngram_heads,
        .vocab = c.vocab,
        .eos = @intCast(c.ple_eos),
        .multipliers = &multipliers,
        .sizes = &sizes,
        .offsets = &offsets,
    } };
}

fn prepare(gpu: *Gpu, input: []const u32) !void {
    const prefix: Prefix = .{};
    const items = [_]Segment{.{ .state = &prefix, .tokens = input }};
    const gathered = try prefill.gather(gpu, &gpu.verifier_plan, t.failing_allocator, &items, input.len);
    try t.expectEqualSlices(u32, input, gathered);
}

test "Qwen4 PLE prefill upload: the lookup fills the actual deferred CUDA source with guarded segment offsets" {
    var problem: family.Problem = .{};
    var c = try family.config.parse(t.allocator, @embedFile("../../src/families/qwen4/fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var d = Driver.init(t.allocator);
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(123) };
    var b: Gpu.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    C.copy_source.setSparesForTest(.{ .count = 4, .bytes = 1 << 20 });
    defer C.copy_source.setSparesForTest(.{ .count = 0, .bytes = 0 });
    defer Driver.settle(&d);
    var gpu: Gpu = .{ .backend = &b, .c = &c, .rounding = .native, .ple_readahead = true };
    var output: [16 * 16 + 32]u16 align(16) = @splat(0xcafe);
    const buffer: C.DeviceBuffer = .{ .d = &d, .ptr = @intFromPtr(&output), .len = @sizeOf(@TypeOf(output)), .borrowed = true };
    const embedding: Gpu.Storage.Buffer = buffer;
    const tensor: family.arena.Arena(Gpu.Storage).Tensor = .{ .buffer = embedding, .offset = 32, .rows = 16, .width = 16, .kind = .bf16 };
    try prepare(&gpu, &tokens);
    defer prefill.release(&gpu, &gpu.verifier_plan, t.allocator, gpu.verifier_plan.ids[0..tokens.len]);
    var table: Table = .{};
    try gpu.stagePle(t.allocator, &table, weight(&c), tokens[0..7], tensor, 0, &problem);
    try t.expectEqual(table.filled, Driver.source);
    const first_source = Driver.source;
    try gpu.stagePle(t.allocator, &table, weight(&c), tokens[7..], tensor, 7, &problem);
    try t.expectEqual(table.filled, Driver.source);
    try t.expect(first_source != Driver.source);
    try t.expectEqual(@as(usize, 2), Driver.pending);
    for (output) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    try b.drain();
    var tail = [_]u32{ 7, 11 };
    var ids: [4]usize = undefined;
    const w = weight(&c);
    for (tokens, 0..) |token, r| {
        try w.policy.step(&tail, token, &ids);
        for (ids, 0..) |id, j| for (0..4) |col| {
            try t.expectEqual(@as(u16, @truncate(id *% 37 +% col *% 4099)), output[16 + r * 16 + j * 4 + col]);
        };
    }
    for (output[0..16]) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    for (output[272..]) |v| try t.expectEqual(@as(u16, 0xcafe), v);
    try t.expectEqual(@as(usize, 0), C.copy_source.retained());
    try t.expectEqual(@as(usize, 2), C.copy_source.spareCount());
    table.fail = true;
    try t.expectError(error.PlantedLookup, gpu.stagePle(t.allocator, &table, w, tokens[0..7], tensor, 0, &problem));
    try t.expectEqual(@as(usize, 2), Driver.allocs);
    try t.expectEqual(@as(usize, 1), Driver.frees);
    try t.expectEqual(@as(usize, 1), C.copy_source.spareCount());
    var short = tensor;
    short.buffer.len = 16;
    try t.expectError(error.Qwen4StateRange, gpu.stagePle(t.allocator, &table, w, tokens[0..7], short, 0, &problem));
    var foreign = tensor;
    var other: C.Driver = undefined;
    foreign.buffer.d = &other;
    try t.expectError(error.Qwen4DeviceContext, gpu.stagePle(t.allocator, &table, w, tokens[0..7], foreign, 0, &problem));
    try t.expectError(error.Qwen4PleHistory, gpu.stagePle(t.allocator, &table, w, tokens[0..1], tensor, 16, &problem));
    try t.expectEqual(@as(usize, 2), Driver.allocs);
}

fn runFailure(a0: std.mem.Allocator, lookup: bool, copy: bool, event: bool) !void {
    var no_resize = t.FailingAllocator.init(a0, .{ .resize_fail_index = 0 });
    const a = no_resize.allocator();
    var problem: family.Problem = .{};
    var c = try family.config.parse(a, @embedFile("../../src/families/qwen4/fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    c.ngram_heads = 16;
    c.ple_dim = 128;
    var d = Driver.init(a);
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(123) };
    var b: Gpu.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    defer Driver.settle(&d);
    var gpu: Gpu = .{ .backend = &b, .c = &c, .rounding = .native, .ple_readahead = false };
    try prepare(&gpu, &tokens);
    defer prefill.release(&gpu, &gpu.verifier_plan, a, gpu.verifier_plan.ids[0..tokens.len]);
    var w = weight(&c);
    const many_sizes: [32]u64 = @splat(701);
    const many_offsets: [32]usize = @splat(0);
    w.policy.sizes = &many_sizes;
    w.policy.offsets = &many_offsets;
    var output: [16 * 128]u16 align(16) = @splat(0xcafe);
    const buffer: C.DeviceBuffer = .{ .d = &d, .ptr = @intFromPtr(&output), .len = @sizeOf(@TypeOf(output)), .borrowed = true };
    var table: Table = .{ .fail = lookup };
    Driver.fail_copy = copy;
    Driver.fail_event = event;
    Driver.fail_wait = copy or event;
    const result = gpu.stagePle(a, &table, w, &tokens, .{ .buffer = buffer, .offset = 0, .rows = 16, .width = 128, .kind = .bf16 }, 0, &problem);
    if (lookup) {
        try t.expectError(error.PlantedLookup, result);
        try t.expectEqual(@as(usize, 0), Driver.pending);
        try t.expectEqual(Driver.allocs, Driver.frees);
    } else if (copy or event) {
        try t.expectError(error.NotReady, result);
        try t.expectEqual(@as(usize, 1), C.copy_source.retained());
        try t.expectEqual(@as(usize, 0), Driver.frees);
        try t.expectError(error.NotReady, b.drain());
        try t.expectEqual(@as(usize, 1), C.copy_source.retained());
    } else result catch |err| return if (Driver.allocator_failed) error.OutOfMemory else err;
    try t.expectEqual(@as(usize, 0), Driver.early);
}

fn oom(a: std.mem.Allocator) !void {
    try runFailure(a, false, false, false);
}

test "Qwen4 PLE prefill upload: all allocation failures free IDs, pinned storage and gathered history" {
    try t.checkAllAllocationFailures(t.allocator, oom, .{});
}

test "Qwen4 PLE prefill upload: lookup abort frees immediately and failed copies retain custody until drain" {
    try runFailure(t.allocator, true, false, false);
    try runFailure(t.allocator, false, true, false);
    try runFailure(t.allocator, false, false, true);
}
