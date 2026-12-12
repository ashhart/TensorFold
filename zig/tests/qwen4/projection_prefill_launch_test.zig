//! Real optional CUDA projection dispatch, fallbacks and bounded storage under a recording driver.
const std = @import("std");
const C = @import("cuda");
const core = @import("core");
const F = @import("qwen4").family;
const wo = core.weight_only;
const api = core.weight_only_cuda_adapter(wo, C);
const G = F.cuda_gpu.Gpu(C);
const R = @import("projection_recording.zig");
const T = R.Trace;
const t = std.testing;
const image: [8]u8 align(8) = @splat(1);
const Views = struct {
    buffers: [8]C.DeviceBuffer,
    fn init(d: *const C.Driver, p: wo.Params) !Views {
        const z = try wo.validateRows(p, wo.prompt_rows);
        var out: Views = undefined;
        for (&out.buffers, [_]usize{ z.x, z.weight, z.scales, z.biases, z.out, z.x, z.weight, wo.splitSumsBytes(@intCast(p.k)) }, 0..) |*b, n, i|
            b.* = R.buffer(d, (i + 1) * 0x10000000, n);
        return out;
    }
    fn v(self: *const Views, i: usize) api.View {
        return .{ .buffer = &self.buffers[i], .len = self.buffers[i].len };
    }
};
fn encode(k: *api.Kernels, p: wo.Params, v: *const Views) !void {
    try k.encode(C.Stream.borrowed(k.module.d, null), p, v.v(0), v.v(1), v.v(2), v.v(3), v.v(4));
}
fn last(symbol: []const u8, grid: [3]u32, threads: u32) !void {
    const call = T.calls[T.launched - 1];
    try t.expectEqualStrings(symbol, call.symbol);
    try t.expectEqual(grid, call.grid);
    try t.expectEqual(threads, call.threads);
}
test "Qwen4 projection launch: every F16 row tile and ragged or unaligned reference fallback" {
    T.reset();
    var d = T.driver();
    const s = C.Stream.borrowed(&d, null);
    var k = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
    defer k.close(s) catch unreachable;
    for ([_]c_int{ 512, 256 }, 0..) |width, group| for ([_]c_int{ 1, 2, 3, 5, 9 }, 0..) |rows, index| {
        const p: wo.Params = .{ .rows = rows, .n = 519, .k = width, .format = .f16, .group = 64, .scale_kind = .bf16 };
        const v = try Views.init(&d, p);
        try encode(&k, p, &v);
        try last(api.f16_names[group * 5 + index], .{ if (group == 0) 130 else 65, 1, 1 }, 128);
    };
    for ([_]c_int{ 1, 63, 65, 255, 257, 513 }) |width| {
        const p: wo.Params = .{ .rows = 17, .n = 9, .k = width, .format = .f16, .group = 64, .scale_kind = .bf16 };
        const v = try Views.init(&d, p);
        try encode(&k, p, &v);
        try last("tf_qwen4_projection", .{ 3, 17, 1 }, 128);
    }
    const p: wo.Params = .{ .rows = 17, .n = 9, .k = 512, .format = .f16, .group = 64, .scale_kind = .bf16 };
    var v = try Views.init(&d, p);
    v.buffers[0].ptr += 2;
    try encode(&k, p, &v);
    try last("tf_qwen4_projection", .{ 3, 17, 1 }, 128);
}
test "Qwen4 projection launch: wide 32 and 24 regrouped 16 and 8 split and finish dispatch real symbols" {
    T.reset();
    var d = T.driver();
    const s = C.Stream.borrowed(&d, null);
    var k = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
    defer k.close(s) catch unreachable;
    for ([_]wo.Format{ .bf16, .f16 }, 0..) |format, f| {
        const p: wo.Params = .{ .rows = 17, .n = 8192, .k = 512, .format = format, .group = 64, .scale_kind = .bf16 };
        const v = try Views.init(&d, p);
        k.wide_device = .{};
        try t.expect(try k.encodeWide(s, p, v.v(0), v.v(1), v.v(2), v.v(3), v.v(4), v.v(5), null));
        try last(api.wide_names[1 + f], .{ 1, 128, 1 }, 128);
        k.wide_device = .{ .sms = 48, .resident = 2 };
        try t.expect(try k.encodeWide(s, p, v.v(0), v.v(1), v.v(2), v.v(3), v.v(4), v.v(5), null));
        try last(api.wide_names[3 + f], .{ 1, 128, 1 }, 128);
        try t.expect(try k.encodeRegroup(s, p, v.v(1), v.v(6)));
        try last(api.wide_names[0], .{ 16384, 1, 1 }, 256);
        try t.expect(try k.encodeWide(s, p, v.v(0), v.v(1), v.v(2), v.v(3), v.v(4), v.v(5), v.v(6)));
        try last(api.wide4_names[2 + f], .{ 3, 64, 1 }, 128);
        const q: wo.Params = .{ .rows = 256, .n = 1024, .k = 1024, .format = format, .group = 64, .scale_kind = .bf16 };
        const w = try Views.init(&d, q);
        try t.expect(try k.encodeWide(s, q, w.v(0), w.v(1), w.v(2), w.v(3), w.v(4), w.v(5), w.v(6)));
        try last(api.wide4_names[f], .{ 16, 8, 1 }, 128);
        const narrow: wo.Params = .{ .rows = 33, .n = 7, .k = 512, .format = format, .group = 64, .scale_kind = .bf16 };
        const z = try Views.init(&d, narrow);
        const before = T.launched;
        try t.expect(try k.encodeSplit(s, narrow, z.v(0), z.v(1), z.v(2), z.v(3), z.v(4), z.v(5), z.v(7)));
        try t.expectEqualStrings(api.wide_names[0], T.calls[before].symbol);
        try t.expectEqualStrings(api.split_names[f], T.calls[before + 1].symbol);
        try t.expectEqual([3]u32{ 3, 1, 8 }, T.calls[before + 1].grid);
        try last(api.split_names[2], .{ 1, 1, 1 }, 256);
    }
}
test "Qwen4 projection launch: every missing optional symbol retains its lower route" {
    for (api.f16_names ++ api.wide_names ++ api.wide4_names ++ api.split_names) |missing| {
        T.reset();
        T.missing = missing;
        var d = T.driver();
        const s = C.Stream.borrowed(&d, null);
        var k = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
        defer k.close(s) catch unreachable;
        const p: wo.Params = .{ .rows = 16, .n = 9, .k = 512, .format = .f16, .group = 64, .scale_kind = .bf16 };
        const v = try Views.init(&d, p);
        try encode(&k, p, &v);
        if (std.mem.startsWith(u8, missing, "tf_qwen4_fast_f16_")) try last("tf_qwen4_projection", .{ 3, 16, 1 }, 128);
        if (std.mem.startsWith(u8, missing, "tf_qwen4_wide_")) try t.expect(!k.hasWide());
        if (std.mem.startsWith(u8, missing, "tf_qwen4_wide4_")) try t.expect(!k.hasWide4() and k.hasWide());
        if (std.mem.startsWith(u8, missing, "tf_qwen4_split_")) try t.expect(!k.hasSplit() and k.hasWide());
    }
}
test "Qwen4 projection launch: bounded deep-K split slices advance input and output offsets" {
    T.reset();
    var d = T.driver();
    const s = C.Stream.borrowed(&d, null);
    var k = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
    defer k.close(s) catch unreachable;
    const p: wo.Params = .{ .rows = 128, .n = 256, .k = 8192, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const v = try Views.init(&d, p);
    try t.expect(try k.encodeSplit(s, p, v.v(0), v.v(1), v.v(2), v.v(3), v.v(4), v.v(5), v.v(7)));
    try t.expectEqual(@as(usize, 6), T.launched);
    for ([_]usize{ 0, 3 }, 0..) |start, slice| {
        const permute = T.calls[start];
        const split = T.calls[start + 1];
        const finish = T.calls[start + 2];
        try t.expectEqualStrings(api.wide_names[0], permute.symbol);
        try t.expectEqual([3]u32{ 2048, 1, 1 }, permute.grid);
        try t.expectEqual(v.buffers[0].ptr + slice * 64 * 8192 * 2, std.mem.readInt(u64, permute.params[0..8], .little));
        try t.expectEqual(@as(i32, 64), std.mem.readInt(i32, permute.params[16..20], .little));
        try t.expectEqualStrings(api.split_names[0], split.symbol);
        try t.expectEqual([3]u32{ 4, 4, 128 }, split.grid);
        try t.expectEqual(@as(i32, 64), std.mem.readInt(i32, split.params[24..28], .little));
        try t.expectEqualStrings(api.split_names[2], finish.symbol);
        try t.expectEqual([3]u32{ 64, 1, 1 }, finish.grid);
        try t.expectEqual(v.buffers[4].ptr + slice * 64 * 256 * 2, std.mem.readInt(u64, finish.params[8..16], .little));
        try t.expectEqual(@as(i32, 16384), std.mem.readInt(i32, finish.params[16..20], .little));
        try t.expectEqual(@as(i32, 128), std.mem.readInt(i32, finish.params[20..24], .little));
    }
    for ([_]usize{ 5, 7 }) |short_index| {
        var short = v;
        short.buffers[short_index].len = 1;
        try t.expect(!try k.encodeSplit(s, p, short.v(0), short.v(1), short.v(2), short.v(3), short.v(4), short.v(5), short.v(7)));
        try t.expectEqual(@as(usize, 6), T.launched);
    }
    try encode(&k, p, &v);
    try last("tf_qwen4_fast_bf16_k512_m16", .{ 256, 8, 1 }, 32);
}
test "Qwen4 projection memory: real admission charges scratch and a bounded first-use cache" {
    defer R.Env.set(null);
    R.Env.set("1");
    T.reset();
    var d = T.driver();
    var p: F.Problem = .{};
    var c = try F.config.parse(t.allocator, F.device_fixture.config, &p);
    defer c.deinit();
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };
    const previous = C.copy_source.current();
    defer C.copy_source.setCurrent(previous);
    var b: G.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    const o: F.native_admission.Options = .{ .capacity = 32, .budget = 1 << 30 };
    const base = try F.native_admission.Plan.make(&c, .cuda, 100, o, &p);
    const plan = try G.planFor(&b, &c, 100, o, &p);
    const projection = b.projection.?;
    try t.expectEqual(base.device + projection.bytes(), plan.device);
    try t.expectEqual(base.auxiliary + projection.bytes(), plan.auxiliary);
    try t.expect(projection.fast and projection.bytes() > 0);
    var tight = o;
    tight.budget = base.device;
    const fallback = try G.planFor(&b, &c, 100, tight, &p);
    try t.expectEqual(base.device, fallback.device);
    try t.expectEqual(@as(usize, 0), b.projection.?.bytes());
    var gpu: G = .{ .backend = &b, .c = &c, .rounding = .native, .regrouped_a = t.allocator, .projection_memory = .{ .fast = true, .cache = 2 << 20 } };
    gpu.projection = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
    gpu.wide_x = try C.DeviceBuffer.alloc(&d, 128 * 1024 * 2);
    defer gpu.close() catch unreachable;
    const w: F.model.Model(G.Storage).Matrix = .{ .weight = R.buffer(&d, 0x200000, 2 << 20), .scales = R.buffer(&d, 0, 0), .biases = R.buffer(&d, 0, 0), .params = .{ .rows = 1, .n = 1024, .k = 1024, .format = .bf16, .group = 64, .scale_kind = .bf16 } };
    const x: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x500000, 65536), .offset = 0, .rows = 32, .width = 1024, .kind = .bf16 };
    const y: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x600000, 65536), .offset = 0, .rows = 32, .width = 1024, .kind = .bf16 };
    try gpu.project(w, x, y);
    const allocations = T.allocations;
    try t.expectEqual(@as(usize, 2 << 20), gpu.regrouped_bytes);
    try t.expectEqual(gpu.wide_x.?.len + gpu.regrouped_bytes, gpu.projectionBytes());
    try gpu.project(w, x, y);
    try t.expectEqual(allocations, T.allocations);
    var another = w;
    another.weight.ptr += 0x10000000;
    try gpu.project(another, x, y);
    try t.expectEqual(allocations, T.allocations);
    try t.expectEqual(@as(usize, 1), gpu.regrouped.count());
    try t.expect(std.mem.startsWith(u8, T.calls[T.launched - 1].symbol, "tf_qwen4_wide_"));
}

test "Qwen4 projection memory: constructor refusal releases partial scratch and loaded modules" {
    defer R.Env.set(null);
    R.Env.set("1");
    var p: F.Problem = .{};
    var c = try F.config.parse(t.allocator, F.device_fixture.config, &p);
    defer c.deinit();
    var d = T.driver();
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };
    const previous = C.copy_source.current();
    defer C.copy_source.setCurrent(previous);
    var b: G.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
    _ = try G.planFor(&b, &c, 0, .{ .capacity = 32, .budget = 1 << 30 }, &p);
    const projection = b.projection.?;
    const images: G.Images = .{ .projection = &image, .hc_scalar = &image, .hc = &image, .gdn = &image, .attention = &image, .batch = &image, .ple = &image };
    for ([_]usize{ 0, projection.wide_x }) |room| {
        T.reset();
        const before = C.memory.usage(false);
        const prior_limit = try C.memory.setAllocationLimit(before.device + before.host + room);
        defer _ = C.memory.setAllocationLimit(prior_limit) catch unreachable;
        try t.expectError(error.OutOfDeviceMemory, G.load(t.allocator, &b, &c, &p, images, .native));
        try t.expectEqual(@as(usize, 0), T.modules);
        try t.expectEqual(@as(usize, 0), T.allocated);
        try t.expectEqual(before.device, C.memory.usage(false).device);
    }
    for ([_][]const u8{ "tf_qwen4_wide_permute", "tf_qwen4_split_finish" }) |symbol| {
        T.reset();
        T.limit_symbol = symbol;
        if (api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true })) |loaded| {
            var accepted = loaded;
            try accepted.close(b.stream);
            return error.AcceptedShortProjectionThreads;
        } else |err| try t.expectEqual(error.WeightOnlyThreads, err);
        try t.expectEqual(@as(usize, 0), T.modules);
    }
}
test "Qwen4 projection memory: map and device allocation refusal keep the unpacked route without a queued copy" {
    var p: F.Problem = .{};
    var c = try F.config.parse(t.allocator, F.device_fixture.config, &p);
    defer c.deinit();
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    for ([_]bool{ false, true }) |device_refusal| {
        T.reset();
        var d = T.driver();
        const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };
        const previous = C.copy_source.current();
        defer C.copy_source.setCurrent(previous);
        var b: G.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
        var gpu: G = .{ .backend = &b, .c = &c, .rounding = .native, .regrouped_a = if (device_refusal) t.allocator else failing.allocator(), .projection_memory = .{ .fast = true, .cache = 2 << 20 } };
        gpu.projection = try api.Kernels.loadWithOptions(&d, &image, false, .{ .fast = true });
        gpu.wide_x = try C.DeviceBuffer.alloc(&d, 128 * 1024 * 2);
        const usage = C.memory.usage(false);
        const prior_limit = try C.memory.setAllocationLimit(if (device_refusal) usage.device + usage.host else null);
        defer _ = C.memory.setAllocationLimit(prior_limit) catch unreachable;
        const w: F.model.Model(G.Storage).Matrix = .{ .weight = R.buffer(&d, 0x200000, 2 << 20), .scales = R.buffer(&d, 0, 0), .biases = R.buffer(&d, 0, 0), .params = .{ .rows = 1, .n = 1024, .k = 1024, .format = .bf16, .group = 64, .scale_kind = .bf16 } };
        const x: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x500000, 65536), .offset = 0, .rows = 32, .width = 1024, .kind = .bf16 };
        const y: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x600000, 65536), .offset = 0, .rows = 32, .width = 1024, .kind = .bf16 };
        try gpu.project(w, x, y);
        try t.expect(gpu.regrouped_full);
        try t.expectEqual(@as(usize, 0), gpu.regrouped.count());
        try t.expectEqual(@as(usize, 0), gpu.regrouped_bytes);
        try t.expectEqual(@as(usize, 1), T.allocations);
        try t.expectEqual(@as(usize, 2), T.launched);
        try t.expect(std.mem.startsWith(u8, T.calls[1].symbol, "tf_qwen4_wide_"));
        try gpu.close();
        try t.expectEqual(@as(usize, 0), T.modules);
        try t.expectEqual(@as(usize, 0), T.allocated);
    }
}
test "Qwen4 projection launch: pack-columns selection and missing-symbol row-copy fallback" {
    defer R.Env.set(null);
    R.Env.set("1");
    var p: F.Problem = .{};
    var c = try F.config.parse(t.allocator, F.device_fixture.config, &p);
    defer c.deinit();
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |variant| {
        const missing = variant[0];
        const short = variant[1];
        T.reset();
        if (missing) T.missing = "tf_qwen4_pack_columns";
        if (short) T.limit_symbol = "tf_qwen4_pack_columns";
        var d = T.driver();
        const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };
        const previous = C.copy_source.current();
        defer C.copy_source.setCurrent(previous);
        var b: G.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
        const images: G.Images = .{ .projection = &image, .hc_scalar = &image, .hc = &image, .gdn = &image, .attention = &image, .batch = &image, .ple = &image };
        var gpu = try G.load(t.allocator, &b, &c, &p, images, .native);
        defer gpu.close() catch unreachable;
        const y: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x300000, 30), .offset = 0, .rows = 3, .width = 5, .kind = .bf16 };
        const out: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x400000, 66), .offset = 0, .rows = 3, .width = 11, .kind = .bf16 };
        try t.expectEqual(!missing and !short, try gpu.packColumns(y, out, 3));
        try t.expectEqual(@as(usize, if (missing or short) 0 else 1), T.launched);
        if (!missing and !short) {
            try last("tf_qwen4_pack_columns", .{ 1, 3, 1 }, 256);
            const args = T.calls[0].params;
            try t.expectEqual(y.buffer.ptr, std.mem.readInt(u64, args[0..8], .little));
            try t.expectEqual(out.buffer.ptr, std.mem.readInt(u64, args[8..16], .little));
            try t.expectEqual(@as(i32, 5), std.mem.readInt(i32, args[16..20], .little));
            try t.expectEqual(@as(i32, 11), std.mem.readInt(i32, args[20..24], .little));
            try t.expectEqual(@as(i32, 3), std.mem.readInt(i32, args[24..28], .little));
            try t.expectError(error.Qwen4ProjectionShape, gpu.packColumns(y, out, 7));
            try t.expectEqual(@as(usize, 1), T.launched);
        }
    }
}
