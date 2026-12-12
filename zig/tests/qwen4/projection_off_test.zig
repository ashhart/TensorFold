//! The same constructor and dispatch transcript runs on frozen main and the candidate with FAST unset and zero.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const G = F.cuda_gpu.Gpu(C);
const R = @import("projection_recording.zig");
const T = R.Trace;
const t = std.testing;
test "Qwen4 projection off: constructor and dispatch match the frozen main transcript" {
    defer R.Env.set(null);
    var problem: F.Problem = .{};
    var c = try F.config.parse(t.allocator, F.device_fixture.config, &problem);
    defer c.deinit();
    var d = T.driver();
    const context: C.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };
    const previous = C.copy_source.current();
    defer C.copy_source.setCurrent(previous);
    const image: [8]u8 align(8) = @splat(1);
    const images: G.Images = .{ .projection = &image, .hc_scalar = &image, .hc = &image, .gdn = &image, .attention = &image, .batch = &image, .ple = &image };
    for ([_]?[:0]const u8{ null, "0" }) |setting| {
        R.Env.set(setting);
        T.reset();
        var b: G.Storage = .{ .driver = &d, .stream = C.Stream.borrowed(&d, null), .context = &context };
        const options: F.native_admission.Options = .{ .capacity = 32, .budget = 1 << 30 };
        const plan = if (comptime @hasDecl(G, "planFor")) try G.planFor(&b, &c, 0, options, &problem) else try F.native_admission.Plan.make(&c, .cuda, 0, options, &problem);
        const state_layout = try F.state_layout.Layout.of(&c, options.capacity);
        var gpu = try G.load(t.allocator, &b, &c, &problem, images, .native);
        errdefer gpu.close() catch {};
        var hash: std.hash.Wyhash = .init(7612);
        for (T.names[0..T.lookups]) |name| {
            try t.expect(!std.mem.eql(u8, name, "tf_qwen4_pack_columns"));
            try t.expect(!std.mem.startsWith(u8, name, "tf_qwen4_wide"));
            try t.expect(!std.mem.startsWith(u8, name, "tf_qwen4_split"));
            try t.expect(!std.mem.startsWith(u8, name, "tf_qwen4_fast_"));
            hash.update(name);
            hash.update("\n");
        }
        const n = 7;
        const k = 64;
        const w: F.model.Model(G.Storage).Matrix = .{
            .params = .{ .rows = 1, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 },
            .weight = R.buffer(&d, 0x200000, n * k * 2),
            .scales = R.buffer(&d, 0, 0),
            .biases = R.buffer(&d, 0, 0),
        };
        for ([_]usize{ 1, 16, 17, 128 }) |rows| {
            const x: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x300000, rows * k * 2), .offset = 0, .rows = rows, .width = k, .kind = .bf16 };
            const y: F.arena.Arena(G.Storage).Tensor = .{ .buffer = R.buffer(&d, 0x400000, rows * n * 2), .offset = 0, .rows = rows, .width = n, .kind = .bf16 };
            try gpu.project(w, x, y);
            if (comptime @hasDecl(G, "packColumns")) try t.expect(!try gpu.packColumns(y, y, 0));
            const call = T.calls[T.launched - 1];
            try t.expectEqualStrings("tf_qwen4_projection", call.symbol);
            try t.expectEqual([3]u32{ 2, @intCast(rows), 1 }, call.grid);
            try t.expectEqual(@as(u32, 128), call.threads);
            hash.update(&call.params);
        }
        try t.expectEqual(@as(usize, 1), T.allocations);
        try t.expectEqual(@as(usize, 1), T.uploads);
        try t.expectEqual(@as(usize, 0), T.copies);
        try t.expectEqual(@as(usize, 0), T.probes);
        try t.expectEqual(@as(usize, 4), T.launched);
        std.debug.print("OFF7612 setting={s} lookup={d} transcript={x} device={d} alloc={d} uploads={d} copies={d} launches={d} host_gpu={d} host_storage={d} host_state={d} host_plan={d} state_device={d} plan_device={d}\n", .{ setting orelse "unset", T.lookups, hash.final(), T.allocated, T.allocations, T.uploads, T.copies, T.launched, @sizeOf(G), @sizeOf(G.Storage), @sizeOf(F.state.State(G.Storage)), @sizeOf(F.native_admission.Plan), try state_layout.deviceBytes(16), plan.device });
        try gpu.close();
        try t.expectEqual(@as(usize, 0), T.modules);
        try t.expectEqual(@as(usize, 0), T.allocated);
    }
}
