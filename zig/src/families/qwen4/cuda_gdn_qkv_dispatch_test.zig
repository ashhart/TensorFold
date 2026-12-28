//! Host checks for the native CUDA packed QKV dispatcher.
const std = @import("std");
const t = std.testing;
const mock = @import("cuda_wide_prefill_test.zig");
const C = mock.MockC;
const wo = @import("core").weight_only;
const cfg = @import("config.zig");
const Gpu = @import("cuda_gpu.zig").Gpu(C);
const Tensor = @import("arena.zig").Arena(Gpu.Storage).Tensor;
const Model = @import("model.zig").Model(Gpu.Storage);
const Matrix = Model.Matrix;

const generic = 1;
const wide = 2;
const narrow = 3;
const single = 5;
const input_width = 2048;
const qkv = [_]usize{ 8192, 4096, 32, 32 };
const indexed = [_]usize{ 8192, 512, 512, 640 };
const stream = 31;

const Rig = struct {
    driver: C.Driver,
    config: cfg.Config,
    context: C.Context,
    storage: Gpu.Storage,
    gpu: Gpu,

    fn init(r: *Rig) !void {
        var problem: cfg.Problem = .{};
        r.config = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &problem);
        mock.qwen4MoeConfig(&r.config);
        r.config.quant.mode = .fp8_block;
        r.driver = .{};
        r.context = .{ .d = &r.driver };
        r.storage = .{ .driver = &r.driver, .context = &r.context, .stream = .{ .d = &r.driver, .handle = stream } };
        r.gpu = .{
            .backend = &r.storage,
            .c = &r.config,
            .rounding = .hf,
            .prompt_active = true,
            .prompt = .{
                .dense = .{ .d = &r.driver },
                .project = r.function(generic),
                .tiles = .{ .wide = r.function(wide), .narrow = r.function(narrow), .tiny = r.function(4) },
                .single = @splat(r.function(single)),
                .scalar = r.function(6),
                .experts = .{ .d = &r.driver },
                .gdn = .{ .module = .{ .d = &r.driver }, .function = r.function(7), .final_only = true },
            },
        };
    }

    fn function(r: *const Rig, id: usize) C.Function {
        return .{ .d = &r.driver, .id = id };
    }

    fn tensor(r: *const Rig, base: u64, offset: usize, rows: usize, width: usize) Tensor {
        const bytes = rows * width * 2;
        return .{
            .buffer = .{ .d = &r.driver, .ptr = base, .len = offset + bytes + 32 },
            .offset = offset,
            .rows = rows,
            .width = width,
            .kind = .bf16,
            .allocation_bytes = bytes,
        };
    }

    fn pack(r: *const Rig, rows: usize, widths: [4]usize) Pack {
        var matrices: [4]Matrix = undefined;
        const empty: C.DeviceBuffer = .{ .d = &r.driver, .ptr = 0, .len = 0 };
        var stride: usize = 0;
        for (widths, 0..) |n, i| {
            matrices[i] = .{
                .weight = .{ .d = &r.driver, .ptr = 0x2000_0000 + i * 0x0400_0000, .len = n * input_width * 2 },
                .scales = empty,
                .biases = empty,
                .params = .{ .rows = 1, .n = @intCast(n), .k = input_width, .format = .bf16, .group = 64, .scale_kind = .bf16 },
            };
            stride += n;
        }
        return .{
            .x = r.tensor(0x1000_0000, 64, rows, input_width),
            .out = r.tensor(0x6000_0000, 128, rows, stride),
            .matrices = matrices,
        };
    }

    const Ops = struct {
        gpu: *Gpu,
        out: Tensor,

        pub fn take(o: @This(), rows: usize, width: usize) !Tensor {
            try t.expectEqual(rows, o.out.rows);
            try t.expectEqual(width, o.out.width);
            return o.out;
        }
    };

    fn gdn(r: *Rig, p: Pack) !bool {
        var w: Model.Linear = undefined;
        w.qkv, w.z, w.b, w.a = p.matrices;
        const ops = Ops{ .gpu = &r.gpu, .out = p.out };
        if (r.gpu.prompt_active) {
            if (try r.gpu.prompt.?.packGdn(ops, &w, p.x)) |out| {
                try t.expectEqual(p.out.offset, out.offset);
                return true;
            }
        }
        return r.gpu.projectPacked(&p.matrices, p.x, p.out);
    }
};

const Pack = struct { x: Tensor, out: Tensor, matrices: [4]Matrix };
const Launch = struct {
    kernel: usize,
    gx: u32,
    gy: u32,
    threads: u32 = 256,
    from: usize = 0,
    rows: usize,
};

fn expectLaunch(p: Pack, out_index: usize, actual: mock.LaunchRec, wanted: Launch) !void {
    const w = p.matrices[out_index];
    var params = w.params;
    params.rows = @intCast(wanted.rows);
    var col: usize = 0;
    for (p.matrices[0..out_index]) |matrix| col += @intCast(matrix.params.n);
    const pointers = [_]u64{
        p.x.buffer.ptr + p.x.offset + wanted.from * 4096,
        w.weight.ptr,
        w.scales.ptr,
        w.biases.ptr,
        p.out.buffer.ptr + p.out.offset + 2 * (wanted.from * p.out.width + col),
    };
    try t.expectEqual(wanted.kernel, actual.func);
    try t.expectEqualDeep([3]u32{ wanted.gx, wanted.gy, 1 }, .{ actual.grid_x, actual.grid_y, actual.grid_z });
    try t.expectEqualDeep([3]u32{ wanted.threads, 1, 1 }, .{ actual.block_x, actual.block_y, actual.block_z });
    try t.expectEqual(@as(usize, stream), actual.stream);
    try t.expectEqual(@as(u32, 0), actual.shared);
    try t.expectEqualSlices(u64, &pointers, actual.u64_args[0..actual.u64_count]);
    try t.expectEqual(@as(?[2]usize, .{ 5, 0 }), actual.projection_after);
    try t.expectEqualDeep(@as(?wo.Params, params), actual.projection);
    try t.expectEqualSlices(c_int, &.{@intCast(p.out.width)}, actual.i32_args[0..actual.i32_count]);
}

test "Qwen4 CUDA wide prefill: GDN QKV splits on one stream and retains the packed strides" {
    var r: Rig = undefined;
    try r.init();
    defer r.config.deinit();
    for ([_][2]usize{ .{ 129, 128 }, .{ 192, 128 }, .{ 513, 512 }, .{ 775, 768 }, .{ 1025, 1024 }, .{ 1035, 1024 }, .{ 1155, 1152 }, .{ 1430, 1408 }, .{ 1537, 1536 }, .{ 2047, 1920 } }) |entry| {
        const rows, const prefix = entry;
        const p = r.pack(rows, qkv);
        r.driver.launch_count = 0;
        try t.expect(try r.gdn(p));
        try t.expectEqual(@as(usize, 5), r.driver.launch_count);
        try expectLaunch(p, 0, r.driver.launches[0], .{ .kernel = wide, .gx = 128, .gy = @intCast(prefix / 128), .rows = prefix });
        try expectLaunch(p, 0, r.driver.launches[1], .{ .kernel = generic, .gx = 256, .gy = 1, .from = prefix, .rows = rows - prefix });
        const gy: u32 = @intCast((rows + 127) / 128);
        try expectLaunch(p, 1, r.driver.launches[2], .{ .kernel = generic, .gx = 128, .gy = gy, .rows = rows });
        const ba: Launch = if (rows == 192) .{ .kernel = narrow, .gx = 1, .gy = 3, .threads = 128, .rows = rows } else .{ .kernel = generic, .gx = 1, .gy = gy, .rows = rows };
        try expectLaunch(p, 2, r.driver.launches[3], ba);
        try expectLaunch(p, 3, r.driver.launches[4], ba);
    }
}

test "Qwen4 CUDA wide prefill: other origins and unsupported GDN shapes retain their routes" {
    var r: Rig = undefined;
    try r.init();
    defer r.config.deinit();
    for ([_]usize{ 5, 127, 128, 512, 1024, 1536, 2048, 2049 }) |rows| {
        const p = r.pack(rows, qkv);
        r.driver.launch_count = 0;
        try t.expect(try r.gdn(p));
        try t.expectEqual(@as(usize, 4), r.driver.launch_count);
        const aligned = rows % 128 == 0;
        try expectLaunch(p, 0, r.driver.launches[0], .{
            .kernel = if (aligned) wide else generic,
            .gx = if (aligned) 128 else 256,
            .gy = @intCast((rows + 127) / 128),
            .rows = rows,
        });
    }
    const same_shape = r.pack(1537, qkv);
    const attention = r.pack(1537, indexed);
    const moved_qkv = r.pack(1537, .{ 32, 8192, 4096, 32 });
    for ([_]Pack{ same_shape, attention }) |p| {
        r.driver.launch_count = 0;
        try t.expect(try r.gpu.projectPacked(&p.matrices, p.x, p.out));
        try t.expectEqual(@as(usize, 4), r.driver.launch_count);
        for (p.matrices, 0..) |matrix, i| try expectLaunch(p, i, r.driver.launches[i], .{
            .kernel = generic,
            .gx = @intCast(@divExact(matrix.params.n, 32)),
            .gy = 13,
            .rows = 1537,
        });
    }
    r.driver.launch_count = 0;
    try t.expect(try r.gdn(moved_qkv));
    try t.expectEqual(@as(usize, 4), r.driver.launch_count);
    try expectLaunch(moved_qkv, 1, r.driver.launches[1], .{ .kernel = generic, .gx = 256, .gy = 13, .rows = 1537 });

    var shifted = same_shape;
    shifted.x.offset += 2;
    var unaligned = same_shape;
    unaligned.matrices[0].weight.ptr += 2;
    var fp8 = same_shape;
    fp8.matrices[0].params.format = .fp8;
    fp8.matrices[0].weight.len /= 2;
    for ([_]Pack{ shifted, unaligned, fp8 }) |p| {
        r.driver.launch_count = 0;
        try t.expect(try r.gdn(p));
        try t.expectEqual(@as(usize, 4), r.driver.launch_count);
        try expectLaunch(p, 0, r.driver.launches[0], .{ .kernel = generic, .gx = 256, .gy = 13, .rows = 1537 });
    }

    r.gpu.prompt.?.tiles = null;
    r.driver.launch_count = 0;
    try t.expect(try r.gdn(same_shape));
    try t.expectEqual(@as(usize, 4), r.driver.launch_count);
    try expectLaunch(same_shape, 0, r.driver.launches[0], .{ .kernel = generic, .gx = 256, .gy = 13, .rows = 1537 });

    const one = r.pack(1, qkv);
    r.driver.launch_count = 0;
    try t.expect(try r.gdn(one));
    try t.expectEqual(@as(usize, 4), r.driver.launch_count);
    try t.expectEqual(@as(usize, single), r.driver.launches[0].func);
    try t.expectEqualSlices(c_int, &.{0}, r.driver.launches[0].i32_args[0..r.driver.launches[0].i32_count]);

    r.gpu.prompt_active = false;
    r.driver.launch_count = 0;
    try t.expect(!try r.gdn(same_shape));
    try t.expectEqual(@as(usize, 0), r.driver.launch_count);
}

test "Qwen4 CUDA wide prefill: GDN QKV validates the full destination before enqueue" {
    var r: Rig = undefined;
    try r.init();
    defer r.config.deinit();
    const p = r.pack(1537, qkv);
    const foreign: C.Driver = .{};
    var bad = p;
    bad.matrices[0].weight.d = &foreign;
    try t.expectError(error.WeightOnlyBuffer, r.gdn(bad));
    bad = p;
    bad.x.buffer.len = p.x.offset + p.x.allocation_bytes - 1;
    try t.expectError(error.WeightOnlyBuffer, r.gdn(bad));
    bad = p;
    bad.out.allocation_bytes -= 2;
    try t.expectError(error.WeightOnlyBuffer, r.gdn(bad));
    bad = p;
    bad.out.buffer.len = p.out.offset + p.out.allocation_bytes - 1;
    try t.expectError(error.WeightOnlyBuffer, r.gdn(bad));
    bad = p;
    // Alias only the last row's neighbouring column. The QKV words are disjoint.
    bad.matrices[0].biases = .{
        .d = &r.driver,
        .ptr = p.out.buffer.ptr + p.out.offset + 2 * ((p.out.rows - 1) * p.out.width + 8192),
        .len = 2,
    };
    try t.expectError(error.WeightOnlyAlias, r.gdn(bad));
    try t.expectEqual(@as(usize, 0), r.driver.launch_count);
}

test "Qwen4 CUDA wide prefill: GDN QKV launch failure stops the pack" {
    var r: Rig = undefined;
    try r.init();
    defer r.config.deinit();
    const p = r.pack(1537, qkv);
    for (0..2) |failed| {
        r.driver.launch_count = 0;
        r.driver.fail_launch = failed;
        try t.expectError(error.MockProjectionLaunch, r.gdn(p));
        try t.expectEqual(failed + 1, r.driver.launch_count);
        try t.expectEqual(@as(usize, wide), r.driver.launches[0].func);
        if (failed == 1) try t.expectEqual(@as(usize, generic), r.driver.launches[1].func);
    }
}
