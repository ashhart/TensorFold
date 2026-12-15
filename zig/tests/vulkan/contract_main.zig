//! Vulkan contract entry point, mirroring HIP's runAll tally and naming the live-device gate-5 evidence.
const std = @import("std");
const vk = @import("vulkan");
const shaders = @import("vulkan_shaders");
const core = @import("core");
const fx = @import("contract_qmm.zig");
const g = core.gates;
const records = core.vulkan_records;

pub fn main(init: std.process.Init) !u8 {
    var rt = try vk.Runtime.open();
    defer rt.close();
    var dev = try vk.Device.open(&rt, .{ .features = .{ .storage16 = true } });
    defer dev.close();
    const props = dev.properties;
    const lim = props.limits;
    const name = std.mem.sliceTo(&props.deviceName, 0);
    std.debug.print("LIMITS deviceName=\"{s}\"\n", .{name});
    std.debug.print("LIMITS driverName=\"{s}\" driverInfo=\"{s}\" subgroupSize={d}\n", .{ std.mem.sliceTo(&dev.v12.driverName, 0), std.mem.sliceTo(&dev.v12.driverInfo, 0), dev.v11.subgroupSize });
    std.debug.print("LIMITS maxComputeWorkGroupInvocations={d} maxComputeWorkGroupSize={d},{d},{d} maxComputeSharedMemorySize={d}\n", .{ lim.maxComputeWorkGroupInvocations, lim.maxComputeWorkGroupSize[0], lim.maxComputeWorkGroupSize[1], lim.maxComputeWorkGroupSize[2], lim.maxComputeSharedMemorySize });
    std.debug.print("LIMITS maxStorageBufferRange={d} minStorageBufferOffsetAlignment={d}\n", .{ lim.maxStorageBufferRange, lim.minStorageBufferOffsetAlignment });
    var problems: usize = 0;
    var gate5_controls: usize = 0;
    var tally: g.Tally = .{};
    for (records.records) |record| {
        const local = record.launch.local_size;
        const invocations: u64 = @as(u64, local[0]) * local[1] * local[2];
        const fits = invocations <= lim.maxComputeWorkGroupInvocations and local[0] <= lim.maxComputeWorkGroupSize[0] and local[1] <= lim.maxComputeWorkGroupSize[1] and local[2] <= lim.maxComputeWorkGroupSize[2] and record.launch.shared_bytes <= lim.maxComputeSharedMemorySize;
        const expected_fail = record.control_gate == 5;
        const caught = fits != expected_fail;
        std.debug.print("{s} limits {s}: local={d}x{d}x{d} invocations={d} shared={d}\n", .{ if (caught) "PASS" else "FAIL", record.launch.name, local[0], local[1], local[2], invocations, record.launch.shared_bytes });
        if (!caught) problems += 1;
        if (expected_fail) {
            if (caught) gate5_controls += 1 else {
                tally.missed += 1;
                std.debug.print("CONTROL MISSED {s}: gate 5 did not reject the oversized declaration\n", .{record.launch.name});
            }
        }
    }
    var cmds = try vk.Commands.init(&dev);
    defer cmds.deinit();
    var staging = try vk.Buffer.init(&dev, .staging, 64 << 10);
    defer staging.deinit();
    const layout: vk.dispatch.Layout = .{ .bindings = 5, .push_bytes = @sizeOf(fx.Params), .writes = 1 << 4 };
    var pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_bf16, layout);
    defer pipeline.deinit();
    if (!std.mem.eql(u32, &pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &pipeline);
    defer fixture.deinit();
    var vec4_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_vec4, layout);
    defer vec4_pipeline.deinit();
    if (!std.mem.eql(u32, &vec4_pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var vec4_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &vec4_pipeline);
    defer vec4_fixture.deinit();
    vec4_fixture.name = "vulkan qmm_q4_vec4 affine q4 g64 transposed";
    vec4_fixture.lanes_per_output = @intCast(vk.ops_q4.vec4_team_lanes);
    var tile_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_tile, layout);
    defer tile_pipeline.deinit();
    if (!std.mem.eql(u32, &tile_pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var tile_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &tile_pipeline);
    defer tile_fixture.deinit();
    tile_fixture.name = "vulkan qmm_q4_tile affine q4 g64 transposed tiled 32";
    tile_fixture.tiled = true;
    var rows_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_tile_rows, layout);
    defer rows_pipeline.deinit();
    if (!std.mem.eql(u32, &rows_pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var rows_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &rows_pipeline);
    defer rows_fixture.deinit();
    rows_fixture.name = "vulkan qmm_q4_tile_rows affine q4 g64 transposed tiled 32, 4 rows and 2 columns a thread";
    rows_fixture.tiled = true;
    rows_fixture.rows_per_thread = 4;
    rows_fixture.columns_per_thread = 2;
    var tile_f32_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_tile_f32, layout);
    defer tile_f32_pipeline.deinit();
    if (!std.mem.eql(u32, &tile_f32_pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var tile_f32_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &tile_f32_pipeline);
    defer tile_f32_fixture.deinit();
    tile_f32_fixture.name = "vulkan qmm_q4_tile_f32 affine q4 g64 transposed tiled 32 f32 activations";
    tile_f32_fixture.tiled = true;
    tile_f32_fixture.act_f32 = true;
    var f32_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_f32, layout);
    defer f32_pipeline.deinit();
    if (!std.mem.eql(u32, &f32_pipeline.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
    var f32_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &f32_pipeline);
    defer f32_fixture.deinit();
    f32_fixture.name = "vulkan qmm_f32 affine q4 g64 transposed f32 activations";
    f32_fixture.act_f32 = true;
    const control_layout: vk.dispatch.Layout = .{ .bindings = 3, .push_bytes = 8, .writes = 1 << 2 };
    var p_fmax = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_fmax, control_layout);
    defer p_fmax.deinit();
    var p_atomic = try vk.dispatch.Pipeline.init(&dev, &shaders.atomic_sum, control_layout);
    defer p_atomic.deinit();
    var p_scribble = try vk.dispatch.Pipeline.init(&dev, &shaders.scribble_sum, control_layout);
    defer p_scribble.deinit();
    var p_tail = try vk.dispatch.Pipeline.init(&dev, &shaders.drop_tail, control_layout);
    defer p_tail.deinit();
    var p_fp16 = try vk.dispatch.Pipeline.init(&dev, &shaders.fp16_accum, control_layout);
    defer p_fp16.deinit();
    // Planted gate 2 controls on the real kernel: a write after dispatch to its weights, then to its biases.
    var p_w = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_bf16, layout);
    defer p_w.deinit();
    var p_b = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_bf16, layout);
    defer p_b.deinit();
    var writes_w = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &p_w);
    defer writes_w.deinit();
    writes_w.corrupt = 1;
    var writes_b = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &p_b);
    defer writes_b.deinit();
    writes_b.corrupt = 3;
    // Planted gate 3 control on the rows image: the rows past its last four-row block are never computed.
    var p_skip = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_tile_rows, layout);
    defer p_skip.deinit();
    var skips_tail = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &p_skip);
    defer skips_tail.deinit();
    skips_tail.tiled = true;
    skips_tail.rows_per_thread = 4;
    skips_tail.columns_per_thread = 2;
    skips_tail.skip_tail = true;
    var controls = [_]fx.Control{
        fx.Control.init(init.gpa, &dev, &cmds, staging, &p_fmax, .qmm_fmax),
        fx.Control.init(init.gpa, &dev, &cmds, staging, &p_atomic, .atomic_sum),
        fx.Control.init(init.gpa, &dev, &cmds, staging, &p_scribble, .scribble_sum),
        fx.Control.init(init.gpa, &dev, &cmds, staging, &p_tail, .drop_tail),
        fx.Control.init(init.gpa, &dev, &cmds, staging, &p_fp16, .fp16_accum),
    };
    defer for (&controls) |*control| control.deinit();
    var kernels_buf: [16]g.Kernel = undefined;
    var kernel_count: usize = 14;
    kernels_buf[0] = fixture.kernel();
    kernels_buf[1] = vec4_fixture.kernel();
    kernels_buf[2] = tile_fixture.kernel();
    kernels_buf[3] = rows_fixture.kernel();
    for (&controls, 4..) |*control, i| kernels_buf[i] = control.kernel();
    kernels_buf[9] = writes_w.kernel();
    kernels_buf[10] = writes_b.kernel();
    kernels_buf[11] = skips_tail.kernel();
    kernels_buf[12] = tile_f32_fixture.kernel();
    kernels_buf[13] = f32_fixture.kernel();
    const sg_admitted = vk.ops.Ops.vec4SubgroupAdmitted(&dev);
    var vec4_sg_pipeline: ?vk.dispatch.Pipeline = null;
    defer if (vec4_sg_pipeline) |*p| p.deinit();
    var vec4_sg_corrupt_pipe: ?vk.dispatch.Pipeline = null;
    defer if (vec4_sg_corrupt_pipe) |*p| p.deinit();
    var vec4_sg_fixture: ?fx.Fixture = null;
    defer if (vec4_sg_fixture) |*f| f.deinit();
    var vec4_sg_corrupt: ?fx.Fixture = null;
    defer if (vec4_sg_corrupt) |*f| f.deinit();
    if (sg_admitted) {
        vec4_sg_pipeline = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_vec4_sg, layout);
        if (!std.mem.eql(u32, &vec4_sg_pipeline.?.local, &.{ fx.local_size_x, 1, 1 })) return error.LocalSizeMismatch;
        vec4_sg_fixture = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &vec4_sg_pipeline.?);
        vec4_sg_fixture.?.name = "vulkan qmm_q4_vec4_sg affine q4 g64 transposed subgroup fold";
        vec4_sg_fixture.?.lanes_per_output = @intCast(vk.ops_q4.vec4_team_lanes);
        vec4_sg_corrupt_pipe = try vk.dispatch.Pipeline.init(&dev, &shaders.qmm_q4_vec4_sg, layout);
        vec4_sg_corrupt = fx.Fixture.init(init.gpa, &dev, &cmds, staging, &vec4_sg_corrupt_pipe.?);
        vec4_sg_corrupt.?.name = "vulkan qmm_q4_vec4_sg planted weight write";
        vec4_sg_corrupt.?.lanes_per_output = @intCast(vk.ops_q4.vec4_team_lanes);
        vec4_sg_corrupt.?.corrupt = 1;
        kernels_buf[kernel_count] = vec4_sg_fixture.?.kernel();
        kernel_count += 1;
        kernels_buf[kernel_count] = vec4_sg_corrupt.?.kernel();
        kernel_count += 1;
    } else std.debug.print("SKIP qmm_q4_vec4_sg: compute BASIC+SHUFFLE+lanes32 unavailable\n", .{});
    const start = std.Io.Clock.awake.now(init.io);
    tally.controls += gate5_controls;
    tally.caught += gate5_controls;
    try g.runAll(init.gpa, kernels_buf[0..kernel_count], 0x766b, &tally);
    if (sg_admitted) {
        const pair_shapes = [_]core.spec.Shape{
            .{ .rows = 1, .n = 16, .k = 64 },
            .{ .rows = 2, .n = 257, .k = 128 },
            .{ .rows = 5, .n = 257, .k = 128 },
            .{ .rows = 1, .n = 16, .k = 2048 },
        };
        var pair_failures: usize = 0;
        for (pair_shapes, 0..) |shape, idx| {
            for ([_]g.Fill{ .random, .stress, .nonfinite }, 0..) |fill, fi| {
                const seed: u64 = 0x766b00 + idx * 4 + fi;
                const ok_a = try vec4_fixture.prepare(shape, fill, seed);
                const ok_b = try vec4_sg_fixture.?.prepare(shape, fill, seed);
                if (!ok_a or !ok_b) continue;
                try vec4_fixture.run();
                try vec4_sg_fixture.?.run();
                if (!std.mem.eql(u8, vec4_fixture.rig.outputBytes(), vec4_sg_fixture.?.rig.outputBytes())) {
                    std.debug.print("FAIL vec4-sg-pair shape={d}x{d}x{d} fill={s}: output bytes differ\n", .{ shape.rows, shape.n, shape.k, @tagName(fill) });
                    pair_failures += 1;
                    problems += 1;
                }
            }
        }
        if (pair_failures == 0)
            std.debug.print("PASS vec4-sg-pair: identical device output bytes across {d} paired shapes\n", .{pair_shapes.len});
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io)).toMilliseconds();
    std.debug.print("SUMMARY {s} {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} caught, {d} missed; {d} limit failures; gates {d} ms\n", .{ name, tally.kernels, tally.passed, tally.failed, tally.known, tally.controls, tally.caught, tally.missed, problems, elapsed });
    if (tally.problems() != 0 or tally.missed != 0 or problems != 0) return 1;
    return 0;
}
