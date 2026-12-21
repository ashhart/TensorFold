//! Measure production CUDA all-gather and an independent BF16 prefill-shaped projection on two streams.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const fixtures = @import("roce_gather_tests.zig");
const Gpu = check.Gpu;

const calls = 64;
const rows = 64;
const width = 4096;
const reduction = 4096;
const output_bytes = rows * width * @sizeOf(f32);
const workspace_bytes = 32 << 20;
const shard_sizes = [_]usize{ 4096, 16384, 32768, 65536 };

const Arm = enum { compute, nccl, roce, nccl_compute, roce_compute };

fn inputValue(rank: usize, call: usize, row: usize) f32 {
    return @floatFromInt(1 + 2 * call + rank + row % 2);
}

fn weightValue(col: usize) f32 {
    return @floatFromInt(1 + col % 4);
}

fn bf16(value: f32) u16 {
    // All fixture values are integers no greater than 129, exactly representable in BF16.
    return @truncate(@as(u32, @bitCast(value)) >> 16);
}

const Projection = struct {
    linear: *const cuda.cublaslt.Linear,
    inputs: cuda.DeviceBuffer,
    weights: cuda.DeviceBuffer,
    workspace: cuda.DeviceBuffer,
    output: cuda.DeviceBuffer,

    fn launch(p: Projection, stream: cuda.Stream, call: usize) !void {
        try p.linear.run(
            p.inputs.ptr + call * rows * reduction * @sizeOf(u16),
            p.weights.ptr,
            p.output.ptr + call * output_bytes,
            p.workspace.ptr,
            workspace_bytes,
            stream.handle,
        );
    }
};

fn nccl(g: *const cuda.tp_group.Group, stream: cuda.Stream, mine: u64, all: u64, size: usize) !void {
    try g.lib.check(g.lib.api.ncclAllGather(mine, all, size, .u8, g.comm, stream.handle), "overlap ncclAllGather");
}

fn measure(
    gpu: Gpu,
    g: *const cuda.tp_group.Group,
    transfer: cuda.Stream,
    compute: cuda.Stream,
    projection: Projection,
    mine: cuda.DeviceBuffer,
    all: cuda.DeviceBuffer,
    size: usize,
    arm: Arm,
    count: usize,
) !Timing {
    const has_compute = arm == .compute or arm == .nccl_compute or arm == .roce_compute;
    const has_transfer = arm != .compute;
    const use_roce = arm == .roce or arm == .roce_compute;
    const gathered_bytes = g.world * size;

    errdefer transfer.synchronize() catch {};
    errdefer compute.synchronize() catch {};
    // Real collective before every arm. Its output and timing are outside the observation.
    try nccl(g, transfer, mine.ptr, all.ptr, 16);
    if (has_transfer) try all.fill8(0xff, transfer.handle);
    if (has_compute) {
        try projection.output.fill8(0xff, compute.handle);
        try compute.synchronize();
    }
    try transfer.synchronize();

    var origin = try cuda.Event.init(gpu.d, true);
    defer origin.deinit();
    var transfer_start = try cuda.Event.init(gpu.d, true);
    defer transfer_start.deinit();
    var transfer_end = try cuda.Event.init(gpu.d, true);
    defer transfer_end.deinit();
    var compute_start = try cuda.Event.init(gpu.d, true);
    defer compute_start.deinit();
    var compute_end = try cuda.Event.init(gpu.d, true);
    defer compute_end.deinit();

    const t0 = check.now(gpu.io);
    try origin.record(transfer);
    if (has_compute) {
        try compute.wait(origin);
        try compute_start.record(compute);
    }
    if (has_transfer) try transfer_start.record(transfer);
    for (0..count) |i| {
        if (has_compute) try projection.launch(compute, i);
        if (has_transfer) {
            const input = mine.ptr + i * size;
            const output = all.ptr + i * gathered_bytes;
            if (use_roce)
                try g.allGather(transfer, input, output, size)
            else
                try nccl(g, transfer, input, output, size);
        }
    }
    if (has_compute) try compute_end.record(compute);
    if (has_transfer) try transfer_end.record(transfer);
    if (has_compute) try compute_end.synchronize();
    if (has_transfer) try transfer_end.synchronize();
    const t1 = check.now(gpu.io);
    if (has_transfer) try g.check();

    const c0 = if (has_compute) try cuda.Event.elapsedMs(origin, compute_start) else 0;
    const c1 = if (has_compute) try cuda.Event.elapsedMs(origin, compute_end) else 0;
    const l0 = if (has_transfer) try cuda.Event.elapsedMs(origin, transfer_start) else 0;
    const l1 = if (has_transfer) try cuda.Event.elapsedMs(origin, transfer_end) else 0;
    return .{
        .wall_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6,
        .compute_ms = c1 - c0,
        .transfer_ms = l1 - l0,
        .overlap_ms = @max(0, @min(c1, l1) - @max(c0, l0)),
    };
}

const Timing = struct { wall_ms: f64, compute_ms: f32, transfer_ms: f32, overlap_ms: f32 };

pub fn run(gpu: Gpu, rank: usize, world: usize) !void {
    try check.expect(world == 2 and rank < world, "roce-gather-overlap needs two ranks (rank {d} of {d})", .{ rank, world });
    var transfer = try cuda.Stream.init(gpu.d, true);
    defer transfer.deinit();
    var compute = try cuda.Stream.init(gpu.d, true);
    defer compute.deinit();
    var g = try cuda.tp_group.Group.open(gpu.d, rank, world);
    defer g.close();
    try g.openRoce(gpu.gpa, gpu.io, gpu.d, transfer, 512 << 10);
    const fast = g.fast orelse return error.RoceUnavailable;

    var lt = try cuda.cublaslt.Library.open();
    defer lt.close();
    var linear = try cuda.cublaslt.Linear.init(&lt, rows, width, reduction, .f32, workspace_bytes);
    defer linear.deinit();

    const inputs = try gpu.gpa.alloc(u16, calls * rows * reduction);
    defer gpu.gpa.free(inputs);
    for (0..calls) |i| for (0..rows) |row| {
        const at = (i * rows + row) * reduction;
        @memset(inputs[at..][0..reduction], bf16(inputValue(rank, i, row)));
    };
    const weights = try gpu.gpa.alloc(u16, width * reduction);
    defer gpu.gpa.free(weights);
    for (0..width) |col| @memset(weights[col * reduction ..][0..reduction], bf16(weightValue(col)));
    const want_compute = try gpu.gpa.alloc(f32, calls * rows * width);
    defer gpu.gpa.free(want_compute);
    for (0..calls) |i| for (0..rows) |row| {
        for (want_compute[(i * rows + row) * width ..][0..width], 0..) |*v, col| {
            v.* = inputValue(rank, i, row) * weightValue(col) * reduction;
        }
    };

    var device_inputs = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(inputs));
    defer device_inputs.free();
    var device_weights = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(weights));
    defer device_weights.free();
    var workspace = try cuda.DeviceBuffer.alloc(gpu.d, workspace_bytes);
    defer workspace.free();
    var output = try cuda.DeviceBuffer.alloc(gpu.d, calls * output_bytes);
    defer output.free();
    const projection: Projection = .{
        .linear = &linear,
        .inputs = device_inputs,
        .weights = device_weights,
        .workspace = workspace,
        .output = output,
    };
    const got_compute = try gpu.gpa.alloc(u8, calls * output_bytes);
    defer gpu.gpa.free(got_compute);
    const want_compute_bytes = std.mem.sliceAsBytes(want_compute);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(want_compute_bytes, &digest, .{});
    const compute_sha = std.fmt.bytesToHex(digest, .lower);

    for (shard_sizes) |size| {
        try check.expect(fast.fits(size), "RoCE must carry the {d}-byte shard", .{size});
        const stacked = size * world;
        const want_link = try gpu.gpa.alloc(u8, calls * stacked);
        defer gpu.gpa.free(want_link);
        const own_link = try gpu.gpa.alloc(u8, calls * size);
        defer gpu.gpa.free(own_link);
        const got_link = try gpu.gpa.alloc(u8, want_link.len);
        defer gpu.gpa.free(got_link);
        for (0..calls) |i| {
            fixtures.expected(want_link[i * stacked ..][0..stacked], size, i + 1, world);
            @memcpy(own_link[i * size ..][0..size], want_link[i * stacked + rank * size ..][0..size]);
        }
        std.crypto.hash.sha2.Sha256.hash(want_link, &digest, .{});
        const link_sha = std.fmt.bytesToHex(digest, .lower);
        var mine = try cuda.DeviceBuffer.fromHost(gpu.d, own_link);
        defer mine.free();
        var all = try cuda.DeviceBuffer.alloc(gpu.d, want_link.len);
        defer all.free();

        const arms = [_]Arm{ .compute, .nccl, .roce, .roce_compute, .nccl_compute };
        for (arms) |arm| _ = try measure(gpu, &g, transfer, compute, projection, mine, all, size, arm, 1);
        for (0..2) |rep| for (0..arms.len) |index| {
            const arm = arms[if (rep == 0) index else arms.len - index - 1];
            const t = try measure(gpu, &g, transfer, compute, projection, mine, all, size, arm, calls);
            if (arm != .compute) {
                try all.download(0, got_link);
                try check.sameBytes("overlap all-gather ordered payloads", got_link, want_link);
            }
            if (arm != .nccl and arm != .roce) {
                try output.download(0, got_compute);
                try check.sameBytes("overlap BF16 projection outputs", got_compute, want_compute_bytes);
            }
            if (arm == .roce_compute or arm == .nccl_compute) {
                try check.expect(t.overlap_ms > 0, "{s} GPU stream intervals did not overlap", .{@tagName(arm)});
            }
            std.debug.print(
                "RESULT gather-overlap rank={d} world={d} arm={s} bytes={d} calls={d} rep={d} " ++
                    "wall_ms={d:.4} transfer_ms={d:.4} compute_ms={d:.4} overlap_ms={d:.4} " ++
                    "transfer_sha256={s} compute_sha256={s}\n",
                .{
                    rank,                                                     world,                                                                    @tagName(arm), size, calls, rep, t.wall_ms, t.transfer_ms, t.compute_ms, t.overlap_ms,
                    @as([]const u8, if (arm == .compute) "-" else &link_sha), @as([]const u8, if (arm == .roce or arm == .nccl) "-" else &compute_sha),
                },
            );
        };
    }
}
