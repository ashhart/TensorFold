//! Model-free Vulkan subgroup lane-order and 32-lane shuffle probe across Qwen4 workgroup sizes (32, 128, 256, 512).
const std = @import("std");
const vk = @import("vulkan");

const timeout = 15 * std.time.ns_per_s;
const workgroups: u32 = 16;

const SizeCase = struct { local_x: u32, file: []const u8, expect_fail: bool = false };
const cases = [_]SizeCase{
    .{ .local_x = 32, .file = "subgroup_lane_probe_32.spv" },
    .{ .local_x = 128, .file = "subgroup_lane_probe_128.spv" },
    .{ .local_x = 256, .file = "subgroup_lane_probe_256.spv" },
    .{ .local_x = 512, .file = "subgroup_lane_probe_512.spv" },
    .{ .local_x = 128, .file = "subgroup_lane_probe_wrong_order.spv", .expect_fail = true },
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) {
        std.debug.print("usage: tf-vulkan-subgroup-lane-probe SPIRV_DIRECTORY\n", .{});
        return 2;
    }
    const dir = args[1];

    var rt = try vk.Runtime.open();
    defer rt.close();
    var d = try vk.Device.open(&rt, .{
        .preferred = .{ .subgroup_size_control = true, .compute_full_subgroups = true },
    });
    defer d.close();

    const name = std.mem.sliceTo(&d.properties.deviceName, 0);
    std.debug.print("GPU={s} vendor=0x{x} sgSize={d} minSg={d} maxSg={d} maxWgSg={d} sgCtrl={} fullSg={} reqStages=0x{x}\n", .{
        name,
        d.properties.vendorID,
        d.v11.subgroupSize,
        d.v13.minSubgroupSize,
        d.v13.maxSubgroupSize,
        d.v13.maxComputeWorkgroupSubgroups,
        d.features.subgroup_size_control,
        d.features.compute_full_subgroups,
        d.v13.requiredSubgroupSizeStages,
    });

    var cmd = try vk.Commands.init(&d);
    defer cmd.deinit();
    var staging = try vk.Buffer.init(&d, .staging, 4 << 20);
    defer staging.deinit();

    for (cases) |tc| {
        const spv = try loadShader(a, init.io, dir, tc.file);
        const req = vk.dispatch.requiredSubgroupSize(d.features, d.v13, .{ tc.local_x, 1, 1 });
        const admit32 = vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ tc.local_x, 1, 1 });
        var pipe = try vk.dispatch.Pipeline.init(&d, spv, .{
            .bindings = 2,
            .push_bytes = 0,
            .writes = 1 << 1,
        });
        defer pipe.deinit();

        const total_threads: usize = @as(usize, workgroups) * tc.local_x;
        const in_host = try a.alloc(f32, total_threads);
        defer a.free(in_host);
        for (0..workgroups) |wg| {
            for (0..tc.local_x) |lid| {
                const idx = wg * tc.local_x + lid;
                const raw: i32 = @intCast((wg * 513 + lid * 17 + 1) % 251);
                const sign: f32 = if ((wg + lid) % 3 == 0) -1.0 else 1.0;
                in_host[idx] = sign * (@as(f32, @floatFromInt(raw)) * (1.0 / 16.0) + @as(f32, @floatFromInt(lid)) * 1e-4);
            }
        }

        var in_buf = try vk.Buffer.init(&d, .device, total_threads * 4);
        defer in_buf.deinit();
        try vk.orExit(vk.upload(&cmd, in_buf, 0, staging, std.mem.sliceAsBytes(in_host), timeout));

        var out_buf = try vk.Buffer.init(&d, .device, total_threads * 8 * 4);
        defer out_buf.deinit();
        try vk.orExit(vk.fill(&cmd, out_buf, 0, out_buf.len, 0xa5a5a5a5, timeout));

        try pipe.bind(&.{
            .{ .buffer = &in_buf, .len = in_buf.len },
            .{ .buffer = &out_buf, .len = out_buf.len },
        });
        try vk.orExit(pipe.run(&cmd, &.{}, .{ workgroups, 1, 1 }, timeout));

        const out_host = try a.alloc(u32, total_threads * 8);
        defer a.free(out_host);
        try vk.orExit(vk.download(&cmd, out_buf, 0, staging, std.mem.sliceAsBytes(out_host), timeout));

        var min_sg: u32 = std.math.maxInt(u32);
        var max_sg: u32 = 0;
        var linear_mismatch: usize = 0;
        var xor_mismatch: usize = 0;
        var bcast0_mismatch: usize = 0;
        var span_bcast_mismatch: usize = 0;
        var peer_mismatch: usize = 0;

        for (0..workgroups) |wg| {
            // Compute exact 32-lane xor butterfly reference per 32-lane span.
            const spans = tc.local_x / 32;
            var span_sums: [16]u32 = undefined;
            for (0..spans) |sp| {
                var partial: [32]f32 = undefined;
                for (0..32) |lane| partial[lane] = in_host[wg * tc.local_x + sp * 32 + lane];
                var stride: usize = 16;
                while (stride > 0) : (stride >>= 1) {
                    var next: [32]f32 = undefined;
                    for (0..32) |lane| next[lane] = partial[lane] + partial[lane ^ stride];
                    partial = next;
                }
                span_sums[sp] = @bitCast(partial[0]);
            }

            for (0..tc.local_x) |lid| {
                const idx = wg * tc.local_x + lid;
                const rec = out_host[idx * 8 ..][0..8];
                const sg_size = rec[0];
                const sg_id = rec[1];
                const sg_inv = rec[2];
                const got_xor = rec[4];
                const got_bcast0 = rec[5];
                const got_span_bcast = rec[6];
                const got_peer = rec[7];

                min_sg = @min(min_sg, sg_size);
                max_sg = @max(max_sg, sg_size);

                if (sg_id * sg_size + sg_inv != lid) linear_mismatch += 1;
                const sp = lid / 32;
                const want_span_sum = span_sums[sp];
                if ((lid & 31) == 0 and got_xor != want_span_sum) xor_mismatch += 1;
                // lane 0 of this subgroup (sg_id * sg_size) -> span (sg_id * sg_size) / 32.
                const sg_lane0_span = (sg_id * sg_size) / 32;
                if (sg_lane0_span < spans and got_bcast0 != span_sums[sg_lane0_span]) bcast0_mismatch += 1;
                if (got_span_bcast != want_span_sum) span_bcast_mismatch += 1;
                const want_peer: u32 = @intCast((lid & ~@as(usize, 31)) + ((lid + 13) & 31));
                if (got_peer != want_peer) peer_mismatch += 1;
            }
        }

        std.debug.print("local_x={d} ({s}): req={?d} lanes32={} observed_sg={d}..{d} linear_err={d} xor32_err={d} bcast0_err={d} span_bcast_err={d} peer_err={d}\n", .{
            tc.local_x, if (tc.expect_fail) "control_wrong_order" else "exact", req, admit32, min_sg, max_sg, linear_mismatch, xor_mismatch, bcast0_mismatch, span_bcast_mismatch, peer_mismatch,
        });
        const any_err = linear_mismatch != 0 or xor_mismatch != 0 or bcast0_mismatch != 0 or span_bcast_mismatch != 0 or peer_mismatch != 0;
        if (tc.expect_fail) {
            if (!any_err) return error.SubgroupWrongOrderNotCaught;
        } else {
            if (!admit32 or min_sg < 32 or any_err) return error.SubgroupLaneOrderMismatch;
        }
    }

    std.debug.print("PASS Vulkan subgroup lane order and 32-lane shuffles across local_x = 32, 128, 256, 512 + planted wrong-order control refused\n", .{});
    return 0;
}

fn loadShader(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]align(4) const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const file = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const aligned = try a.alignedAlloc(u8, .@"4", file.len);
    @memcpy(aligned, file);
    return aligned;
}
