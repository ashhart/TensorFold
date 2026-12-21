//! Host unit and concurrency tests for multi-gen Linux ANE ABI-1/2/3, DVFS probe, exact-S rungs, and wavefronts.
const std = @import("std");
const builtin = @import("builtin");
const ane = @import("ane.zig");
const ane_format = @import("ane_format.zig");
const wf = @import("ane_wavefront.zig");
const t = std.testing;

fn makeRungSet(abi: ane.AbiGeneration) wf.RungProgramSet {
    var set: wf.RungProgramSet = .{ .abi = abi };
    set.register(.{ .rung = .s32, .kind = .anec, .digest = @splat(0x32), .io_binds = 4, .surface_bytes = 64 << 10 });
    set.register(.{ .rung = .s64, .kind = .hwx, .digest = @splat(0x64), .io_binds = 6, .surface_bytes = 128 << 10 });
    set.register(.{ .rung = .s128, .kind = .anep, .digest = @splat(0x80), .io_binds = 8, .surface_bytes = 256 << 10 });
    return set;
}

test "ane abi: negotiates ABI-1 (M1), ABI-2 (M2), ABI-3 (M4-M6) and refuses unsupported or non-ANE nodes" {
    const m1 = try ane.negotiateAbi(1, 0, 0, "apple-ane");
    try t.expectEqual(ane.AbiGeneration.abi1_m1, m1.generation);
    try t.expect(!m1.supports_prog_lookup);
    try t.expectEqual(@as(u32, 1), m1.default_priority);

    const m1_v11 = try ane.negotiateAbi(1, 1, 0, "ane");
    try t.expect(m1_v11.supports_prog_lookup);

    const m2 = try ane.negotiateAbi(2, 0, 0, "ane");
    try t.expectEqual(ane.AbiGeneration.abi2_m2, m2.generation);
    try t.expect(m2.supports_prog_lookup);
    try t.expectEqual(@as(usize, 16), m2.max_binds);

    const m6 = try ane.negotiateAbi(3, 2, 1, "ane-h17");
    try t.expectEqual(ane.AbiGeneration.abi3_m4_m6, m6.generation);
    try t.expect(m6.supports_dual_die);
    try t.expectEqual(@as(usize, 32), m6.max_binds);

    try t.expectError(ane.Error.Version, ane.negotiateAbi(0, 0, 0, "ane"));
    try t.expectError(ane.Error.Version, ane.negotiateAbi(4, 0, 0, "ane"));
    try t.expectError(ane.Error.NoNeuralEngine, ane.negotiateAbi(2, 0, 0, "amdxdna"));
    try t.expectError(ane.Error.NoNeuralEngine, ane.negotiateAbi(2, 0, 0, ""));
    try t.expectError(ane.Error.NoNeuralEngine, ane.negotiateAbi(2, 0, 0, "unrelated-panel-driver"));
    try t.expectError(ane.Error.NoNeuralEngine, ane.negotiateAbi(2, 0, 0, "ane-unrelated"));
    try t.expect(ane.isKnownAneDriverName("apple-ane-t6021"));
    try t.expect(!ane.isKnownAneDriverName("panel"));
}

test "ane abi: DRM version query fails closed on empty name, unrelated driver, or second-step ioctl error" {
    const MockIoctl = struct {
        calls: u32 = 0,
        fail_step: u32 = 0,
        major: i32 = 2,
        driver: []const u8 = "ane",

        fn call(self: *@This(), v: *ane.DrmVersion) ane.Error!void {
            self.calls += 1;
            if (self.calls == self.fail_step) return ane.Error.Device;
            v.version_major = self.major;
            if (self.calls == 1) {
                v.name_len = self.driver.len;
            } else {
                const dst: [*]u8 = @ptrFromInt(v.name);
                const n = @min(v.name_len, self.driver.len);
                @memcpy(dst[0..n], self.driver[0..n]);
                v.name_len = n;
            }
        }
    };

    var ok_mock: MockIoctl = .{ .major = 3, .driver = "ane-h17" };
    const ok_abi = try ane.queryVersionWith(&ok_mock, MockIoctl.call);
    try t.expectEqual(ane.AbiGeneration.abi3_m4_m6, ok_abi.generation);

    var fail2: MockIoctl = .{ .fail_step = 2, .driver = "ane" };
    try t.expectError(ane.Error.Device, ane.queryVersionWith(&fail2, MockIoctl.call));

    var empty_name: MockIoctl = .{ .driver = "" };
    try t.expectError(ane.Error.NoNeuralEngine, ane.queryVersionWith(&empty_name, MockIoctl.call));

    var panel: MockIoctl = .{ .driver = "unrelated-panel-driver" };
    try t.expectError(ane.Error.NoNeuralEngine, ane.queryVersionWith(&panel, MockIoctl.call));
}

test "ane discovery: enumerates dual-ANE multi-die nodes ascending and skips non-ANE or unsupported ABIs" {
    const probes = [_]ane.NodeProbe{
        .{ .minor = 3, .major = 3, .minor_ver = 1, .driver_name = "ane", .dvfs = .{ .level = 5 } },
        .{ .minor = 1, .major = 2, .driver_name = "intel_vpu" },
        .{ .minor = 2, .major = 4, .driver_name = "ane" },
        .{ .minor = 0, .major = 3, .minor_ver = 1, .driver_name = "ane", .dvfs = .{ .level = 5 } },
    };
    const found = try ane.discoverFromProbes(t.allocator, &probes);
    defer t.allocator.free(found);
    try t.expectEqual(@as(usize, 2), found.len);
    try t.expectEqual(@as(u8, 0), found[0].minor);
    try t.expectEqual(@as(u8, 0), found[0].die_index);
    try t.expectEqual(ane.AbiGeneration.abi3_m4_m6, found[0].abi.generation);
    try t.expectEqual(@as(u8, 3), found[1].minor);
    try t.expectEqual(@as(u8, 1), found[1].die_index);

    const none_probes = [_]ane.NodeProbe{.{ .minor = 0, .major = 9, .driver_name = "ane" }};
    try t.expectError(ane.Error.NoNeuralEngine, ane.discoverFromProbes(t.allocator, &none_probes));
}

test "ane dvfs: parses /sys/.../ane/perf_state formats and detects optimal level 5 vs throttled" {
    const kv = ane.parsePerfState("dvfs_level=5 max_level=5 freq_mhz=1480\n").?;
    try t.expectEqual(@as(u32, 5), kv.level);
    try t.expectEqual(@as(?u32, 5), kv.max_level);
    try t.expectEqual(@as(?u32, 1480), kv.freq_mhz);
    try t.expect(kv.isOptimal());

    const pstate = ane.parsePerfState("P2\n").?;
    try t.expectEqual(@as(u32, 2), pstate.level);
    try t.expect(!pstate.isOptimal());

    const bare = ane.parsePerfState("5\n").?;
    try t.expect(bare.isOptimal());
    try t.expect(ane.parsePerfState("unparseable") == null);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "perf_state", .data = "state=5 freq_mhz=1500\n" });
    const full = try tmp.dir.realPathFileAlloc(t.io, "perf_state", t.allocator);
    defer t.allocator.free(full);
    const probed = ane.probeDvfsAt(t.io, full).?;
    try t.expectEqual(@as(u32, 5), probed.level);
    try t.expect(probed.isOptimal());
}

test "ane wavefront: exact-S rungs (32/64/128) and strict outside_envelope refusal contract" {
    try t.expectEqual(wf.Rung.s32, try wf.selectExactRung(32));
    try t.expectEqual(wf.Rung.s64, try wf.selectExactRung(64));
    try t.expectEqual(wf.Rung.s128, try wf.selectExactRung(128));
    for ([_]u32{ 0, 1, 16, 31, 48, 63, 96, 127, 256 }) |bad_s| {
        try t.expectError(error.OutsideEnvelope, wf.selectExactRung(bad_s));
    }

    const tiles = try wf.planExactRungTiling(t.allocator, 224);
    defer t.allocator.free(tiles);
    try t.expectEqualSlices(wf.Rung, &.{ .s128, .s64, .s32 }, tiles);
    try t.expectError(error.OutsideEnvelope, wf.planExactRungTiling(t.allocator, 0));
    try t.expectError(error.OutsideEnvelope, wf.planExactRungTiling(t.allocator, 48));

    const env: wf.Envelope = .{};
    const set = makeRungSet(.abi3_m4_m6);
    var reason: wf.RefusalReason = .zero_dimension;

    const ok_spec: wf.TaskSpec = .{
        .spatial = 64,
        .channels = 1024,
        .io_binds = 4,
        .surface_bytes = 128 << 10,
        .expected_digest = @splat(0x64),
    };
    const ok_bundle = try wf.validateTask(env, .abi3_m4_m6, &set, ok_spec, &reason);
    try t.expectEqual(wf.BundleKind.hwx, ok_bundle.kind);

    try t.expectError(
        error.OutsideEnvelope,
        wf.validateTask(
            env,
            .abi3_m4_m6,
            &set,
            .{ .spatial = 48, .channels = 1024, .io_binds = 4, .surface_bytes = 64 << 10 },
            &reason,
        ),
    );
    try t.expectEqual(wf.RefusalReason.non_rung_spatial, reason);
    try t.expectEqualStrings("outside_envelope:non_rung_spatial", reason.code());

    try t.expectError(
        error.OutsideEnvelope,
        wf.validateTask(
            env,
            .abi3_m4_m6,
            &set,
            .{ .spatial = 64, .channels = 1025, .io_binds = 4, .surface_bytes = 64 << 10 },
            &reason,
        ),
    );
    try t.expectEqual(wf.RefusalReason.unaligned_channels, reason);

    try t.expectError(
        error.OutsideEnvelope,
        wf.validateTask(
            env,
            .abi2_m2,
            &set,
            .{ .spatial = 64, .channels = 1024, .io_binds = 4, .surface_bytes = 64 << 10 },
            &reason,
        ),
    );
    try t.expectEqual(wf.RefusalReason.abi_outside_envelope, reason);

    const bad_digest_spec: wf.TaskSpec = .{
        .spatial = 64,
        .channels = 1024,
        .io_binds = 4,
        .surface_bytes = 64 << 10,
        .expected_digest = @splat(0x00),
    };
    try t.expectError(error.OutsideEnvelope, wf.validateTask(env, .abi3_m4_m6, &set, bad_digest_spec, &reason));
    try t.expectEqual(wf.RefusalReason.digest_mismatch, reason);
}

test "ane wavefront: dual-ANE persistent workers match single-ANE bit-identically and reuse threads" {
    const a = t.allocator;
    const set = makeRungSet(.abi3_m4_m6);
    const env: wf.Envelope = .{};
    const spec64: wf.TaskSpec = .{ .spatial = 64, .channels = 512, .io_binds = 4, .surface_bytes = 64 << 10 };
    const spec128: wf.TaskSpec = .{ .spatial = 128, .channels = 512, .io_binds = 6, .surface_bytes = 128 << 10 };
    const spec32: wf.TaskSpec = .{ .spatial = 32, .channels = 512, .io_binds = 4, .surface_bytes = 32 << 10 };

    const deps_merge = [_]u32{ 10, 11, 12, 13 };
    const deps_tail = [_]u32{20};
    const nodes = [_]wf.DagNode{
        .{ .id = 13, .spec = spec64, .payload = 3 },
        .{ .id = 10, .spec = spec64, .payload = 0 },
        .{ .id = 12, .spec = spec128, .payload = 2 },
        .{ .id = 11, .spec = spec64, .payload = 1 },
        .{ .id = 20, .deps = &deps_merge, .spec = spec128, .payload = 4 },
        .{ .id = 30, .deps = &deps_tail, .spec = spec32, .payload = 5 },
    };

    var plan1 = try wf.planWaves(a, &nodes, 1, env, .abi3_m4_m6, &set, null);
    defer plan1.deinit(a);
    var plan2 = try wf.planWaves(a, &nodes, 2, env, .abi3_m4_m6, &set, null);
    defer plan2.deinit(a);
    try t.expectEqual(@as(usize, 3), plan2.waveCount());
    try t.expectEqual(@as(usize, 4), plan2.waveSlice(0).len);
    try t.expectEqual(@as(u32, 0), plan2.waveSlice(0)[0].device_index);
    try t.expectEqual(@as(u32, 1), plan2.waveSlice(0)[1].device_index);

    const RunCtx = struct {
        out: *[6]u64,
        used_dev: *[6]u32,
        fail_id: ?u32 = null,

        fn exec(self: *@This(), dev: u32, item: wf.ScheduledItem) !void {
            if (self.fail_id) |fid| if (item.node_id == fid) return error.SimulatedAneFault;
            const slot = item.payload;
            self.used_dev[slot] = dev;
            if (item.node_id == 20) {
                self.out[slot] = self.out[0] + self.out[1] + self.out[2] + self.out[3];
            } else if (item.node_id == 30) {
                self.out[slot] = self.out[4] * 3 + item.rung.spatial();
            } else {
                self.out[slot] = @as(u64, item.node_id) * 100 + item.rung.spatial();
            }
        }
    };

    var out1: [6]u64 = @splat(0);
    var devs1: [6]u32 = @splat(99);
    var ctx1: RunCtx = .{ .out = &out1, .used_dev = &devs1 };
    const exec1 = try wf.WavefrontExecutor(*RunCtx).init(a, t.io, 1, &ctx1, RunCtx.exec);
    defer exec1.deinit();
    try exec1.execute(&plan1);

    var out2: [6]u64 = @splat(0);
    var devs2: [6]u32 = @splat(99);
    var ctx2: RunCtx = .{ .out = &out2, .used_dev = &devs2 };
    const exec2 = try wf.WavefrontExecutor(*RunCtx).init(a, t.io, 2, &ctx2, RunCtx.exec);
    defer exec2.deinit();
    try exec2.execute(&plan2);
    try t.expectEqualSlices(u64, &out1, &out2);
    try t.expectEqual(@as(u32, 0), devs2[0]);
    try t.expectEqual(@as(u32, 1), devs2[1]);
    try t.expectEqual(@as(u32, 2), exec2.spawn_count);

    @memset(&out2, 0);
    try exec2.execute(&plan2);
    try t.expectEqualSlices(u64, &out1, &out2);
    try t.expectEqual(@as(u32, 2), exec2.spawn_count);
    try t.expectEqual(@as(u64, 2), exec2.runs_executed);
    try t.expectEqual(@as(u64, 6), exec2.waves_executed);

    ctx2.fail_id = 12;
    try t.expectError(error.SimulatedAneFault, exec2.execute(&plan2));

    const cyc_a = [_]u32{2};
    const cyc_b = [_]u32{1};
    const cyclic = [_]wf.DagNode{
        .{ .id = 1, .deps = &cyc_a, .spec = spec64 },
        .{ .id = 2, .deps = &cyc_b, .spec = spec64 },
    };
    try t.expectError(error.CyclicDependency, wf.planWaves(a, &cyclic, 2, env, .abi3_m4_m6, &set, null));
}

test "ane format: digest matches the driver framing over ascending sections" {
    const a = t.allocator;
    var one = [_]u8{ 1, 2, 3 };
    var two = [_]u8{ 9, 8 };
    var sections = [_]ane_format.Section{
        .{ .id = 2, .bytes = &two },
        .{ .id = 1, .bytes = &one },
    };
    const d = try ane_format.digest(a, &sections);
    var want: [32]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u64, hdr[0..8], 1, .little);
    std.mem.writeInt(u64, hdr[8..16], 3, .little);
    h.update(&hdr);
    h.update(&one);
    std.mem.writeInt(u64, hdr[0..8], 2, .little);
    std.mem.writeInt(u64, hdr[8..16], 2, .little);
    h.update(&hdr);
    h.update(&two);
    h.final(&want);
    try t.expectEqualSlices(u8, &want, &d);
}

test "ane devices: enumerates ABI-1/2/3 nodes or reports NoNeuralEngine cleanly" {
    const a = t.allocator;
    if (ane.Device.devices(a)) |devs| {
        defer a.free(devs);
        try t.expect(devs.len >= 1);
        for (devs, 0..) |d, i| {
            try t.expectEqual(@as(u8, @intCast(i)), d.die_index);
            try t.expect(std.mem.startsWith(u8, d.devicePath(), "/dev/accel/accel"));
            d.deinit();
        }
    } else |err| {
        try t.expectEqual(ane.Error.NoNeuralEngine, err);
    }
    if (comptime builtin.os.tag != .linux) {
        try t.expectError(ane.Error.NoNeuralEngine, ane.Device.init(0));
    }
}

test "ane wavefront: planWaves and tiling do not leak on any allocation failure" {
    const Runner = struct {
        fn run(a: std.mem.Allocator) !void {
            const set = makeRungSet(.abi3_m4_m6);
            const env: wf.Envelope = .{};
            const spec: wf.TaskSpec = .{ .spatial = 64, .channels = 512, .io_binds = 4, .surface_bytes = 64 << 10 };
            const deps_merge = [_]u32{ 1, 2 };
            const nodes = [_]wf.DagNode{
                .{ .id = 1, .spec = spec, .payload = 0 },
                .{ .id = 2, .spec = spec, .payload = 1 },
                .{ .id = 3, .deps = &deps_merge, .spec = spec, .payload = 2 },
            };
            var plan = try wf.planWaves(a, &nodes, 2, env, .abi3_m4_m6, &set, null);
            defer plan.deinit(a);
            const tiles = try wf.planExactRungTiling(a, 224);
            defer a.free(tiles);
            const probes = [_]ane.NodeProbe{
                .{ .minor = 0, .major = 3, .driver_name = "ane" },
                .{ .minor = 1, .major = 3, .driver_name = "apple-ane" },
            };
            const found = try ane.discoverFromProbes(a, &probes);
            defer a.free(found);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Runner.run, .{});
}
