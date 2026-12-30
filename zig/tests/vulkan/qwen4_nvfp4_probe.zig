//! Model-free live Vulkan contract for Qwen4 NVFP4 experts vs unfused CPU oracle, guards, and 4 controls.
const std = @import("std");
const vk = @import("vulkan");
const op = vk.qwen4_nvfp4;

const timeout = 30 * std.time.ns_per_s;

const Case = struct {
    n: u32,
    k: u32,
    repeat: u32,
    map: bool,
    gs_buf: bool = true,
    pool: u32,
    ids: u32,
    rows: []const u32,
    nonfinite: bool = false,
};

// Matches `zig/tests/qwen4/metal_nvfp4_experts_test.zig` plus scalar global_scale coverage.
const cases = [_]Case{
    .{ .n = 512, .k = 2048, .repeat = 8, .map = false, .pool = 16, .ids = 16, .rows = &.{ 1, 2, 4, 16 } },
    .{ .n = 512, .k = 2048, .repeat = 8, .map = true, .pool = 24, .ids = 256, .rows = &.{ 1, 2, 4, 16 } },
    .{ .n = 2048, .k = 512, .repeat = 1, .map = true, .pool = 24, .ids = 256, .rows = &.{ 8, 16, 32, 128 } },
    .{ .n = 37, .k = 128, .repeat = 1, .map = true, .gs_buf = false, .pool = 5, .ids = 9, .rows = &.{ 1, 3, 11, 64 } },
    .{ .n = 18, .k = 64, .repeat = 2, .map = true, .pool = 3, .ids = 4, .rows = &.{ 2, 9 } },
    .{ .n = 64, .k = 256, .repeat = 1, .map = true, .pool = 4, .ids = 6, .rows = &.{ 4, 12 }, .nonfinite = true },
};

const seeds = [_]u64{ 0x9e37_79b9_7f4a_7c15, 0x0123_4567_89ab_cdef, 7 };

const Control = struct { name: []const u8, file: []const u8 };
const controls = [_]Control{
    .{ .name = "skip_tail", .file = "qwen4_nvfp4_experts_skip_tail.spv" },
    .{ .name = "rev_tree", .file = "qwen4_nvfp4_experts_rev_tree.spv" },
    .{ .name = "skip_gs", .file = "qwen4_nvfp4_experts_skip_gs.spv" },
    .{ .name = "skip_unmapped", .file = "qwen4_nvfp4_experts_skip_unmapped.spv" },
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) {
        std.debug.print("usage: tf-vulkan-nvfp4-probe SPIRV_DIRECTORY\n", .{});
        return 2;
    }
    const dir = args[1];
    const ref_spv = try loadShader(a, init.io, dir, "qwen4_nvfp4_experts.spv");

    var rt = try vk.Runtime.open();
    defer rt.close();
    var d = try vk.Device.open(&rt, .{
        .features = .{ .storage16 = true, .int16 = true },
        .preferred = .{ .subgroup_size_control = true, .compute_full_subgroups = true },
    });
    defer d.close();
    const dev_name = std.mem.sliceTo(&d.properties.deviceName, 0);
    std.debug.print("GPU={s} vendor=0x{x} sgSize={d} minSg={d} maxSg={d} sgCtrl={} fullSg={}\n", .{
        dev_name,
        d.properties.vendorID,
        d.v11.subgroupSize,
        d.v13.minSubgroupSize,
        d.v13.maxSubgroupSize,
        d.features.subgroup_size_control,
        d.features.compute_full_subgroups,
    });
    var cmd = try vk.Commands.init(&d);
    defer cmd.deinit();
    var staging = try vk.Buffer.init(&d, .staging, 4 << 20);
    defer staging.deinit();

    var ref_op = try op.Experts.init(&d, ref_spv);
    defer ref_op.deinit();

    for (seeds) |seed| {
        const counts = try runSuite(init.gpa, &d, &cmd, staging, &ref_op, seed);
        std.debug.print("seed {x}: {d} outputs, {d} nonzero, {d} NaN, {d} differ\n", .{
            seed, counts.outputs, counts.nonzero, counts.nan, counts.differing,
        });
        if (counts.differing != 0) return error.VulkanNvfp4BitMismatch;
        if (counts.nonzero <= counts.outputs / 2 or counts.nan == 0) return error.VulkanNvfp4DegenerateFixture;
    }

    try checkOffsetGuards(init.gpa, &d, &cmd, staging, &ref_op);
    try checkSingleEqualsMultiRow(init.gpa, &d, &cmd, staging, &ref_op);

    for (controls) |ctrl| {
        const spv = try loadShader(a, init.io, dir, ctrl.file);
        var planted = try op.Experts.init(&d, spv);
        defer planted.deinit();
        const counts = try runSuite(init.gpa, &d, &cmd, staging, &planted, seeds[0]);
        std.debug.print("control {s}: {d} outputs differ\n", .{ ctrl.name, counts.differing });
        if (counts.differing == 0) return error.VulkanNvfp4ControlNotCaught;
    }

    std.debug.print("PASS Vulkan Qwen4 NVFP4 unfused exact parity ({d} seeds, {d} cases, offset guards, row invariance, and {d}/{d} controls)\n", .{
        seeds.len, cases.len, controls.len, controls.len,
    });
    return 0;
}

fn loadShader(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]align(4) const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const file = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const aligned = try a.alignedAlloc(u8, .@"4", file.len);
    @memcpy(aligned, file);
    return aligned;
}

fn uploaded(d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, data: []const u8) !vk.Buffer {
    const len = std.mem.alignForward(u64, @max(data.len, 4), 4);
    var b = try vk.Buffer.init(d, .device, len);
    errdefer b.deinit();
    if (data.len > 0) try vk.orExit(vk.upload(cmd, b, 0, staging, data, timeout));
    return b;
}

const Counts = struct { differing: usize = 0, outputs: usize = 0, nonzero: usize = 0, nan: usize = 0 };

fn runSuite(a: std.mem.Allocator, d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, kernels: *op.Experts, seed: u64) !Counts {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var counts: Counts = .{};

    for (cases) |tc| {
        const w_words: u32 = tc.n * (tc.k / 8);
        const s_halfs: u32 = tc.n * (tc.k / 32);
        const w_stride_words: u32 = if (tc.map) w_words + 64 else w_words;
        const s_stride_halfs: u32 = if (tc.map) s_halfs + 64 else s_halfs;

        const w_host = try a.alloc(u32, @as(usize, tc.pool) * w_stride_words);
        defer a.free(w_host);
        rng.bytes(std.mem.sliceAsBytes(w_host));

        const s_host = try a.alloc(u16, @as(usize, tc.pool) * s_stride_halfs);
        defer a.free(s_host);
        const s_bytes = std.mem.sliceAsBytes(s_host);
        for (s_bytes) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);
        if (tc.nonfinite) {
            s_bytes[3] = 0x7f;
            s_bytes[@as(usize, s_stride_halfs) * 2 + 5] = 0xff;
        }

        const gs_host = try a.alloc(f32, tc.pool);
        defer a.free(gs_host);
        for (gs_host) |*g| g.* = 0.25 + rng.float(f32) * 0.75;

        const map_host = try a.alloc(u32, tc.ids);
        defer a.free(map_host);
        @memset(map_host, op.unmapped_slot);
        var mapped: [32]u32 = undefined;
        for (0..tc.pool) |p| {
            const eid: u32 = if (tc.map) @intCast((p * 11 + 3) % tc.ids) else @intCast(p);
            map_host[eid] = @intCast(p);
            mapped[p] = eid;
        }
        const missing: ?u32 = if (tc.map) for (0..tc.ids) |e| {
            if (map_host[e] == op.unmapped_slot) break @intCast(e);
        } else null else null;

        var w_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(w_host));
        defer w_buf.deinit();
        var s_buf = try uploaded(d, cmd, staging, s_bytes);
        defer s_buf.deinit();
        var gs_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(gs_host));
        defer gs_buf.deinit();
        var map_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(map_host));
        defer map_buf.deinit();

        for (tc.rows) |rows| {
            const slots = rows * tc.repeat;
            const x_host = try a.alloc(u16, @as(usize, rows) * tc.k);
            defer a.free(x_host);
            for (x_host) |*v| v.* = op.narrowBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (tc.nonfinite) x_host[tc.k + 7] = 0x7f80;

            const ids_host = try a.alloc(u32, slots);
            defer a.free(ids_host);
            for (ids_host, 0..) |*id, i| {
                id.* = if (missing != null and i % 7 == 6) missing.? else mapped[rng.uintLessThan(usize, tc.pool)];
            }

            const out_elems = @as(usize, slots) * tc.n;
            const want = try a.alloc(u16, out_elems);
            defer a.free(want);
            const got = try a.alloc(u16, out_elems);
            defer a.free(got);

            const flags: u32 = (if (tc.map) op.flag_use_map else 0) | (if (tc.gs_buf) op.flag_use_gs_buf else 0);
            const params: op.Params = .{
                .slots = slots,
                .n = tc.n,
                .k = tc.k,
                .group = 64,
                .repeat = tc.repeat,
                .flags = flags,
                .w_stride_words = w_stride_words,
                .s_stride_halfs = s_stride_halfs,
                .global_scale = 0.625,
            };
            const limits: op.Limits = .{ .pool_slots = tc.pool, .map_len = if (tc.map) tc.ids else 0 };

            try op.reference(
                x_host,
                w_host,
                s_host,
                if (tc.gs_buf) gs_host else null,
                ids_host,
                if (tc.map) map_host else null,
                want,
                params,
                limits,
            );

            var x_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(x_host));
            defer x_buf.deinit();
            var ids_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(ids_host));
            defer ids_buf.deinit();
            var out_buf = try vk.Buffer.init(d, .device, std.mem.alignForward(u64, out_elems * 2, 4));
            defer out_buf.deinit();
            try vk.orExit(vk.fill(cmd, out_buf, 0, out_buf.len, 0xa5a5a5a5, timeout));

            try vk.orExit(kernels.run(cmd, params, limits, .{
                .x = .{ .buffer = &x_buf },
                .w = .{ .buffer = &w_buf },
                .s = .{ .buffer = &s_buf },
                .global_scales = if (tc.gs_buf) .{ .buffer = &gs_buf } else null,
                .ids = .{ .buffer = &ids_buf },
                .slot_map = if (tc.map) .{ .buffer = &map_buf } else null,
                .out = .{ .buffer = &out_buf },
            }, timeout));

            try vk.orExit(vk.download(cmd, out_buf, 0, staging, std.mem.sliceAsBytes(got), timeout));
            for (got, want) |g, v| {
                counts.differing += @intFromBool(g != v);
                counts.outputs += 1;
                counts.nonzero += @intFromBool(v & 0x7fff != 0);
                counts.nan += @intFromBool(v & 0x7fff > 0x7f80);
            }
        }
    }
    return counts;
}

/// Non-zero Region.byte_offset and sentinel guard bytes around output verify descriptor windowing.
fn checkOffsetGuards(a: std.mem.Allocator, d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, kernels: *op.Experts) !void {
    const n: u32 = 19;
    const k: u32 = 64;
    const slots: u32 = 3;
    const pool: u32 = 2;
    const map_len: u32 = 4;
    const w_stride_words: u32 = n * (k / 8) + 8;
    const s_stride_halfs: u32 = n * (k / 32) + 6;
    const pad_u16: usize = 3; // 6-byte odd-aligned offset for u16 buffers
    const pad_u32: usize = 5; // 20-byte non-minStorageBufferOffsetAlignment offset for u32/f32 buffers

    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rng = prng.random();

    const x_full = try a.alloc(u16, pad_u16 + slots * k + pad_u16);
    defer a.free(x_full);
    @memset(x_full, 0xa5a5);
    for (x_full[pad_u16..][0 .. slots * k]) |*v| v.* = op.narrowBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

    const w_full = try a.alloc(u32, pad_u32 + pool * w_stride_words + pad_u32);
    defer a.free(w_full);
    @memset(w_full, 0xa5a5a5a5);
    rng.bytes(std.mem.sliceAsBytes(w_full[pad_u32..][0 .. pool * w_stride_words]));

    const s_full = try a.alloc(u16, pad_u16 + pool * s_stride_halfs + pad_u16);
    defer a.free(s_full);
    @memset(s_full, 0xa5a5);
    for (std.mem.sliceAsBytes(s_full[pad_u16..][0 .. pool * s_stride_halfs])) |*v| {
        v.* = (@as(u8, rng.int(u1)) << 7) | ((3 + rng.uintLessThan(u8, 6)) << 3) | rng.int(u3);
    }

    const gs_full = try a.alloc(f32, pad_u32 + pool + pad_u32);
    defer a.free(gs_full);
    @memset(gs_full, -999.0);
    gs_full[pad_u32] = 0.75;
    gs_full[pad_u32 + 1] = 0.375;

    const ids_full = try a.alloc(u32, pad_u32 + slots + pad_u32);
    defer a.free(ids_full);
    @memset(ids_full, 0xa5a5a5a5);
    ids_full[pad_u32 + 0] = 1;
    ids_full[pad_u32 + 1] = 3; // unmapped
    ids_full[pad_u32 + 2] = 2;

    const map_full = try a.alloc(u32, pad_u32 + map_len + pad_u32);
    defer a.free(map_full);
    @memset(map_full, op.unmapped_slot);
    map_full[pad_u32 + 1] = 0;
    map_full[pad_u32 + 2] = 1;

    const params: op.Params = .{
        .slots = slots,
        .n = n,
        .k = k,
        .group = 64,
        .repeat = 1,
        .flags = op.flag_use_map | op.flag_use_gs_buf,
        .w_stride_words = w_stride_words,
        .s_stride_halfs = s_stride_halfs,
    };
    const limits: op.Limits = .{ .pool_slots = pool, .map_len = map_len };

    const want = try a.alloc(u16, slots * n);
    defer a.free(want);
    try op.reference(
        x_full[pad_u16..][0 .. slots * k],
        w_full[pad_u32..][0 .. pool * w_stride_words],
        s_full[pad_u16..][0 .. pool * s_stride_halfs],
        gs_full[pad_u32..][0..pool],
        ids_full[pad_u32..][0..slots],
        map_full[pad_u32..][0..map_len],
        want,
        params,
        limits,
    );

    var x_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(x_full));
    defer x_buf.deinit();
    var w_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(w_full));
    defer w_buf.deinit();
    var s_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(s_full));
    defer s_buf.deinit();
    var gs_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(gs_full));
    defer gs_buf.deinit();
    var ids_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(ids_full));
    defer ids_buf.deinit();
    var map_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(map_full));
    defer map_buf.deinit();

    const out_full_elems = pad_u16 + slots * n + pad_u16;
    const out_bytes = std.mem.alignForward(u64, out_full_elems * 2, 4);
    var out_buf = try vk.Buffer.init(d, .device, out_bytes);
    defer out_buf.deinit();
    try vk.orExit(vk.fill(cmd, out_buf, 0, out_buf.len, 0xa5a5a5a5, timeout));

    try vk.orExit(kernels.run(cmd, params, limits, .{
        .x = .{ .buffer = &x_buf, .byte_offset = pad_u16 * 2 },
        .w = .{ .buffer = &w_buf, .byte_offset = pad_u32 * 4 },
        .s = .{ .buffer = &s_buf, .byte_offset = pad_u16 * 2 },
        .global_scales = .{ .buffer = &gs_buf, .byte_offset = pad_u32 * 4 },
        .ids = .{ .buffer = &ids_buf, .byte_offset = pad_u32 * 4 },
        .slot_map = .{ .buffer = &map_buf, .byte_offset = pad_u32 * 4 },
        .out = .{ .buffer = &out_buf, .byte_offset = pad_u16 * 2 },
    }, timeout));

    const out_full = try a.alloc(u16, out_full_elems);
    defer a.free(out_full);
    try vk.orExit(vk.download(cmd, out_buf, 0, staging, std.mem.sliceAsBytes(out_full), timeout));

    for (out_full[0..pad_u16]) |v| if (v != 0xa5a5) return error.VulkanNvfp4GuardMismatch;
    for (out_full[pad_u16 + slots * n ..]) |v| if (v != 0xa5a5) return error.VulkanNvfp4GuardMismatch;
    for (out_full[pad_u16..][0 .. slots * n], want) |g, v| {
        if (g != v) return error.VulkanNvfp4OffsetMismatch;
    }
}

/// One row (repeat slots) must produce the exact same GPU bits as multi-row batching.
fn checkSingleEqualsMultiRow(a: std.mem.Allocator, d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, kernels: *op.Experts) !void {
    const n: u32 = 37;
    const k: u32 = 128;
    const repeat: u32 = 8;
    const rows: u32 = 4;
    const slots: u32 = rows * repeat;
    const pool: u32 = 6;
    const map_len: u32 = 16;
    const w_stride_words: u32 = n * (k / 8) + 16;
    const s_stride_halfs: u32 = n * (k / 32) + 8;

    var prng = std.Random.DefaultPrng.init(0x7061_7269_7479);
    const rng = prng.random();

    const x_host = try a.alloc(u16, rows * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = op.narrowBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

    const w_host = try a.alloc(u32, pool * w_stride_words);
    defer a.free(w_host);
    rng.bytes(std.mem.sliceAsBytes(w_host));

    const s_host = try a.alloc(u16, pool * s_stride_halfs);
    defer a.free(s_host);
    for (std.mem.sliceAsBytes(s_host)) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);

    const gs_host = try a.alloc(f32, pool);
    defer a.free(gs_host);
    for (gs_host) |*g| g.* = 0.25 + rng.float(f32) * 0.75;

    const map_host = try a.alloc(u32, map_len);
    defer a.free(map_host);
    @memset(map_host, op.unmapped_slot);
    for (0..pool) |p| map_host[(p * 3 + 1) % map_len] = @intCast(p);

    const ids_host = try a.alloc(u32, slots);
    defer a.free(ids_host);
    for (ids_host, 0..) |*id, i| {
        id.* = if (i % 9 == 8) 0 else @intCast(((i % pool) * 3 + 1) % map_len);
    }

    var x_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(x_host));
    defer x_buf.deinit();
    var w_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(w_host));
    defer w_buf.deinit();
    var s_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(s_host));
    defer s_buf.deinit();
    var gs_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(gs_host));
    defer gs_buf.deinit();
    var ids_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(ids_host));
    defer ids_buf.deinit();
    var map_buf = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(map_host));
    defer map_buf.deinit();

    var batched_buf = try vk.Buffer.init(d, .device, std.mem.alignForward(u64, slots * n * 2, 4));
    defer batched_buf.deinit();
    try vk.orExit(vk.fill(cmd, batched_buf, 0, batched_buf.len, 0xa5a5a5a5, timeout));

    const params: op.Params = .{
        .slots = slots,
        .n = n,
        .k = k,
        .group = 64,
        .repeat = repeat,
        .flags = op.flag_use_map | op.flag_use_gs_buf,
        .w_stride_words = w_stride_words,
        .s_stride_halfs = s_stride_halfs,
    };
    const limits: op.Limits = .{ .pool_slots = pool, .map_len = map_len };
    try vk.orExit(kernels.run(cmd, params, limits, .{
        .x = .{ .buffer = &x_buf },
        .w = .{ .buffer = &w_buf },
        .s = .{ .buffer = &s_buf },
        .global_scales = .{ .buffer = &gs_buf },
        .ids = .{ .buffer = &ids_buf },
        .slot_map = .{ .buffer = &map_buf },
        .out = .{ .buffer = &batched_buf },
    }, timeout));

    const batched = try a.alloc(u16, slots * n);
    defer a.free(batched);
    try vk.orExit(vk.download(cmd, batched_buf, 0, staging, std.mem.sliceAsBytes(batched), timeout));

    var one_buf = try vk.Buffer.init(d, .device, std.mem.alignForward(u64, repeat * n * 2, 4));
    defer one_buf.deinit();
    const one = try a.alloc(u16, repeat * n);
    defer a.free(one);
    for (0..rows) |r| {
        try vk.orExit(vk.fill(cmd, one_buf, 0, one_buf.len, 0x5a5a5a5a, timeout));
        var p1 = params;
        p1.slots = repeat;
        try vk.orExit(kernels.run(cmd, p1, limits, .{
            .x = .{ .buffer = &x_buf, .byte_offset = r * k * 2 },
            .w = .{ .buffer = &w_buf },
            .s = .{ .buffer = &s_buf },
            .global_scales = .{ .buffer = &gs_buf },
            .ids = .{ .buffer = &ids_buf, .byte_offset = r * repeat * 4 },
            .slot_map = .{ .buffer = &map_buf },
            .out = .{ .buffer = &one_buf },
        }, timeout));
        try vk.orExit(vk.download(cmd, one_buf, 0, staging, std.mem.sliceAsBytes(one), timeout));
        const slice = batched[r * repeat * n ..][0 .. repeat * n];
        if (!std.mem.eql(u16, slice, one)) return error.VulkanNvfp4BatchInvarianceMismatch;
    }
}
