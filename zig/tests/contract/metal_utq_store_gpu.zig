//! Live Apple Silicon GPU test of `StoreFor(mtl).loadPlan`: zero-copy, buffered, misaligned copy, and 4-expert MoE.

const std = @import("std");
const mtl = @import("metal");
const utq = @import("core").utq;
const utq_metal = @import("utq_metal");

const fixture_dir = "zig/tests/fixtures/utq_v1/positive";

fn sha256Hex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

fn verifyWeightOnGpu(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: utq_metal.proj.PipelinesFor(mtl),
    st: *const utq_metal.store.StoreFor(mtl),
    w: utq_metal.store.StoreFor(mtl).Weight,
    expert_idx: usize,
    raw_tw_bytes: []const u8,
    raw_sc_bytes: []const u8,
    raw_sg_bytes: []const u8,
) !void {
    const k_pad = w.n_cb * utq.format.tile_cols;
    const pair = try w.expertPair(expert_idx);
    const wref = try w.expertWords(expert_idx);
    const sref = try w.expertScales(expert_idx);
    const gref = try w.expertSigns(expert_idx);
    try std.testing.expectEqual(@as(usize, 0), wref.off & 3);
    try std.testing.expectEqual(@as(usize, 0), sref.off & 3);
    try std.testing.expectEqual(@as(usize, 0), gref.off & 3);

    const x_buf = try device.buffer(w.eff_k * 4, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const xr_buf = try device.buffer(k_pad * 2, mtl.ResourceOptions.shared);
    defer xr_buf.deinit();
    const y_buf = try device.buffer(w.eff_n * 4, mtl.ResourceOptions.shared);
    defer y_buf.deinit();

    const x_host = x_buf.slice(f32, w.eff_k);
    for (x_host, 0..) |*v, i| v.* = utq.oracle.bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((i + expert_idx * 3) % 17)) - 8)) * 0.125);

    const rot_args = try utq_metal.proj.makeRotArgs(w.eff_k, k_pad, 1);
    const proj_args = try utq_metal.proj.makeProjArgs(w.n_rt, w.n_cb, w.eff_n, 1, pair.bpw_x2, pair.codebook);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    pipes.encodeRotate(enc, .{ .buf = x_buf, .off = 0 }, .{ .buf = gref.buf, .off = gref.off }, .{ .buf = xr_buf, .off = 0 }, rot_args);
    enc.barrier();
    pipes.encodeProject(enc, .{ .buf = wref.buf, .off = wref.off }, .{ .buf = sref.buf, .off = sref.off }, .{ .buf = xr_buf, .off = 0 }, .{ .buf = st.lutRef().buf, .off = st.lutRef().off }, .{ .buf = y_buf, .off = 0 }, proj_args);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |_| return error.MetalCommandFailed;

    // Compare GPU output against oracle run on independently read file slices (never read back from store buffers).
    const xr_ref = try gpa.alloc(f32, k_pad);
    defer gpa.free(xr_ref);
    const y_ref = try gpa.alloc(f32, w.eff_n);
    defer gpa.free(y_ref);
    try utq.oracle.rotateInputBf16(x_host, raw_sg_bytes, w.eff_k, k_pad, xr_ref);
    try utq.oracle.projectTrellisF32Ordered(raw_tw_bytes, raw_sc_bytes, xr_ref, w.n_rt, w.n_cb, w.eff_n, pair.bpw_x2, pair.codebook, .strided, y_ref);

    for (y_buf.slice(f32, w.eff_n), y_ref) |got, ref| {
        try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(got)));
    }
}

test "utq metal store gpu: zero-copy, buffered unaligned, 2-byte misaligned copy, and 4-expert MoE match 0-ULP" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const pipes = try utq_metal.proj.PipelinesFor(mtl).load(device);
    defer pipes.deinit();

    // 1. Zero-copy 16 KiB aligned 4-expert MoE fixture (`edge_moe_e4`).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_dir ++ "/edge_moe_e4.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(bytes);
        const sha = sha256Hex(bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "moe.safetensors", .data = bytes });
        const prov = "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
        const cfg = try std.fmt.allocPrint(
            gpa,
            "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"overlay\",{s}\"shard_sha256\":{{\"moe.safetensors\":\"{s}\"}},\"tensors\":{{\"model.layers.0.mlp.experts.gate_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"moe.safetensors\"}},\"model.layers.0.mlp.experts.up_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"moe.safetensors\",\"signs_alias\":\"model.layers.0.mlp.experts.gate_proj.signs\"}},\"model.layers.0.mlp.experts.down_proj\":{{\"kind\":\"moe\",\"bpw_x2\":5,\"codebook_id\":0,\"shape\":[4,32,128],\"shard\":\"moe.safetensors\"}}}}}}",
            .{ prov, sha },
        );
        defer gpa.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);

        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        var st = try utq_metal.store.StoreFor(mtl).init(gpa, device);
        defer st.deinit();
        try st.loadPlan(io, device, dir, &cp);
        try std.testing.expectEqual(@as(usize, 1), st.zero_copy_shards);

        var sinfo = try utq.shard.validateFile(gpa, io, fixture_dir ++ "/edge_moe_e4.safetensors", .{ .strict_utq = true });
        defer sinfo.deinit();
        const raw_pay = bytes[@intCast(sinfo.data_start)..];
        const roles = [_]struct { canon: []const u8, full: []const u8 }{
            .{ .canon = "layers.0.mlp.experts.gate_proj", .full = "model.layers.0.mlp.experts.gate_proj" },
            .{ .canon = "layers.0.mlp.experts.up_proj", .full = "model.layers.0.mlp.experts.up_proj" },
            .{ .canon = "layers.0.mlp.experts.down_proj", .full = "model.layers.0.mlp.experts.down_proj" },
        };
        for (roles) |role| {
            const w = st.get(role.canon).?;
            const tt = sinfo.trellis_tensors.get(role.full).?;
            const nw = utq.format.tileWords(tt.bpw_x2);
            const tw_per_e = tt.n_rt * tt.n_cb * nw * 4;
            const sc_per_e = tt.n_rt * utq.format.tile_rows * 4;
            const sg_per_e = ((tt.n_cb * utq.format.tile_cols) >> 5) * 4;
            const tw_all = raw_pay[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)];
            const sc_all = raw_pay[@intCast(tt.scales.begin)..@intCast(tt.scales.end)];
            const sg_all = raw_pay[@intCast(tt.signs.begin)..@intCast(tt.signs.end)];
            try std.testing.expectEqual(@as(usize, 4), w.experts);
            for (0..4) |e| {
                const sg_e = if (tt.signs_per_expert) sg_all[e * sg_per_e ..][0..sg_per_e] else sg_all[0..sg_per_e];
                try verifyWeightOnGpu(gpa, device, queue, pipes, &st, w, e, tw_all[e * tw_per_e ..][0..tw_per_e], sc_all[e * sc_per_e ..][0..sc_per_e], sg_e);
            }
        }
    }

    // 2. Buffered fallback on unaligned data_start (`edge_unaligned_reader`).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_dir ++ "/edge_unaligned_reader.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(bytes);
        var sinfo = try utq.shard.validateFile(gpa, io, fixture_dir ++ "/edge_unaligned_reader.safetensors", .{ .strict_utq = true });
        defer sinfo.deinit();
        var tit = sinfo.trellis_tensors.iterator();
        const tt = tit.next().?.value_ptr.*;
        const sha = sha256Hex(bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = "unaligned.safetensors", .data = bytes });
        const prov = "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
        const cfg = try std.fmt.allocPrint(
            gpa,
            "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"overlay\",{s}\"shard_sha256\":{{\"unaligned.safetensors\":\"{s}\"}},\"tensors\":{{\"{s}\":{{\"kind\":\"dense\",\"bpw_x2\":{d},\"codebook_id\":{d},\"shape\":[{d},{d}],\"shard\":\"unaligned.safetensors\"}}}}}}",
            .{ prov, sha, tt.prefix, tt.bpw_x2, @backingInt(tt.codebook.?), tt.n_rt * 32, tt.n_cb * 8 },
        );
        defer gpa.free(cfg);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);

        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        var st = try utq_metal.store.StoreFor(mtl).init(gpa, device);
        defer st.deinit();
        try st.loadPlan(io, device, dir, &cp);
        try std.testing.expectEqual(@as(usize, 1), st.buffered_shards);
        const raw_pay = bytes[@intCast(sinfo.data_start)..];
        try verifyWeightOnGpu(
            gpa,
            device,
            queue,
            pipes,
            &st,
            st.get(tt.prefix).?,
            0,
            raw_pay[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)],
            raw_pay[@intCast(tt.scales.begin)..@intCast(tt.scales.end)],
            raw_pay[@intCast(tt.signs.begin)..@intCast(tt.signs.end)],
        );
    }

    // 3. 2-byte U8 prefix creating misaligned tensor offsets (offset % 4 == 2) -> copy-aligned, 0-ULP GPU match.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const src = try std.Io.Dir.cwd().readFileAlloc(io, fixture_dir ++ "/pair_cb0_r03.safetensors", gpa, .limited(16 << 20));
        defer gpa.free(src);
        var sinfo = try utq.shard.validateFile(gpa, io, fixture_dir ++ "/pair_cb0_r03.safetensors", .{ .strict_utq = true });
        defer sinfo.deinit();
        var tit = sinfo.trellis_tensors.iterator();
        const tt = tit.next().?.value_ptr.*;
        const payload = src[@intCast(sinfo.data_start)..];
        const w_src = payload[@intCast(tt.trellis.begin)..@intCast(tt.trellis.end)];
        const s_src = payload[@intCast(tt.scales.begin)..@intCast(tt.scales.end)];
        const g_src = payload[@intCast(tt.signs.begin)..@intCast(tt.signs.end)];

        var raw_pay = try gpa.alloc(u8, 2 + w_src.len + s_src.len + g_src.len);
        defer gpa.free(raw_pay);
        raw_pay[0] = 0xAB;
        raw_pay[1] = 0xCD;
        @memcpy(raw_pay[2..][0..w_src.len], w_src);
        @memcpy(raw_pay[2 + w_src.len ..][0..s_src.len], s_src);
        @memcpy(raw_pay[2 + w_src.len + s_src.len ..][0..g_src.len], g_src);
        try tmp.dir.writeFile(io, .{ .sub_path = "mis.safetensors", .data = raw_pay });
        const spath = try tmp.dir.realPathFileAlloc(io, "mis.safetensors", gpa);
        defer gpa.free(spath);
        const spath_z = try gpa.allocSentinel(u8, spath.len, 0);
        defer gpa.free(spath_z);
        @memcpy(spath_z, spath);

        const entry: utq.plan.TrellisEntry = .{
            .prefix = tt.prefix,
            .shard_rel = "mis.safetensors",
            .data_start = 0,
            .aligned_16kb = false,
            .kind = .dense,
            .rate = .{ .uniform = .{ .bpw_x2 = tt.bpw_x2, .codebook = tt.codebook.? } },
            .is_moe = false,
            .experts = 1,
            .n_rt = tt.n_rt,
            .n_cb = tt.n_cb,
            .orig_n = tt.n_rt * 32,
            .orig_k = tt.n_cb * 8,
            .words_off = 2,
            .words_bytes = w_src.len,
            .scales_off = 2 + w_src.len,
            .scales_bytes = s_src.len,
            .signs_off = 2 + w_src.len + s_src.len,
            .signs_bytes = g_src.len,
            .signs_name = tt.signs_name,
            .signs_alias = null,
            .signs_per_expert = false,
            .tied_weights = null,
        };
        var st = try utq_metal.store.StoreFor(mtl).init(gpa, device);
        defer st.deinit();
        try st.mountShardEntries(io, device, spath_z, &.{entry});
        try std.testing.expectEqual(@as(usize, 1), st.aligned_copy_shards);
        try verifyWeightOnGpu(gpa, device, queue, pipes, &st, st.get(tt.prefix).?, 0, w_src, s_src, g_src);
    }
}
