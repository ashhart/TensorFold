//! Chunked upload helpers, sensitivity loader, and DispatchArgs for CUDA SiOQ-DynaMoE.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const sioq = core.sioq_v098_types;
const dk = @import("dsv41_kernels");
const types = @import("sioq_dynamoe_cuda_types.zig");
const cfg = @import("sioq_dynamoe_cuda_cfg.zig");
const c_io = types.c_io;
const linux_fadv = types.linux_fadv;
const O_RDONLY = types.O_RDONLY;
const STREAM_CHUNK = types.STREAM_CHUNK;
const LayerCold = types.LayerCold;
const DescEntry = types.DescEntry;
const CompactedProjPlan = cfg.CompactedProjPlan;
const CptExpertMeta = dk.release.sioq.CptExpertMeta;
const quiet = builtin.is_test;

pub fn uploadCompactedProj(
    drv: *const cuda.Driver,
    fd: c_int,
    desc: *const DescEntry,
    ep_lo: u32,
    plan: *const CompactedProjPlan,
    dst_data: u64,
    dst_scale: u64,
    dst_meta: u64,
    stage: []u8,
) !void {
    const ep_len = plan.meta.len;
    if (plan.data_bytes > 0) {
        if (plan.contiguous_data) {
            const disk_base: u64 = if (desc.mixed_entries) |me|
                desc.data_off + me[0].data_rel_off
            else
                desc.data_off + @as(u64, ep_lo) * desc.per_expert_data;
            try uploadSliceFromFd(drv, fd, disk_base, dst_data, plan.data_bytes, stage);
        } else {
            var i: usize = 0;
            while (i < ep_len) {
                if (plan.meta[i].data_off == CPT_EXPERT_ELIDED_OFF) {
                    i += 1;
                    continue;
                }
                const run_disk_start: u64 = if (desc.mixed_entries) |me|
                    desc.data_off + me[i].data_rel_off
                else
                    desc.data_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_data;
                const run_gpu_start: u64 = plan.meta[i].data_off;
                var run_len: u64 = if (desc.mixed_entries) |me| me[i].data_bytes else desc.per_expert_data;
                i += 1;
                while (i < ep_len and plan.meta[i].data_off != CPT_EXPERT_ELIDED_OFF) {
                    const next_disk: u64 = if (desc.mixed_entries) |me|
                        desc.data_off + me[i].data_rel_off
                    else
                        desc.data_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_data;
                    const next_gpu: u64 = plan.meta[i].data_off;
                    if (next_disk != run_disk_start + run_len or next_gpu != run_gpu_start + run_len) break;
                    run_len += if (desc.mixed_entries) |me| me[i].data_bytes else desc.per_expert_data;
                    i += 1;
                }
                try uploadSliceFromFd(drv, fd, run_disk_start, dst_data + run_gpu_start, run_len, stage);
            }
        }
    }
    if (plan.scale_bytes > 0) {
        if (plan.contiguous_scale) {
            const disk_base: u64 = if (desc.mixed_entries) |me|
                desc.scale_off + me[0].scale_rel_off
            else
                desc.scale_off + @as(u64, ep_lo) * desc.per_expert_scale;
            try uploadSliceFromFd(drv, fd, disk_base, dst_scale, plan.scale_bytes, stage);
        } else {
            var i: usize = 0;
            while (i < ep_len) {
                if (plan.meta[i].data_off == CPT_EXPERT_ELIDED_OFF) {
                    i += 1;
                    continue;
                }
                const run_disk_start: u64 = if (desc.mixed_entries) |me|
                    desc.scale_off + me[i].scale_rel_off
                else
                    desc.scale_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_scale;
                const run_gpu_start: u64 = plan.meta[i].scale_off;
                var run_len: u64 = if (desc.mixed_entries) |me| me[i].scale_bytes else desc.per_expert_scale;
                i += 1;
                while (i < ep_len and plan.meta[i].data_off != CPT_EXPERT_ELIDED_OFF) {
                    const next_disk: u64 = if (desc.mixed_entries) |me|
                        desc.scale_off + me[i].scale_rel_off
                    else
                        desc.scale_off + @as(u64, ep_lo + @as(u32, @intCast(i))) * desc.per_expert_scale;
                    const next_gpu: u64 = plan.meta[i].scale_off;
                    if (next_disk != run_disk_start + run_len or next_gpu != run_gpu_start + run_len) break;
                    run_len += if (desc.mixed_entries) |me| me[i].scale_bytes else desc.per_expert_scale;
                    i += 1;
                }
                try uploadSliceFromFd(drv, fd, run_disk_start, dst_scale + run_gpu_start, run_len, stage);
            }
        }
    }
    const meta_bytes = std.mem.sliceAsBytes(plan.meta);
    try drv.check(drv.api.cuMemcpyHtoD_v2(dst_meta, meta_bytes.ptr, meta_bytes.len), "sioq cold meta cuMemcpyHtoD");
}

pub fn loadSensitivityArrays(
    gpa: std.mem.Allocator,
    dir: []const u8,
    num_layers: u32,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    layer_psi: *[MAX_LAYERS]f32,
    sens_score: []f32,
) bool {
    const sp = std.fmt.allocPrintSentinel(gpa, "{s}/sensitivity.siqsens", .{dir}, 0) catch return false;
    defer gpa.free(sp);
    const fd = c_io.open(sp, O_RDONLY);
    if (fd < 0) {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: sensitivity.siqsens missing in {s}; falling back to uniform 1.0 sensitivity (Turn-1 hot-hit share will be suboptimal)", .{dir});
        return false;
    }
    defer _ = c_io.close(fd);
    var hdr_buf: [64]u8 = undefined;
    preadExact(fd, &hdr_buf, 0) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading sensitivity.siqsens header in {s}; falling back to uniform 1.0", .{dir});
        return false;
    };
    const hdr = validateSensHeader(&hdr_buf) catch |e| {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: invalid sensitivity.siqsens ({t}) in {s}; falling back to uniform 1.0", .{ e, dir });
        return false;
    };
    if (hdr.num_model_layers != num_layers or hdr.num_experts != num_experts) {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: sensitivity.siqsens shape mismatch ({d}x{d} vs {d}x{d}); falling back to uniform 1.0", .{ hdr.num_model_layers, hdr.num_experts, num_layers, num_experts });
        return false;
    }
    var psi_tmp: [MAX_LAYERS]f32 = @splat(1.0);
    preadExact(fd, std.mem.sliceAsBytes(psi_tmp[0..num_layers]), hdr.data_offset) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading layer_psi from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return false;
    };
    const full_n = @as(usize, num_layers) * num_experts;
    const tmp = gpa.alloc(f32, full_n) catch return false;
    defer gpa.free(tmp);
    const exp_off: u64 = hdr.data_offset + @as(u64, num_layers) * @sizeOf(f32);
    preadExact(fd, std.mem.sliceAsBytes(tmp), exp_off) catch {
        if (!quiet) std.log.warn("dsv41 cuda sioq-dynamoe: failed reading expert_sens from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return false;
    };
    for (0..num_layers) |li| {
        layer_psi[li] = if (std.math.isFinite(psi_tmp[li]) and psi_tmp[li] > 0.0) psi_tmp[li] else 1.0;
        const src_row = tmp[li * num_experts + ep_lo ..][0..ep_len];
        const dst_row = sens_score[li * ep_len ..][0..ep_len];
        @memcpy(dst_row, src_row);
    }
    linux_fadv.drop(fd, 0, 0);
    return true;
}

pub const PreElidePlan = struct {
    hot_gib_decided: bool = false,
    active: bool = false,
    avail_gib_at_boot: ?u64 = null,
    chosen_hot_gib: u64 = 0,
    layout: lru.SlabLayout = .{},
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),
    sens_score: []f32 = &.{},
    picks: []lru.PrewarmPick = &.{},
    elided_w2_mask: []bool = &.{},

    pub fn deinit(p: *PreElidePlan, gpa: std.mem.Allocator) void {
        if (p.sens_score.len > 0) gpa.free(p.sens_score);
        if (p.picks.len > 0) gpa.free(p.picks);
        if (p.elided_w2_mask.len > 0) gpa.free(p.elided_w2_mask);
        p.* = .{};
    }
};

pub fn uploadSliceFromFd(d: *const cuda.Driver, fd: c_int, file_off: u64, dst_ptr: u64, total_bytes: u64, stage: []u8) !void {
    var done: u64 = 0;
    while (done < total_bytes) {
        const chunk: usize = @intCast(@min(total_bytes - done, stage.len));
        try preadExact(fd, stage[0..chunk], file_off + done);
        try d.check(d.api.cuMemcpyHtoD_v2(dst_ptr + done, stage.ptr, chunk), "sioq cold cuMemcpyHtoD");
        linux_fadv.drop(fd, file_off + done, chunk);
        done += chunk;
    }
}

pub const DispatchArgs = struct {
    layer: u32,
    n_rows: u32,
    x_bf16: u64,
    xq_codes: u64,
    xq_scales: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hq_codes: u64,
    hq_scales: u64,
    act_cold: u64,
    part_bf16: u64,
};
