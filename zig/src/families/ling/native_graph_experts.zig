//! EXL3 pair-repacked and BF16 routed MoE expert loaders for Ling native graphs.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const kernels = @import("native_kernels.zig");
const graph_io = @import("native_graph_io.zig");

const Config = config.Config;
const Reader = graph_io.Reader;
const align16 = graph_io.align16;
const allocBuf = graph_io.allocBuf;
const opts = graph_io.opts;

pub const Exl3Experts = struct {
    slab: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    nax_cb: u8,
};

pub const Bf16Experts = struct {
    slab: mtl.Buffer,
    desc: mtl.Buffer,
};

const RepackJob = struct {
    t_bytes: []const u8,
    su_bytes: []const u8,
    sv_bytes: []const u8,
    toff: usize,
    uoff: usize,
    voff: usize,
    k_tiles: usize,
    n_tiles: usize,
    tile_b: usize,
    pair_repack: bool,
};

fn repackWorker(slab_mem: [*]u8, jobs: []const RepackJob) void {
    for (jobs) |job| {
        if (job.pair_repack) {
            const pair_b = job.tile_b * 2;
            const n_pairs = job.n_tiles / 2;
            const src_ks = job.n_tiles * job.tile_b;
            const dst_ns = job.k_tiles * pair_b;
            for (0..job.k_tiles) |kt| {
                const src_row = kt * src_ks;
                for (0..n_pairs) |np| {
                    @memcpy(slab_mem[job.toff + np * dst_ns + kt * pair_b ..][0..pair_b], job.t_bytes[src_row + np * pair_b ..][0..pair_b]);
                }
            }
        } else {
            @memcpy(slab_mem[job.toff..][0..job.t_bytes.len], job.t_bytes);
        }
        @memcpy(slab_mem[job.uoff..][0..job.su_bytes.len], job.su_bytes);
        @memcpy(slab_mem[job.voff..][0..job.sv_bytes.len], job.sv_bytes);
    }
}

pub fn loadExl3Layer(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    r: *Reader,
    c: *const Config,
    layer: usize,
) !Exl3Experts {
    const dg = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
    defer gpa.free(dg);
    const du = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
    defer gpa.free(du);
    const dd = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
    defer gpa.free(dd);
    const jobs = try gpa.alloc(RepackJob, c.experts * 3);
    defer gpa.free(jobs);

    // Pass 1: measure slab size, record repack jobs, and populate relative descriptors.
    var off: usize = 0;
    var nax_cb: u8 = 0;
    var nax_ok = c.experts <= 512;
    var stem_buf: [192]u8 = undefined;
    var key_buf: [224]u8 = undefined;
    var job_i: usize = 0;

    for (0..c.experts) |e| {
        const targets = [_]struct { name: []const u8, k: usize, n: usize, dst: *kernels.Exl3ExpertDesc }{
            .{ .name = "gate_proj", .k = c.hidden, .n = c.moe_inter, .dst = &dg[e] },
            .{ .name = "up_proj", .k = c.hidden, .n = c.moe_inter, .dst = &du[e] },
            .{ .name = "down_proj", .k = c.moe_inter, .n = c.hidden, .dst = &dd[e] },
        };
        for (targets) |sp| {
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, sp.name });
            const t_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{stem}));
            if (t_sl.entry.dtype != .i16 or t_sl.entry.rank != 3 or t_sl.entry.shape[0] != sp.k / 16 or t_sl.entry.shape[1] != sp.n / 16 or t_sl.entry.shape[2] == 0 or t_sl.entry.shape[2] % 8 != 0)
                return error.BadExl3Trellis;
            const halves: u32 = @intCast(t_sl.entry.shape[2] / 8);
            const tile_b: usize = t_sl.entry.shape[2] * 2;
            const k_tiles: usize = sp.k / 16;
            const n_tiles: usize = sp.n / 16;
            const pair_repack = (n_tiles & 1) == 0;
            const toff = off;
            off = align16(toff + t_sl.bytes.len);

            const su_h = try std.fmt.bufPrint(&key_buf, "{s}.suh", .{stem});
            const su_is_signs = !r.contains(su_h);
            const su_sl = if (!su_is_signs) try r.get(su_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.su", .{stem}));
            const uoff = off;
            off = align16(uoff + su_sl.bytes.len);

            const sv_h = try std.fmt.bufPrint(&key_buf, "{s}.svh", .{stem});
            const sv_is_signs = !r.contains(sv_h);
            const sv_sl = if (!sv_is_signs) try r.get(sv_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.sv", .{stem}));
            const voff = off;
            off = align16(voff + sv_sl.bytes.len);

            const cb: u32 = if (r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mul1", .{stem})))
                2
            else if (r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mcg", .{stem})))
                1
            else
                0;
            const cb_slot: u8 = if (pair_repack and halves == 8 and (cb == 1 or cb == 2))
                @intCast(cb)
            else if (pair_repack and halves == 16 and cb == 2)
                3
            else if (pair_repack and halves == 10 and cb == 2)
                4
            else if (pair_repack and halves == 6 and cb == 2)
                5
            else if (pair_repack and halves == 6 and cb == 1)
                6
            else
                0;
            if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;

            jobs[job_i] = .{
                .t_bytes = t_sl.bytes,
                .su_bytes = su_sl.bytes,
                .sv_bytes = sv_sl.bytes,
                .toff = toff,
                .uoff = uoff,
                .voff = voff,
                .k_tiles = k_tiles,
                .n_tiles = n_tiles,
                .tile_b = tile_b,
                .pair_repack = pair_repack,
            };
            job_i += 1;

            sp.dst.* = .{
                .trellis = toff,
                .su = uoff,
                .sv = voff,
                .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else @as(u64, n_tiles * tile_b),
                .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else @as(u64, tile_b),
                .halves = halves,
                .codebook = cb,
                .su_signs = @intFromBool(su_is_signs),
                .sv_signs = @intFromBool(sv_is_signs),
                .reserved = @intFromBool(pair_repack),
            };
        }
    }

    // Allocate slab directly in unified Metal buffer and fix up GPU base addresses.
    const slab = try allocBuf(owned, gpa, device, align16(off));
    const slab_mem = slab.contents();
    const base_addr = slab.gpuAddress();
    for (0..c.experts) |e| {
        inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
            d.trellis += base_addr;
            d.su += base_addr;
            d.sv += base_addr;
        }
    }

    // Pass 2: parallel pair-repack across up to 8 CPU threads.
    const n_threads: usize = @min(@as(usize, 8), @max(@as(usize, 1), jobs.len / 48));
    if (n_threads <= 1) {
        repackWorker(slab_mem, jobs);
    } else {
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        const chunk = (jobs.len + n_threads - 1) / n_threads;
        for (0..n_threads) |ti| {
            const s0 = ti * chunk;
            if (s0 >= jobs.len) break;
            const s1 = @min(jobs.len, s0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, repackWorker, .{ slab_mem, jobs[s0..s1] });
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
    }

    const desc_bytes = @as(usize, c.experts) * @sizeOf(kernels.Exl3ExpertDesc);
    const gb = try allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(gb.contents()[0..desc_bytes], std.mem.sliceAsBytes(dg));
    const ub = try allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(ub.contents()[0..desc_bytes], std.mem.sliceAsBytes(du));
    const db = try allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(db.contents()[0..desc_bytes], std.mem.sliceAsBytes(dd));

    return .{ .slab = slab, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 };
}

pub fn loadBf16Layer(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    c: *const Config,
    layer: usize,
) !Bf16Experts {
    const gu_bytes = @as(usize, c.moe_inter) * c.hidden * 2;
    const dn_bytes = @as(usize, c.hidden) * c.moe_inter * 2;
    const per_expert = align16(gu_bytes) * 2 + align16(dn_bytes);
    const slab = try allocBuf(owned, gpa, device, per_expert * c.experts);
    const desc_buf = try allocBuf(owned, gpa, device, @as(usize, c.experts) * @sizeOf(kernels.Bf16ExpertDesc));
    const descs = desc_buf.slice(kernels.Bf16ExpertDesc, c.experts);
    const base = slab.gpuAddress();
    const mem = slab.contents();
    var stem_buf: [192]u8 = undefined;
    var key_buf: [224]u8 = undefined;

    for (0..c.experts) |e| {
        const e_off = e * per_expert;
        const g_off = e_off;
        const u_off = g_off + align16(gu_bytes);
        const d_off = u_off + align16(gu_bytes);
        descs[e] = .{ .gate = base + g_off, .up = base + u_off, .down = base + d_off };

        const parts = [_]struct { name: []const u8, off: usize, N: u32, K: u32 }{
            .{ .name = "gate_proj", .off = g_off, .N = c.moe_inter, .K = c.hidden },
            .{ .name = "up_proj", .off = u_off, .N = c.moe_inter, .K = c.hidden },
            .{ .name = "down_proj", .off = d_off, .N = c.hidden, .K = c.moe_inter },
        };
        for (parts) |p| {
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, p.name });
            const sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{stem}));
            const bytes = @as(usize, p.N) * p.K * 2;
            if (sl.entry.dtype == .bf16) {
                @memcpy(mem[p.off..][0..bytes], sl.bytes);
            } else if (sl.entry.dtype == .f8_e4m3) {
                const ssl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight_scale_inv", .{stem}));
                const w_gpu = try device.buffer(sl.bytes.len, opts);
                defer w_gpu.deinit();
                @memcpy(w_gpu.contents()[0..sl.bytes.len], sl.bytes);
                const s_gpu = try device.buffer(ssl.bytes.len, opts);
                defer s_gpu.deinit();
                @memcpy(s_gpu.contents()[0..ssl.bytes.len], ssl.bytes);
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                k.fp8Dequant(enc, .{ .buf = w_gpu }, .{ .buf = s_gpu }, .{ .buf = slab, .off = p.off }, p.N, p.K);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GpuFailed;
            } else return error.UnsupportedDType;
        }
    }
    return .{ .slab = slab, .desc = desc_buf };
}
