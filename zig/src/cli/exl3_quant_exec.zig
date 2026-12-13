//! Execution helpers for `tensorfold exl3 quant`: single-linear, PreparedHessian reuse, and batched MoE.
const std = @import("std");
const Allocator = std.mem.Allocator;
const core = @import("core");
const st = core.safetensors;
const cli = @import("exl3_quant.zig");

/// Builds engine quantization options from CLI flags and a deterministic per-layer seed.
pub fn makeEngineOpts(comptime eq: type, o: cli.Options, halves: u16, seed_xor: u64) eq.params.Options {
    return .{
        .width = .{ .halves = halves },
        .codebook = o.codebook,
        .seed = o.seed ^ seed_xor,
        .out_scales = o.out_scales,
        .refit_svh = o.refit_svh,
        .damp = o.damp,
        .workspace_mib = o.workspace_mib,
        .fast_sram = o.fast_sram,
        .refine_pass = o.refine_pass,
        .suh_alpha = o.suh_alpha,
        .per_group_g = o.per_group_g,
        .intra_tile_weights = o.intra_tile_weights,
        .block_actorder = o.block_actorder,
    };
}

/// Quantizes one linear projection and writes its EXL3 tensors to `writer`.
pub fn emitOneLinear(
    comptime eq: type,
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    quantizer: *eq.Quantizer,
    writer: *eq.safetensors_writer.ShardWriter,
    prefix: []const u8,
    w_kn: []const f32,
    k_orig: usize,
    n_orig: usize,
    halves: u16,
    bias_f16: ?[]const f16,
    hess_dir: ?[]const u8,
    o: cli.Options,
    q_count: *usize,
    snr_sum: *f64,
) !void {
    const h_opt: ?[]f64 = if (hess_dir) |hd| try cli.loadHessianOptional(a, io, hd, prefix, k_orig) else null;
    defer if (h_opt) |h| a.free(h);
    var layer = try quantizer.quantizeLayer(a, w_kn, k_orig, n_orig, h_opt, makeEngineOpts(eq, o, halves, @as(u64, q_count.*)));
    defer layer.deinit(a);
    try writeAndLog(out, writer, prefix, &layer, bias_f16, k_orig, n_orig, halves, q_count, snr_sum);
}

fn writeAndLog(
    out: *std.Io.Writer,
    writer: anytype,
    prefix: []const u8,
    layer: anytype,
    bias_f16: ?[]const f16,
    k_orig: usize,
    n_orig: usize,
    halves: u16,
    q_count: *usize,
    snr_sum: *f64,
) !void {
    try writer.addQuantizedLayer(prefix, layer, bias_f16);
    q_count.* += 1;
    snr_sum.* += layer.stats.snr_db;
    const mode_tag: []const u8 = if (layer.stats.data_free) "data-free" else "ldlq";
    const bpw: f64 = @as(f64, @floatFromInt(halves)) * 0.5;
    try out.print("  [{d}] {s} ({d}x{d}, {d:.1}bpw) snr={d:.2} dB ({s})\n", .{ q_count.*, prefix, k_orig, n_orig, bpw, layer.stats.snr_db, mode_tag });
    try out.flush();
}

/// Quantizes a rank-3 stacked MoE expert tensor, reusing PreparedHessian across shared-input gate/up experts.
pub fn quantizeStackedExperts(
    comptime eq: type,
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    quantizer: *eq.Quantizer,
    writer: *eq.safetensors_writer.ShardWriter,
    info: cli.StackedExpertInfo,
    t: st.Tensor,
    exp_halves: u16,
    hess_dir: ?[]const u8,
    o: cli.Options,
    q_count: *usize,
    snr_sum: *f64,
) !void {
    const num_experts = if (o.max_experts) |m| @min(t.shape[0], m) else t.shape[0];
    if (info.split_gate_up) {
        const k_orig = t.shape[2];
        const inter = t.shape[1] / 2;
        const shared_h: ?[]f64 = if (hess_dir) |hd| blk: {
            const p0 = try std.fmt.allocPrint(a, "{s}.gate_up_proj", .{info.base});
            defer a.free(p0);
            if (try cli.loadHessianOptional(a, io, hd, p0, k_orig)) |h| break :blk h;
            const p1 = try std.fmt.allocPrint(a, "{s}.0.gate_proj", .{info.base});
            defer a.free(p1);
            break :blk try cli.loadHessianOptional(a, io, hd, p1, k_orig);
        } else null;
        defer if (shared_h) |h| a.free(h);

        if (shared_h != null or o.batch_experts > 1) {
            const ref_w = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, 0, inter, k_orig);
            defer a.free(ref_w);
            const base_opts = makeEngineOpts(eq, o, exp_halves, @as(u64, q_count.*));
            var prep = try eq.metal_prepared.prepareHessian(quantizer, a, shared_h, null, k_orig, ref_w, inter, base_opts);
            defer prep.deinit(a);

            const total_projs = num_experts * 2;
            const bsize = @max(@as(usize, 1), o.batch_experts);
            var p0: usize = 0;
            while (p0 < total_projs) : (p0 += bsize) {
                const cnt = @min(bsize, total_projs - p0);
                const w_owned = try a.alloc([]f32, cnt);
                defer {
                    for (w_owned) |w| a.free(w);
                    a.free(w_owned);
                }
                const w_views = try a.alloc([]const f32, cnt);
                defer a.free(w_views);
                for (0..cnt) |j| {
                    const idx = p0 + j;
                    const e = idx / 2;
                    const part = idx & 1;
                    w_owned[j] = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, (e * t.shape[1] + part * inter) * k_orig, inter, k_orig);
                    w_views[j] = w_owned[j];
                }
                const layers = try eq.metal_batch.quantizeBatchWithPrepared(quantizer, a, &prep, w_views, inter, makeEngineOpts(eq, o, exp_halves, @as(u64, q_count.*)), null);
                defer {
                    for (layers) |*l| l.deinit(a);
                    a.free(layers);
                }
                for (layers, 0..) |*layer, j| {
                    const idx = p0 + j;
                    const sub: []const u8 = if ((idx & 1) == 0) "gate_proj" else "up_proj";
                    const pfx = try std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, idx / 2, sub });
                    defer a.free(pfx);
                    try writeAndLog(out, writer, pfx, layer, null, k_orig, inter, exp_halves, q_count, snr_sum);
                }
            }
            return;
        }
    }

    if (o.batch_experts > 1 and !info.split_gate_up) {
        const k_orig = if (info.transpose_nk) t.shape[2] else t.shape[1];
        const n_orig = if (info.transpose_nk) t.shape[1] else t.shape[2];
        var e0: usize = 0;
        while (e0 < num_experts) : (e0 += o.batch_experts) {
            const cnt = @min(o.batch_experts, num_experts - e0);
            const w_owned = try a.alloc([]f32, cnt);
            const w_views = try a.alloc([]const f32, cnt);
            const h_owned = try a.alloc(?[]f32, cnt);
            @memset(h_owned, null);
            defer {
                for (w_owned) |w| a.free(w);
                a.free(w_owned);
                a.free(w_views);
                for (h_owned) |ho| if (ho) |h| a.free(h);
                a.free(h_owned);
            }
            var all_h = hess_dir != null;
            for (0..cnt) |j| {
                const e = e0 + j;
                w_owned[j] = if (info.transpose_nk)
                    try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, e * n_orig * k_orig, n_orig, k_orig)
                else
                    try cli.loadSliceDirectF32(a, t.dtype, t.bytes, e * k_orig * n_orig, k_orig * n_orig);
                w_views[j] = w_owned[j];
                if (hess_dir) |hd| {
                    const pfx = if (info.proj.len > 0) try std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, e, info.proj }) else try std.fmt.allocPrint(a, "{s}.{d}", .{ info.base, e });
                    defer a.free(pfx);
                    if (try cli.loadHessianOptional(a, io, hd, pfx, k_orig)) |h64| {
                        defer a.free(h64);
                        const h32 = try a.alloc(f32, h64.len);
                        for (h32, h64) |*d, v| d.* = @floatCast(v);
                        h_owned[j] = h32;
                    } else all_h = false;
                }
            }
            var h_views_owned: ?[][]const f32 = null;
            defer if (h_views_owned) |hv| a.free(hv);
            if (all_h) {
                const hv = try a.alloc([]const f32, cnt);
                for (0..cnt) |j| hv[j] = h_owned[j].?;
                h_views_owned = hv;
            }
            const layers = try eq.metal_batch.quantizeBatchWithHessians(quantizer, a, w_views, h_views_owned, k_orig, n_orig, makeEngineOpts(eq, o, exp_halves, @as(u64, q_count.*)), null);
            defer {
                for (layers) |*l| l.deinit(a);
                a.free(layers);
            }
            for (layers, 0..) |*layer, j| {
                const e = e0 + j;
                const pfx = if (info.proj.len > 0) try std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, e, info.proj }) else try std.fmt.allocPrint(a, "{s}.{d}", .{ info.base, e });
                defer a.free(pfx);
                try writeAndLog(out, writer, pfx, layer, null, k_orig, n_orig, exp_halves, q_count, snr_sum);
            }
        }
        return;
    }

    for (0..num_experts) |e| {
        if (!info.transpose_nk) {
            const k_orig = t.shape[1];
            const n_orig = t.shape[2];
            const pfx = try std.fmt.allocPrint(a, "{s}.{d}", .{ info.base, e });
            defer a.free(pfx);
            const w_kn = try cli.loadSliceDirectF32(a, t.dtype, t.bytes, e * k_orig * n_orig, k_orig * n_orig);
            defer a.free(w_kn);
            try emitOneLinear(eq, a, io, out, quantizer, writer, pfx, w_kn, k_orig, n_orig, exp_halves, null, hess_dir, o, q_count, snr_sum);
        } else if (info.split_gate_up) {
            const k_orig = t.shape[2];
            const inter = t.shape[1] / 2;
            for ([2][]const u8{ "gate_proj", "up_proj" }, 0..) |sub, part| {
                const pfx = try std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, e, sub });
                defer a.free(pfx);
                const w_kn = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, (e * t.shape[1] + part * inter) * k_orig, inter, k_orig);
                defer a.free(w_kn);
                try emitOneLinear(eq, a, io, out, quantizer, writer, pfx, w_kn, k_orig, inter, exp_halves, null, hess_dir, o, q_count, snr_sum);
            }
        } else {
            const k_orig = t.shape[2];
            const n_orig = t.shape[1];
            const pfx = try std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, e, info.proj });
            defer a.free(pfx);
            const w_kn = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, e * n_orig * k_orig, n_orig, k_orig);
            defer a.free(w_kn);
            try emitOneLinear(eq, a, io, out, quantizer, writer, pfx, w_kn, k_orig, n_orig, exp_halves, null, hess_dir, o, q_count, snr_sum);
        }
    }
}
