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

/// Quantizes one linear projection using FP32 Hessian GPU FWHT when available and writes EXL3 tensors to `writer`.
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
    const h_opt: ?[]f32 = if (hess_dir) |hd| try cli.loadHessianF32Optional(a, io, hd, prefix, k_orig) else null;
    defer if (h_opt) |h| a.free(h);
    var layer = try quantizer.quantizeLayerWithDeqF32(a, w_kn, k_orig, n_orig, h_opt, makeEngineOpts(eq, o, halves, @as(u64, q_count.*)), null);
    defer layer.deinit(a);
    try writeAndLog(out, writer, prefix, &layer, bias_f16, k_orig, n_orig, halves, q_count, snr_sum);
}

fn hessiansApproxEqualF32(h0: []const f32, h1: []const f32) bool {
    if (h0.len != h1.len) return false;
    for (h0, h1) |v0, v1| {
        const diff = @abs(v0 - v1);
        const scale = @max(@abs(v0), @abs(v1));
        if (diff > 1e-5 * scale + 1e-6) return false;
    }
    return true;
}

fn sharedCandidateTails(kind: cli.SiblingKind) []const []const u8 {
    return switch (kind) {
        .qkv => &.{ "qkv_proj", "qkv" },
        .gate_up => &.{ "gate_up_proj", "gate_up" },
        .w13 => &.{ "w13", "w1_w3" },
    };
}

/// Quantizes >= 2 shared-input sibling dense projections reusing one PreparedHessian; returns false on fallback.
pub fn quantizeSiblingGroup(
    comptime eq: type,
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    quantizer: *eq.Quantizer,
    writer: *eq.safetensors_writer.ShardWriter,
    ck: *core.Checkpoint,
    key: cli.SiblingKey,
    names: []const []const u8,
    k_orig: usize,
    exp_halves: u16,
    hess_dir: []const u8,
    o: cli.Options,
    q_count: *usize,
    snr_sum: *f64,
) !bool {
    const count = names.len;
    if (count < 2) return false;

    const h_owned = try a.alloc(?[]f32, count);
    @memset(h_owned, null);
    defer {
        for (h_owned) |ho| if (ho) |h| a.free(h);
        a.free(h_owned);
    }
    var shared_extra: ?[]f32 = null;
    defer if (shared_extra) |h| a.free(h);

    var all_present = true;
    for (names, 0..) |name, i| {
        const prefix = name[0 .. name.len - ".weight".len];
        h_owned[i] = try cli.loadHessianF32Optional(a, io, hess_dir, prefix, k_orig);
        if (h_owned[i] == null) all_present = false;
    }

    var h_shared: ?[]const f32 = null;
    if (all_present) {
        const h0 = h_owned[0].?;
        var all_eq = true;
        for (1..count) |i| {
            if (!hessiansApproxEqualF32(h0, h_owned[i].?)) {
                all_eq = false;
                break;
            }
        }
        if (all_eq) h_shared = h0;
    } else {
        for (sharedCandidateTails(key.kind)) |tail| {
            const cand = if (key.parent.len > 0)
                try std.fmt.allocPrint(a, "{s}.{s}", .{ key.parent, tail })
            else
                try a.dupe(u8, tail);
            defer a.free(cand);
            if (try cli.loadHessianF32Optional(a, io, hess_dir, cand, k_orig)) |sh| {
                var ok = true;
                for (h_owned) |ho| {
                    if (ho) |hi| {
                        if (!hessiansApproxEqualF32(sh, hi)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    shared_extra = sh;
                    h_shared = sh;
                    break;
                }
                a.free(sh);
            }
        }
    }
    const h_use = h_shared orelse return false;

    const w_owned = try a.alloc(?[]f32, count);
    @memset(w_owned, null);
    defer {
        for (w_owned) |wo| if (wo) |w| a.free(w);
        a.free(w_owned);
    }
    const w_views = try a.alloc([]const f32, count);
    defer a.free(w_views);
    const bias_owned = try a.alloc(?[]f16, count);
    @memset(bias_owned, null);
    defer {
        for (bias_owned) |bo| if (bo) |b| a.free(b);
        a.free(bias_owned);
    }
    const n_origs = try a.alloc(usize, count);
    defer a.free(n_origs);
    const halves_list = try a.alloc(u16, count);
    defer a.free(halves_list);

    var same_shape_and_bits = true;
    for (names, 0..) |name, i| {
        const prefix = name[0 .. name.len - ".weight".len];
        const t = try ck.get(name);
        n_origs[i] = t.shape[0];
        halves_list[i] = if (std.mem.indexOf(u8, prefix, ".experts.") != null) exp_halves else o.halves;
        if (i > 0 and (n_origs[i] != n_origs[0] or halves_list[i] != halves_list[0])) same_shape_and_bits = false;
        const w_kn = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, 0, t.shape[0], k_orig);
        w_owned[i] = w_kn;
        w_views[i] = w_kn;
        const bname = try std.fmt.allocPrint(a, "{s}.bias", .{prefix});
        defer a.free(bname);
        if (ck.has(bname)) bias_owned[i] = try cli.loadBiasF16(a, try ck.get(bname));
    }

    const base_opts = makeEngineOpts(eq, o, halves_list[0], @as(u64, q_count.*));
    var prep = try eq.metal_prepared.prepareHessian(quantizer, a, null, h_use, k_orig, w_views[0], n_origs[0], base_opts);
    defer prep.deinit(a);

    if (same_shape_and_bits) {
        const layers = try eq.metal_batch.quantizeBatchWithPrepared(quantizer, a, &prep, w_views, n_origs[0], base_opts, null);
        defer {
            for (layers) |*l| l.deinit(a);
            a.free(layers);
        }
        for (layers, 0..) |*layer, i| {
            const prefix = names[i][0 .. names[i].len - ".weight".len];
            try writeAndLog(out, writer, prefix, layer, bias_owned[i], k_orig, n_origs[i], halves_list[i], q_count, snr_sum);
        }
    } else {
        for (names, 0..) |name, i| {
            const prefix = name[0 .. name.len - ".weight".len];
            var layer = try eq.metal_prepared.quantizeWithPrepared(
                quantizer,
                a,
                &prep,
                w_views[i],
                n_origs[i],
                makeEngineOpts(eq, o, halves_list[i], @as(u64, q_count.*)),
                null,
            );
            defer layer.deinit(a);
            try writeAndLog(out, writer, prefix, &layer, bias_owned[i], k_orig, n_origs[i], halves_list[i], q_count, snr_sum);
        }
    }
    return true;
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

/// Names slice `idx` of a stacked tensor; a gate/up stack alternates each expert's gate_proj and up_proj.
fn slicePrefix(a: Allocator, info: cli.StackedExpertInfo, idx: usize) ![]u8 {
    if (info.split_gate_up) {
        const sub: []const u8 = if ((idx & 1) == 0) "gate_proj" else "up_proj";
        return std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, idx / 2, sub });
    }
    if (info.proj.len > 0) return std.fmt.allocPrint(a, "{s}.{d}.{s}", .{ info.base, idx, info.proj });
    return std.fmt.allocPrint(a, "{s}.{d}", .{ info.base, idx });
}

/// Where a gate/up stack's Hessians come from: no files, one matrix every slice shares, or a file per slice.
const GateUpHessian = union(enum) { none, shared: []f32, per_slice };

/// Shares the gate_up_proj Hessian, or expert 0's gate Hessian when every other slice has a matching file.
fn resolveGateUpHessian(a: Allocator, io: std.Io, hess_dir: []const u8, info: cli.StackedExpertInfo, num_experts: usize, k_orig: usize) !GateUpHessian {
    const stack_name = try std.fmt.allocPrint(a, "{s}.gate_up_proj", .{info.base});
    defer a.free(stack_name);
    if (try cli.loadHessianF32Optional(a, io, hess_dir, stack_name, k_orig)) |h| return .{ .shared = h };

    const first_name = try slicePrefix(a, info, 0);
    defer a.free(first_name);
    const first = try cli.loadHessianF32Optional(a, io, hess_dir, first_name, k_orig);
    errdefer if (first) |h| a.free(h);
    for (1..num_experts * 2) |idx| {
        const name = try slicePrefix(a, info, idx);
        defer a.free(name);
        const own = try cli.loadHessianF32Optional(a, io, hess_dir, name, k_orig);
        defer if (own) |h| a.free(h);
        const matches = if (first) |f| own != null and hessiansApproxEqualF32(f, own.?) else own == null;
        if (!matches) {
            if (first) |h| a.free(h);
            return .per_slice;
        }
    }
    if (first) |h| return .{ .shared = h };
    return .none;
}

/// Quantizes a rank-3 stacked MoE expert tensor, reusing one PreparedHessian when gate/up slices share a Hessian.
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
    if (num_experts == 0) return;
    if (info.split_gate_up) {
        const k_orig = t.shape[2];
        const inter = t.shape[1] / 2;
        const source: GateUpHessian = if (hess_dir) |hd| try resolveGateUpHessian(a, io, hd, info, num_experts, k_orig) else .none;
        const shared_h: ?[]f32 = switch (source) {
            .shared => |h| h,
            .none, .per_slice => null,
        };
        defer if (shared_h) |h| a.free(h);

        if (shared_h != null or (source == .none and o.batch_experts > 1)) {
            const ref_w = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, 0, inter, k_orig);
            defer a.free(ref_w);
            const base_opts = makeEngineOpts(eq, o, exp_halves, @as(u64, q_count.*));
            var prep = try eq.metal_prepared.prepareHessian(quantizer, a, null, shared_h, k_orig, ref_w, inter, base_opts);
            defer prep.deinit(a);

            const total_projs = num_experts * 2;
            const bsize = @max(@as(usize, 1), o.batch_experts);
            var p0: usize = 0;
            while (p0 < total_projs) : (p0 += bsize) {
                const cnt = @min(bsize, total_projs - p0);
                const w_owned = try a.alloc(?[]f32, cnt);
                @memset(w_owned, null);
                defer {
                    for (w_owned) |wo| if (wo) |w| a.free(w);
                    a.free(w_owned);
                }
                const w_views = try a.alloc([]const f32, cnt);
                defer a.free(w_views);
                for (0..cnt) |j| {
                    const idx = p0 + j;
                    const e = idx / 2;
                    const part = idx & 1;
                    const w_kn = try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, (e * t.shape[1] + part * inter) * k_orig, inter, k_orig);
                    w_owned[j] = w_kn;
                    w_views[j] = w_kn;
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

    if (o.batch_experts > 1) {
        const per_expert: usize = if (info.split_gate_up) 2 else 1;
        const k_orig = if (info.transpose_nk) t.shape[2] else t.shape[1];
        const n_orig = (if (info.transpose_nk) t.shape[1] else t.shape[2]) / per_expert;
        const num_slices = num_experts * per_expert;
        var e0: usize = 0;
        while (e0 < num_slices) : (e0 += o.batch_experts) {
            const cnt = @min(o.batch_experts, num_slices - e0);
            const w_owned = try a.alloc(?[]f32, cnt);
            @memset(w_owned, null);
            defer {
                for (w_owned) |wo| if (wo) |w| a.free(w);
                a.free(w_owned);
            }
            const w_views = try a.alloc([]const f32, cnt);
            defer a.free(w_views);
            const h_owned = try a.alloc(?[]f32, cnt);
            @memset(h_owned, null);
            defer {
                for (h_owned) |ho| if (ho) |h| a.free(h);
                a.free(h_owned);
            }
            var all_h = hess_dir != null;
            for (0..cnt) |j| {
                const e = e0 + j;
                const w_kn = if (info.transpose_nk)
                    try cli.loadSliceTransposedF32(a, t.dtype, t.bytes, e * n_orig * k_orig, n_orig, k_orig)
                else
                    try cli.loadSliceDirectF32(a, t.dtype, t.bytes, e * k_orig * n_orig, k_orig * n_orig);
                w_owned[j] = w_kn;
                w_views[j] = w_kn;
                if (hess_dir) |hd| {
                    const pfx = try slicePrefix(a, info, e);
                    defer a.free(pfx);
                    if (try cli.loadHessianF32Optional(a, io, hd, pfx, k_orig)) |h32| {
                        h_owned[j] = h32;
                    } else all_h = false;
                }
            }
            // A batch takes all of its Hessians or none, so a gate/up batch missing one runs slice by slice.
            if (info.split_gate_up and !all_h) {
                for (w_views, e0..) |w_kn, e| {
                    const pfx = try slicePrefix(a, info, e);
                    defer a.free(pfx);
                    try emitOneLinear(eq, a, io, out, quantizer, writer, pfx, w_kn, k_orig, n_orig, exp_halves, null, hess_dir, o, q_count, snr_sum);
                }
                continue;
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
                const pfx = try slicePrefix(a, info, e0 + j);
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
