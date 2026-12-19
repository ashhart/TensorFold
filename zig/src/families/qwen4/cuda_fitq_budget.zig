//! Checked u64 discrete-VRAM vs host-RAM residency budgets and SM 8.0-12.1 checks for Qwen4 CUDA FITQ 1.0.
const std = @import("std");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const storage = @import("cuda_fitq_storage.zig");
const admission = @import("native_admission.zig");
const state_layout = @import("state_layout.zig");
const sf_experts = @import("cuda_safetensors_experts.zig");

pub fn add64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b);
}

pub fn mul64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b);
}

pub fn alignUp64(n: u64, a: u64) !u64 {
    if (a == 0 or !std.math.isPowerOfTwo(a)) return error.FitqShape;
    return (try add64(n, a - 1)) & ~(a - 1);
}

pub fn sum64(xs: []const u64) !u64 {
    var total: u64 = 0;
    for (xs) |v| total = try add64(total, v);
    return total;
}

/// Target CUDA device profile for FITQ 1.0 SMEM, tile, and discrete-VRAM vs host-RAM planning.
pub const DeviceProfile = struct {
    sm_major: u32,
    sm_minor: u32,
    sms: u32,
    smem_optin: u32,
    vram_bytes: u64,
    host_ram_bytes: u64,
    unified_memory: bool = false,
    rot_static_max: u32 = 4096,

    pub fn sm80_80gib() DeviceProfile {
        return .{ .sm_major = 8, .sm_minor = 0, .sms = 108, .smem_optin = 163 * 1024, .vram_bytes = 80 << 30, .host_ram_bytes = 256 << 30 };
    }
    pub fn sm86_16gib() DeviceProfile {
        return .{ .sm_major = 8, .sm_minor = 6, .sms = 48, .smem_optin = 99 * 1024, .vram_bytes = 16 << 30, .host_ram_bytes = 64 << 30 };
    }
    pub fn sm89_24gib() DeviceProfile {
        return .{ .sm_major = 8, .sm_minor = 9, .sms = 128, .smem_optin = 99 * 1024, .vram_bytes = 24 << 30, .host_ram_bytes = 64 << 30 };
    }
    pub fn sm90_80gib() DeviceProfile {
        return .{ .sm_major = 9, .sm_minor = 0, .sms = 132, .smem_optin = 227 * 1024, .vram_bytes = 80 << 30, .host_ram_bytes = 256 << 30 };
    }
    pub fn sm120_32gib() DeviceProfile {
        return .{ .sm_major = 12, .sm_minor = 0, .sms = 170, .smem_optin = 99 * 1024, .vram_bytes = 32 << 30, .host_ram_bytes = 128 << 30 };
    }
    pub fn sm121_128gib() DeviceProfile {
        return .{ .sm_major = 12, .sm_minor = 1, .sms = 48, .smem_optin = 99 * 1024, .vram_bytes = 128 << 30, .host_ram_bytes = 128 << 30, .unified_memory = true };
    }
};

pub const ProducerRoute = struct {
    per_thread: u32,
    threads: u32,
    dynamic_smem: u32,
    spread: bool,
};

pub const PrefillRoute = enum {
    prompt_144k,
    compact_66k,
    quarter_48k,
};

pub const BudgetOptions = struct {
    context: usize = 4096,
    window: usize = admission.serving_window,
    prefill_window: usize = 0,
    streams: usize = 1,
    runtime_bytes: u64 = 256 << 20,
    reserve_bytes: u64 = 512 << 20,
    host_staging: bool = true,
};

/// Checked u64 residency breakdown separating discrete GPU VRAM from host RAM and unified memory pools.
pub const ResidencyBudget = struct {
    fitq_weights_buf: u64 = 0,
    dense_work: u64 = 0,
    dense_once: u64 = 0,
    moe_work: u64 = 0,
    expert_out: u64 = 0,
    moe_tables: u64 = 0,
    router: u64 = 0,
    exact_device_weights: u64 = 0,
    state_and_kv: u64 = 0,
    activations_scratch: u64 = 0,
    runtime_overhead: u64 = 0,
    vram_reserve: u64 = 0,
    load_peak_extra: u64 = 0,
    vram_steady: u64 = 0,
    vram_peak: u64 = 0,
    mapped_file_bytes: u64 = 0,
    host_lookup_tables: u64 = 0,
    host_staging_bytes: u64 = 0,
    host_ram_total: u64 = 0,
    unified_peak: u64 = 0,
    unified_memory: bool = false,

    pub fn finalize(b: *ResidencyBudget, unified: bool) !void {
        b.unified_memory = unified;
        b.vram_steady = try sum64(&.{
            b.fitq_weights_buf,
            b.dense_work,
            b.dense_once,
            b.moe_work,
            b.expert_out,
            b.moe_tables,
            b.router,
            b.exact_device_weights,
            b.state_and_kv,
            b.activations_scratch,
            b.runtime_overhead,
            b.vram_reserve,
        });
        b.vram_peak = try add64(b.vram_steady, b.load_peak_extra);
        b.host_ram_total = try sum64(&.{ b.mapped_file_bytes, b.host_lookup_tables, b.host_staging_bytes });
        b.unified_peak = if (unified) try add64(b.vram_peak, b.host_lookup_tables) else 0;
    }

    pub fn admit(b: ResidencyBudget, dev: DeviceProfile) !void {
        if (dev.unified_memory) {
            const need = if (b.unified_memory) b.unified_peak else try add64(b.vram_peak, b.host_lookup_tables);
            if (need > dev.vram_bytes or b.host_ram_total > dev.host_ram_bytes) return error.Qwen4PathDoesNotFit;
            return;
        }
        if (b.vram_peak > dev.vram_bytes or b.host_ram_total > dev.host_ram_bytes) return error.Qwen4PathDoesNotFit;
    }
};

pub fn buildRuntimeState(c: *const cfg.Config, opts: BudgetOptions, budget: *ResidencyBudget) !usize {
    var p: cfg.Problem = .{};
    const g = try admission.check(c, .cuda, &p);
    const adm_opts: admission.Options = .{
        .capacity = opts.context,
        .window = opts.window,
        .prefill_window = opts.prefill_window,
        .streams = opts.streams,
        .budget = std.math.maxInt(u64),
    };
    const rows = try admission.maxBatchRows(adm_opts);
    const call_rows = @min(@max(opts.window, admission.prefillWindow(adm_opts)), opts.context);
    const logit_rows = try admission.verifyRows(adm_opts);
    const scratch = try admission.scratchBytes(c, g, .cuda, .{
        .rows = rows,
        .call_rows = call_rows,
        .logit_rows = logit_rows,
        .streams = opts.streams,
        .capacity = opts.context,
    });
    const sl = try state_layout.Layout.of(c, opts.context);
    const per_stream_state = try sl.deviceBytes(opts.window);
    const per_stream_logits = try mul64(@intCast(c.vocab), 2);
    const per_stream = try add64(@intCast(per_stream_state), per_stream_logits);
    budget.state_and_kv = try mul64(@intCast(opts.streams), per_stream);
    budget.activations_scratch = @intCast(scratch);
    budget.runtime_overhead = opts.runtime_bytes;
    budget.vram_reserve = opts.reserve_bytes;
    return rows;
}

/// Geometry-only Qwen4 FITQ 1.0 CUDA residency and SMEM feasibility estimator.
pub fn Estimator(comptime C: type) type {
    const host = C.fitq.host;
    const dense = C.fitq.dense;
    const moe = C.fitq.moe;

    return struct {
        pub const ProfileSpec = struct {
            ns: schema.Namespace = .conditional,
            packed_ple: schema.PackedPle = .scaled_fp8,
            dense_code: host.Code = .plain8,
            head_code: host.Code = .plain8,
            expert_gu_code: host.Code = .t3p5,
            expert_down_code: host.Code = .t3p5,
            dense_rot_in: u32 = 1,
            expert_gu_rot_in: u32 = 512,
            expert_down_rot_in: u32 = 128,
            embed_int8row: bool = true,
        };

        pub fn validateDevice(dev: DeviceProfile) !void {
            if (dev.sm_major < 8) return error.FitqPromptNeedsSm80;
            if (dev.sm_major > 12 or (dev.sm_major == 12 and dev.sm_minor > 1)) return error.FitqShape;
            if (dev.sms == 0) return error.FitqShape;
            _ = try std.math.mul(u32, dev.sms, 2);
            if (dev.smem_optin < host.prompt_quarter_shared) return error.FitqShape;
            if (dev.rot_static_max >= dev.smem_optin) return error.FitqShape;
            if (dev.vram_bytes == 0 or dev.host_ram_bytes == 0) return error.FitqShape;
        }

        pub fn selectPrefillRoute(dev: DeviceProfile) !PrefillRoute {
            try validateDevice(dev);
            if (host.promptFits(dev.smem_optin)) return .prompt_144k;
            if (host.promptCompactFits(dev.smem_optin)) return .compact_66k;
            return .quarter_48k;
        }

        pub fn checkProducerSmem(dev: DeviceProfile, rot_in: u32, k: u32, rows: u32) !ProducerRoute {
            return checkProducerSmemOpts(dev, rot_in, k, rows, true);
        }

        pub fn checkProducerSmemOpts(dev: DeviceProfile, rot_in: u32, k: u32, rows: u32, allow_spread: bool) !ProducerRoute {
            try validateDevice(dev);
            if (rows == 0) return error.FitqShape;
            const e = try host.rotValues(rot_in, k);
            const dyn = host.rotShared(k, rot_in, e);
            const need = try std.math.add(u32, dyn, dev.rot_static_max);
            if (need > dev.smem_optin) return error.FitqShape;
            if (allow_spread and rows <= host.decode_rows) {
                if (host.rotSpread(rot_in, k, rows)) |se| {
                    const spread_dyn = host.rotSpreadShared(rot_in, se);
                    const spread_need = try std.math.add(u32, spread_dyn, dev.rot_static_max);
                    const cta_threads = rot_in / se;
                    if (spread_need <= dev.smem_optin and cta_threads > 0 and cta_threads <= 1024) {
                        return .{ .per_thread = se, .threads = cta_threads, .dynamic_smem = spread_dyn, .spread = true };
                    }
                }
            }
            const threads = host.rotThreads(k, e);
            if (threads == 0 or threads > 1024) return error.FitqShape;
            return .{ .per_thread = e, .threads = threads, .dynamic_smem = dyn, .spread = false };
        }

        fn synthMatrixBytes(cd: host.Code, n: u32, k: u32, dense_mat: bool, start: u64) !struct { end: u64, raw: u64 } {
            if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0 or k > host.max_k) return error.FitqShape;
            const w_off = try alignUp64(start, 256);
            const lay: u64 = @intCast(try host.layout(cd, n, k));
            const scales = try alignUp64(try add64(w_off, lay), 16);
            var end = try add64(scales, try mul64(n, 2));
            if (dense_mat and cd.hasVsum()) {
                const sums = try alignUp64(end, 16);
                end = try add64(sums, try mul64(host.rows128(n), 4));
            }
            return .{ .end = end, .raw = @intCast(host.fileBytes(cd, n, k)) };
        }

        /// Estimate Qwen4 FITQ 1.0 discrete-VRAM and host-RAM residency directly from config geometry.
        pub fn estimateProfile(c: *const cfg.Config, spec: ProfileSpec, dev: DeviceProfile, opts: BudgetOptions) !ResidencyBudget {
            try validateDevice(dev);
            var budget: ResidencyBudget = .{};
            const rows = try buildRuntimeState(c, opts, &budget);
            const cap_rows = storage.cap(rows);
            const Sink = struct {
                spec: ProfileSpec,
                dev: DeviceProfile,
                buf: u64 = 0,
                staging: u64 = 256,
                ones: u64 = 256,
                mapped: u64 = 0,
                exact_dev: u64 = 0,
                host_tables: u64 = 0,
                dense_count: u64 = 0,
                k_most: u32 = 0,
                acc_most: u64 = 0,
                cnt_most: u64 = 0,
                narrow_most: u64 = 0,
                dense_once: u64 = 0,
                cap_rows: u32,

                pub fn take(s: *@This(), name: []const u8, w: schema.Want) !void {
                    var count: u64 = 1;
                    for (w.shape.dims[0..w.shape.rank]) |d| count = try mul64(count, @intCast(d));
                    if (w.role == .embedding) {
                        const bf16 = try mul64(count, 2);
                        s.host_tables = try add64(s.host_tables, bf16);
                        const file_b = if (s.spec.embed_int8row) try add64(count, try mul64(@intCast(w.shape.dims[0]), 2)) else bf16;
                        s.mapped = try add64(s.mapped, file_b);
                        return;
                    }
                    if (w.role == .fp8_table or w.role == .bf16_table) {
                        const bytes = if (w.role == .fp8_table) count else try mul64(count, 2);
                        s.host_tables = try add64(s.host_tables, bytes);
                        s.mapped = try add64(s.mapped, bytes);
                        return;
                    }
                    if (w.role == .matrix and w.shape.dims[0] % 16 == 0 and w.shape.dims[1] % 16 == 0 and w.shape.dims[1] <= host.max_k) {
                        const n: u32 = @intCast(w.shape.dims[0]);
                        const k: u32 = @intCast(w.shape.dims[1]);
                        const cd = if (std.mem.endsWith(u8, name, "lm_head")) s.spec.head_code else s.spec.dense_code;
                        const rot = if (s.spec.dense_rot_in > 1 and k % s.spec.dense_rot_in == 0) s.spec.dense_rot_in else 1;
                        _ = try checkProducerSmem(s.dev, rot, k, 1);
                        const res = try synthMatrixBytes(cd, n, k, true, s.buf);
                        s.buf = res.end;
                        s.staging = @max(s.staging, try alignUp64(res.raw, 256));
                        s.ones = @max(s.ones, try alignUp64(k, 64));
                        s.mapped = try add64(s.mapped, try add64(res.raw, try mul64(n, 2)));
                        s.dense_count = try add64(s.dense_count, 1);
                        s.k_most = @max(s.k_most, k);
                        const n128: u64 = host.rows128(n);
                        const nb: u32 = @intCast(n128 / 128);
                        s.acc_most = @max(s.acc_most, try alignUp64(try mul64(try mul64(8 * host.decode_rows, n128), 4), 256));
                        s.cnt_most = @max(s.cnt_most, try alignUp64(try mul64(4 * @as(u64, nb), 4), 256));
                        if (host.narrowFits(nb, 1, s.dev.sms) and host.narrowFrom(cd) != null) {
                            const sp_n = host.narrowSplitsMost((k + 63) / 64, nb, s.dev.sms);
                            s.narrow_most = @max(s.narrow_most, try alignUp64(try mul64(try mul64(@max(sp_n, 1), host.decode_rows), try mul64(n128, 4)), 256));
                        }
                        if (s.cap_rows >= 384 and cd != .plain8 and (dense.onceFits(nb, s.cap_rows, s.dev.sms) or dense.onceCompactFits(nb, s.cap_rows))) {
                            s.dense_once = @max(s.dense_once, @as(u64, @intCast(host.onceBytes(nb, k))));
                        }
                        return;
                    }
                    const elem: u64 = if (w.role == .integer_vector) 8 else if (w.role == .matrix) 2 else 4;
                    const file_elem: u64 = if (w.role == .integer_vector) 8 else 2;
                    s.exact_dev = try add64(s.exact_dev, try mul64(count, elem));
                    s.mapped = try add64(s.mapped, try mul64(count, file_elem));
                }
            };
            var sink: Sink = .{ .spec = spec, .dev = dev, .cap_rows = cap_rows };
            var p: cfg.Problem = .{};
            try schema.walkPacked(c, spec.ns, spec.packed_ple, &sink, &p);

            if (c.experts > 0) {
                try @import("moe_quant.zig").geometry(c);
                if (c.intermediate % 128 != 0) return error.FitqShape;
                const h: u32 = @intCast(c.hidden);
                const inter: u32 = @intCast(c.intermediate);
                const gu_rot = if (spec.expert_gu_rot_in > 1 and h % spec.expert_gu_rot_in == 0) spec.expert_gu_rot_in else 1;
                const dn_rot = if (spec.expert_down_rot_in > 1 and inter % spec.expert_down_rot_in == 0) spec.expert_down_rot_in else 1;
                _ = try checkProducerSmemOpts(dev, gu_rot, h, 1, false);
                _ = try checkProducerSmemOpts(dev, dn_rot, inter, 1, false);
                if (gu_rot > 1) {
                    const sb = try mul64((h + 31) / 32, 4);
                    sink.buf = try add64(try alignUp64(sink.buf, 16), sb);
                    sink.mapped = try add64(sink.mapped, sb);
                }
                if (dn_rot > 1) {
                    const sb = try mul64((inter + 31) / 32, 4);
                    sink.buf = try add64(try alignUp64(sink.buf, 16), sb);
                    sink.mapped = try add64(sink.mapped, sb);
                }
                const one_gu = try synthMatrixBytes(spec.expert_gu_code, try std.math.mul(u32, 2, inter), h, false, 0);
                const one_dn = try synthMatrixBytes(spec.expert_down_code, h, inter, false, 0);
                const per_exp = try add64(try alignUp64(one_gu.end, 256), try alignUp64(one_dn.end, 256));
                const total_exp = try mul64(@intCast(c.layers), @intCast(c.experts));
                sink.buf = try add64(try alignUp64(sink.buf, 256), try mul64(total_exp, per_exp));
                sink.staging = @max(sink.staging, try alignUp64(@max(one_gu.raw, one_dn.raw), 256));
                const exp_file = try sum64(&.{ one_gu.raw, try mul64(2 * @as(u64, inter), 2), one_dn.raw, try mul64(h, 2) });
                sink.mapped = try add64(sink.mapped, try mul64(total_exp, exp_file));
                const dn_words: u64 = (inter + 31) / 32;
                const layer_tab = try add64(
                    try mul64(try mul64(2, @intCast(c.experts)), @sizeOf(moe.W)),
                    if (dn_rot > 1) try mul64(try mul64(@intCast(c.experts), dn_words), 4) else 0,
                );
                budget.moe_tables = try mul64(@intCast(c.layers), layer_tab);
                budget.moe_work = @intCast(try storage.moeWorkBytes(C, cap_rows, c.top_k, c.experts, c.intermediate, c.hidden));
                budget.expert_out = @intCast(try storage.expertOutputBytes(cap_rows, c.top_k, c.hidden));
                budget.router = @intCast((try sf_experts.planLayout(cap_rows, try storage.add(c.experts, 1), C.grouped.small)).total);
            }
            if (sink.dense_count > 0) {
                const input = try add64(try mul64(cap_rows, try alignUp64(sink.k_most, 64)), try mul64(2 * @as(u64, cap_rows), 4));
                budget.dense_work = @max(@as(u64, 256), try sum64(&.{
                    try alignUp64(input, 256),
                    sink.acc_most,
                    sink.cnt_most,
                    try alignUp64(host.rot_spread_bytes, 256),
                    sink.narrow_most,
                    try mul64(sink.dense_count, try alignUp64(@sizeOf(host.Seg), 256)),
                }));
            }
            budget.fitq_weights_buf = try alignUp64(@max(sink.buf, 256), 256);
            budget.dense_once = sink.dense_once;
            budget.exact_device_weights = sink.exact_dev;
            budget.load_peak_extra = try add64(sink.staging, sink.ones);
            budget.mapped_file_bytes = sink.mapped;
            budget.host_lookup_tables = sink.host_tables;
            budget.host_staging_bytes = if (opts.host_staging) sink.staging else 0;
            try budget.finalize(dev.unified_memory);
            return budget;
        }
    };
}
