//! Hardware-first, deterministic, bit-exact auto-serve defaults planner for single machines and clusters.
const std = @import("std");

pub const GiB: u64 = 1 << 30;
pub const MiB: u64 = 1 << 20;
pub const KiB: u64 = 1 << 10;

pub const vulkan_max_context: u32 = 7168;
pub const vulkan_max_lanes: u32 = 1;

pub const Backend = enum { metal, cuda, hip, vulkan, cpu };
pub const DraftMode = enum { off, mtp, dflash2 };
pub const SpillMode = enum { off, ssd };
pub const ExactnessMode = enum { bit_exact };
pub const DecisionOrigin = enum { auto, user_override };
pub const SpillRisk = enum { none, tmpfs_ram_backed, slow_disk, unconfigured, unsupported_backend };

pub const ReasonCode = enum {
    user_override,
    fits_kv_headroom,
    tight_memory_single_stream,
    hardware_lane_cap,
    model_lane_cap,
    default_context_fits,
    context_scaled_to_fit,
    mtp_enabled_headroom,
    dflash2_enabled_headroom,
    drafts_unsupported,
    drafts_off_tight_memory,
    drafts_off_cpu_backend,
    drafts_off_backend_unsupported,
    prefill_high_throughput_gpu,
    prefill_balanced_gpu,
    prefill_memory_capped,
    prefill_cpu_safe,
    spill_ssd_local,
    spill_refused_tmpfs,
    spill_off_slow_disk,
    spill_off_no_dir,
    spill_off_unfit,
    spill_unsupported_backend,
};

/// Measured or declared hardware facts used to derive bit-exact serving defaults without loading weights.
pub const HardwareProfile = struct {
    backend: Backend = .cpu,
    total_mem_bytes: u64,
    avail_mem_bytes: u64 = 0,
    bandwidth_gbps: u32 = 0,
    is_unified_memory: bool = false,
    supports_metal4: bool = false,
    sm_version: u32 = 0,
    spill_fs_is_tmpfs: bool = false,
    spill_disk_is_slow: bool = false,
    spill_dir_configured: bool = true,
    device_count: u32 = 1,
    max_hardware_lanes: u32 = 0,
};

/// Checkpoint footprint and capability profile for memory-safe planning.
pub const ModelProfile = struct {
    weights_bytes: u64,
    kv_bytes_per_token: u64,
    stream_fixed_bytes: u64 = 0,
    multi_stream_extra_bytes: u64 = 0,
    scratch_fixed_bytes: u64 = 0,
    scratch_per_row_bytes: u64 = 0,
    supports_mtp: bool = false,
    supports_dflash2: bool = false,
    drafter_bytes: u64 = 0,
    default_context: u32 = 32768,
    max_context: u32 = 0,
    min_context: u32 = 2048,
    max_model_lanes: u32 = 0,
};

/// Explicit CLI or API overrides; any non-null field takes precedence over automatic heuristics.
pub const UserOverrides = struct {
    explicit_parallel: ?u32 = null,
    explicit_context: ?u32 = null,
    explicit_drafts: ?DraftMode = null,
    explicit_prefill_chunk: ?u32 = null,
    explicit_spill: ?SpillMode = null,
};

/// Planned lossless serving configuration with memory accounting and explainable decision reasons.
pub const Plan = struct {
    fits: bool,
    exactness: ExactnessMode = .bit_exact,
    kv_precision: []const u8 = "bf16",
    parallel: u32,
    context: u32,
    drafts: DraftMode,
    draft_steps: u32,
    prefill_chunk: u32,
    spill: SpillMode,
    spill_risk: SpillRisk,
    spill_warning: ?[]const u8,
    prompt_cache_bytes: u64,
    usable_mem_bytes: u64,
    reserved_headroom_bytes: u64,
    estimated_footprint_bytes: u64,
    kv_headroom_bytes: u64,
    per_stream_bytes: u64,
    parallel_origin: DecisionOrigin,
    context_origin: DecisionOrigin,
    drafts_origin: DecisionOrigin,
    prefill_chunk_origin: DecisionOrigin,
    spill_origin: DecisionOrigin,
    parallel_reason: ReasonCode,
    context_reason: ReasonCode,
    drafts_reason: ReasonCode,
    prefill_chunk_reason: ReasonCode,
    spill_reason: ReasonCode,
    drafts_explanation: []const u8,
    spill_explanation: []const u8,
};

pub fn mulSat(a: u64, b: u64) u64 {
    return std.math.mul(u64, a, b) catch std.math.maxInt(u64);
}

pub fn addSat(a: u64, b: u64) u64 {
    return a +| b;
}

/// Computes `(value * pct) / 100` in 128-bit precision without overflow on extreme byte counts.
pub fn pctOf(value: u64, pct: u64) u64 {
    const scaled: u128 = (@as(u128, value) * @as(u128, pct)) / 100;
    return @intCast(@min(scaled, std.math.maxInt(u64)));
}

pub fn clampU64(v: u64, lo: u64, hi: u64) u64 {
    return @min(@max(v, lo), hi);
}

/// Native backend context limit (0 means no backend cap below the checkpoint window).
pub fn backendMaxContext(b: Backend) u32 {
    return if (b == .vulkan) vulkan_max_context else 0;
}

/// Native backend lane limit (0 means hardware memory class determines concurrency).
pub fn backendMaxLanes(b: Backend) u32 {
    return if (b == .vulkan) vulkan_max_lanes else 0;
}

/// Whether the native backend supports on-disk prompt-state spill.
pub fn backendSupportsSpill(b: Backend) bool {
    return switch (b) {
        .metal, .cuda, .hip => true,
        .vulkan, .cpu => false,
    };
}

/// Whether the native backend supports speculative drafting heads.
pub fn backendSupportsDrafts(b: Backend) bool {
    return switch (b) {
        .metal, .cuda, .hip => true,
        .vulkan, .cpu => false,
    };
}

/// Whether the native backend keeps prompt states in RAM across requests.
pub fn backendSupportsPromptCache(b: Backend) bool {
    return b != .vulkan;
}

/// Computes usable memory after OS and runtime reserves so unified boxes never starve the host.
pub fn usableMemoryBytes(hw: HardwareProfile) struct { usable: u64, reserved: u64 } {
    if (hw.total_mem_bytes == 0) return .{ .usable = 0, .reserved = 0 };
    const devices: u64 = @max(1, hw.device_count);
    const eff_avail = if (hw.avail_mem_bytes == 0) hw.total_mem_bytes else @min(hw.avail_mem_bytes, hw.total_mem_bytes);
    if (eff_avail == 0) return .{ .usable = 0, .reserved = hw.total_mem_bytes };

    const usable = switch (hw.backend) {
        .cpu => blk: {
            const os_res = clampU64(pctOf(hw.total_mem_bytes, 20), @min(2 * GiB, pctOf(hw.total_mem_bytes, 25)), mulSat(16 * GiB, devices));
            const margin = @min(GiB, pctOf(eff_avail, 8));
            break :blk @min(eff_avail, hw.total_mem_bytes -| os_res) -| margin;
        },
        .metal, .cuda, .hip, .vulkan => blk: {
            if (hw.is_unified_memory) {
                const os_min = @min(4 * GiB, pctOf(hw.total_mem_bytes, 22));
                const os_cap = mulSat(16 * GiB, devices);
                const os_res = clampU64(pctOf(hw.total_mem_bytes, 12), os_min, @max(os_min, os_cap));
                const rt_margin = @min(mulSat(2 * GiB, devices), pctOf(eff_avail, 8));
                break :blk @min(eff_avail, hw.total_mem_bytes -| os_res) -| rt_margin;
            }
            const drv_min = @min(512 * MiB, pctOf(hw.total_mem_bytes, 10));
            const drv_cap = mulSat(2 * GiB, devices);
            const drv_res = clampU64(pctOf(hw.total_mem_bytes, 6), drv_min, @max(drv_min, drv_cap));
            break :blk eff_avail -| @min(drv_res, pctOf(eff_avail, 12));
        },
    };
    return .{ .usable = usable, .reserved = hw.total_mem_bytes -| usable };
}

const ContextBounds = struct { target: u32, trained: u32, min: u32 };

fn contextBounds(hw: HardwareProfile, model: ModelProfile) ContextBounds {
    const raw_default: u32 = if (model.default_context > 0) model.default_context else 32768;
    const model_trained: u32 = if (model.max_context > 0) model.max_context else raw_default;
    const b_max = backendMaxContext(hw.backend);
    const trained: u32 = if (b_max > 0) @min(model_trained, b_max) else model_trained;
    const target: u32 = @min(raw_default, trained);
    const min_raw: u32 = @max(@as(u32, 256), model.min_context);
    return .{ .target = target, .trained = trained, .min = @min(target, min_raw) };
}

fn perStreamBytes(model: ModelProfile, context: u32) u64 {
    return addSat(model.stream_fixed_bytes, mulSat(model.kv_bytes_per_token, context));
}

fn streamsTotalBytes(model: ModelProfile, context: u32, streams: u64) u64 {
    const base = mulSat(perStreamBytes(model, context), streams);
    const multi = if (streams > 1) mulSat(model.multi_stream_extra_bytes, streams) else 0;
    return addSat(base, multi);
}

fn maxStreamsFor(model: ModelProfile, context: u32, budget: u64, cap: u32) u32 {
    if (cap == 0) return 0;
    const one = perStreamBytes(model, context);
    if (one > budget) return 0;
    if (cap == 1) return 1;
    const multi_unit = addSat(one, model.multi_stream_extra_bytes);
    if (multi_unit == 0) return cap;
    const n = budget / multi_unit;
    if (n <= 1) return 1;
    return @intCast(@min(n, cap));
}

fn prefillWorkspaceBytes(hw: HardwareProfile, usable: u64) u64 {
    const base: u64 = switch (hw.backend) {
        .cpu => 128 * MiB,
        .metal, .cuda, .hip, .vulkan => if (usable >= 24 * GiB) 512 * MiB else 256 * MiB,
    };
    return @min(base, pctOf(usable, 8));
}

fn workspaceBytes(hw: HardwareProfile, model: ModelProfile, usable: u64, rows: u32) u64 {
    const model_scratch = addSat(model.scratch_fixed_bytes, mulSat(model.scratch_per_row_bytes, rows));
    return @max(prefillWorkspaceBytes(hw, usable), model_scratch);
}

fn verifyScratchBytes(usable: u64) u64 {
    const base: u64 = if (usable >= 24 * GiB) 512 * MiB else 256 * MiB;
    return @min(base, pctOf(usable, 6));
}

fn draftMemoryBytes(mode: DraftMode, model: ModelProfile, usable: u64) u64 {
    return switch (mode) {
        .off => 0,
        .mtp, .dflash2 => addSat(model.drafter_bytes, verifyScratchBytes(usable)),
    };
}

fn draftStepsFor(mode: DraftMode) u32 {
    return switch (mode) {
        .off => 0,
        .mtp => 4,
        .dflash2 => 8,
    };
}

/// Hardware concurrency ceiling respecting native backend limits and avoiding artificial 16-stream caps.
pub fn hardwareLaneCap(hw: HardwareProfile) u32 {
    const raw: u32 = if (hw.max_hardware_lanes > 0) hw.max_hardware_lanes else switch (hw.backend) {
        .metal => if (hw.total_mem_bytes >= 192 * GiB) 128 else if (hw.total_mem_bytes >= 64 * GiB) 64 else if (hw.total_mem_bytes >= 24 * GiB) 32 else 16,
        .cuda, .hip => if (hw.device_count >= 2 or hw.total_mem_bytes >= 80 * GiB) 128 else if (hw.total_mem_bytes >= 24 * GiB) 64 else 32,
        .vulkan => vulkan_max_lanes,
        .cpu => if (hw.total_mem_bytes >= 32 * GiB) 16 else 8,
    };
    const b_cap = backendMaxLanes(hw.backend);
    return if (b_cap > 0) @min(raw, b_cap) else raw;
}

const DraftChoice = struct { mode: DraftMode, origin: DecisionOrigin, reason: ReasonCode, explanation: []const u8, mem_bytes: u64, ok: bool };

fn chooseDrafts(hw: HardwareProfile, model: ModelProfile, overrides: UserOverrides, usable: u64, base_no_draft: u64, required_kv: u64, zero_parallel: bool) DraftChoice {
    if (overrides.explicit_drafts) |mode| {
        const supported = mode == .off or backendSupportsDrafts(hw.backend);
        const exp: []const u8 = if (!supported) "drafting unsupported on this backend" else switch (mode) {
            .off => "drafting disabled by user override",
            .mtp => "mtp enabled by user override",
            .dflash2 => "dflash2 enabled by user override",
        };
        const reason: ReasonCode = if (!supported) (if (hw.backend == .cpu) .drafts_off_cpu_backend else .drafts_off_backend_unsupported) else .user_override;
        return .{ .mode = mode, .origin = .user_override, .reason = reason, .explanation = exp, .mem_bytes = draftMemoryBytes(mode, model, usable), .ok = supported };
    }
    if (!model.supports_mtp and !model.supports_dflash2) {
        return .{ .mode = .off, .origin = .auto, .reason = .drafts_unsupported, .explanation = "drafting off: model has no speculative drafting head", .mem_bytes = 0, .ok = true };
    }
    if (!backendSupportsDrafts(hw.backend)) {
        if (hw.backend == .cpu) {
            return .{ .mode = .off, .origin = .auto, .reason = .drafts_off_cpu_backend, .explanation = "drafting off: cpu backend lacks parallel verify bandwidth", .mem_bytes = 0, .ok = true };
        }
        return .{ .mode = .off, .origin = .auto, .reason = .drafts_off_backend_unsupported, .explanation = "drafting off: backend does not support speculative drafting", .mem_bytes = 0, .ok = true };
    }
    if (zero_parallel) {
        return .{ .mode = .off, .origin = .auto, .reason = .drafts_off_tight_memory, .explanation = "drafting off: invalid zero concurrency request", .mem_bytes = 0, .ok = true };
    }

    const safety_cushion = @min(512 * MiB, pctOf(usable, 5));
    if (model.supports_mtp) {
        const mem = draftMemoryBytes(.mtp, model, usable);
        if (addSat(addSat(base_no_draft, mem), addSat(required_kv, safety_cushion)) <= usable) {
            return .{ .mode = .mtp, .origin = .auto, .reason = .mtp_enabled_headroom, .explanation = "mtp enabled: bit-exact drafting fits safely in headroom", .mem_bytes = mem, .ok = true };
        }
    }
    if (model.supports_dflash2) {
        const mem = draftMemoryBytes(.dflash2, model, usable);
        if (addSat(addSat(base_no_draft, mem), addSat(required_kv, safety_cushion)) <= usable) {
            return .{ .mode = .dflash2, .origin = .auto, .reason = .dflash2_enabled_headroom, .explanation = "dflash2 enabled: bit-exact drafter fits safely in headroom", .mem_bytes = mem, .ok = true };
        }
    }
    return .{ .mode = .off, .origin = .auto, .reason = .drafts_off_tight_memory, .explanation = "drafting off: memory headroom too tight for drafter and verify buffers", .mem_bytes = 0, .ok = true };
}

const ContextChoice = struct { context: u32, origin: DecisionOrigin, reason: ReasonCode };

fn chooseContext(model: ModelProfile, bounds: ContextBounds, overrides: UserOverrides, usable: u64, base_footprint: u64, required_streams: u64) ContextChoice {
    if (overrides.explicit_context) |req| {
        return .{ .context = if (req == 0) bounds.trained else req, .origin = .user_override, .reason = .user_override };
    }
    const streams = @max(@as(u64, 1), required_streams);
    if (addSat(base_footprint, streamsTotalBytes(model, bounds.target, streams)) <= usable) {
        return .{ .context = bounds.target, .origin = .auto, .reason = .default_context_fits };
    }
    const fixed_per = addSat(model.stream_fixed_bytes, if (streams > 1) model.multi_stream_extra_bytes else 0);
    const room_per_stream = (usable -| base_footprint) / streams;
    if (room_per_stream <= fixed_per or model.kv_bytes_per_token == 0) {
        return .{ .context = bounds.min, .origin = .auto, .reason = .context_scaled_to_fit };
    }
    const max_tokens_u64 = (room_per_stream -| fixed_per) / model.kv_bytes_per_token;
    const capped_tokens: u32 = @intCast(@min(max_tokens_u64, bounds.target));
    const aligned = (capped_tokens / 256) * 256;
    return .{ .context = @min(@max(bounds.min, aligned), bounds.target), .origin = .auto, .reason = .context_scaled_to_fit };
}

const PrefillChoice = struct { chunk: u32, origin: DecisionOrigin, reason: ReasonCode };

fn choosePrefillChunk(hw: HardwareProfile, overrides: UserOverrides, context: u32, kv_headroom: u64) PrefillChoice {
    if (overrides.explicit_prefill_chunk) |req| return .{ .chunk = req, .origin = .user_override, .reason = .user_override };
    if (hw.backend == .cpu) return .{ .chunk = @min(context, 256), .origin = .auto, .reason = .prefill_cpu_safe };
    const high_bw = hw.bandwidth_gbps >= 500 or hw.sm_version >= 120 or (hw.supports_metal4 and hw.total_mem_bytes >= 96 * GiB);
    var target: u32 = 512;
    var reason: ReasonCode = .prefill_balanced_gpu;
    if (hw.bandwidth_gbps >= 1000 and kv_headroom >= 16 * GiB) {
        target = 2048;
        reason = .prefill_high_throughput_gpu;
    } else if (high_bw and kv_headroom >= 6 * GiB) {
        target = 1024;
        reason = .prefill_high_throughput_gpu;
    } else if (kv_headroom >= 2 * GiB) {
        target = 512;
        reason = .prefill_balanced_gpu;
    } else {
        target = 256;
        reason = .prefill_memory_capped;
    }
    return .{ .chunk = @max(@min(context, 64), @min(context, target)), .origin = .auto, .reason = reason };
}

const SpillChoice = struct { mode: SpillMode, origin: DecisionOrigin, reason: ReasonCode, risk: SpillRisk, warning: ?[]const u8, explanation: []const u8, ok: bool };

fn chooseSpill(hw: HardwareProfile, overrides: UserOverrides, fits: bool) SpillChoice {
    if (!backendSupportsSpill(hw.backend)) {
        if (overrides.explicit_spill) |req| {
            if (req == .off) return .{ .mode = .off, .origin = .user_override, .reason = .user_override, .risk = .none, .warning = null, .explanation = "spill disabled by user override", .ok = true };
            return .{ .mode = .off, .origin = .user_override, .reason = .spill_unsupported_backend, .risk = .unsupported_backend, .warning = "refused spill: backend keeps no prompt states on disk", .explanation = "spill refused: backend keeps no prompt states on disk", .ok = false };
        }
        return .{ .mode = .off, .origin = .auto, .reason = .spill_unsupported_backend, .risk = .unsupported_backend, .warning = null, .explanation = "spill disabled: backend keeps no prompt states on disk", .ok = true };
    }
    if (hw.spill_fs_is_tmpfs) {
        return .{ .mode = .off, .origin = .auto, .reason = .spill_refused_tmpfs, .risk = .tmpfs_ram_backed, .warning = "refused tmpfs spill: RAM-backed filesystem risks OOM on unified memory", .explanation = "spill disabled: target path is tmpfs (RAM-backed); use a local SSD", .ok = true };
    }
    if (overrides.explicit_spill) |req| {
        if (req == .off) return .{ .mode = .off, .origin = .user_override, .reason = .user_override, .risk = .none, .warning = null, .explanation = "spill disabled by user override", .ok = true };
        if (hw.spill_disk_is_slow) return .{ .mode = .ssd, .origin = .user_override, .reason = .user_override, .risk = .slow_disk, .warning = "slow or network spill disk may stall prefix cache reads", .explanation = "spill enabled by user override on slow disk", .ok = true };
        return .{ .mode = .ssd, .origin = .user_override, .reason = .user_override, .risk = .none, .warning = null, .explanation = "ssd spill enabled by user override", .ok = true };
    }
    if (!fits) return .{ .mode = .off, .origin = .auto, .reason = .spill_off_unfit, .risk = .none, .warning = null, .explanation = "spill disabled: model does not fit in usable memory", .ok = true };
    if (hw.spill_disk_is_slow) return .{ .mode = .off, .origin = .auto, .reason = .spill_off_slow_disk, .risk = .slow_disk, .warning = "spill disabled: slow or network disk detected; point spill to a local SSD", .explanation = "spill disabled: slow or network storage would stall prefix reuse", .ok = true };
    if (!hw.spill_dir_configured) return .{ .mode = .off, .origin = .auto, .reason = .spill_off_no_dir, .risk = .unconfigured, .warning = null, .explanation = "spill disabled: no local SSD spill directory configured", .ok = true };
    return .{ .mode = .ssd, .origin = .auto, .reason = .spill_ssd_local, .risk = .none, .warning = null, .explanation = "ssd spill enabled: verified non-tmpfs local SSD extends prefix cache", .ok = true };
}

/// Computes deterministic, memory-safe, bit-exact serving defaults for the given hardware, model, and overrides.
pub fn plan(hw: HardwareProfile, model: ModelProfile, overrides: UserOverrides) Plan {
    const mem = usableMemoryBytes(hw);
    const usable = mem.usable;
    const bounds = contextBounds(hw, model);
    const zero_parallel = overrides.explicit_parallel != null and overrides.explicit_parallel.? == 0;
    const required_streams: u64 = if (overrides.explicit_parallel) |req| @max(@as(u64, 1), req) else 1;
    const draft_ctx = if (overrides.explicit_context) |c| (if (c == 0) bounds.trained else c) else bounds.target;
    const required_kv = streamsTotalBytes(model, @max(1, draft_ctx), required_streams);

    const prelim_headroom = usable -| addSat(model.weights_bytes, model.scratch_fixed_bytes);
    var prefill = choosePrefillChunk(hw, overrides, @max(1, draft_ctx), prelim_headroom);
    if (overrides.explicit_prefill_chunk == null and model.scratch_per_row_bytes > 0) {
        while (prefill.chunk > 128 and addSat(addSat(model.weights_bytes, workspaceBytes(hw, model, usable, prefill.chunk)), required_kv) > usable) {
            prefill.chunk = @max(@as(u32, 128), prefill.chunk / 2);
            prefill.reason = .prefill_memory_capped;
        }
    }

    const workspace = workspaceBytes(hw, model, usable, prefill.chunk);
    const base_no_draft = addSat(model.weights_bytes, workspace);
    const draft = chooseDrafts(hw, model, overrides, usable, base_no_draft, required_kv, zero_parallel);
    const base_footprint = addSat(base_no_draft, draft.mem_bytes);
    const ctx = chooseContext(model, bounds, overrides, usable, base_footprint, required_streams);
    if (overrides.explicit_prefill_chunk == null and prefill.chunk > ctx.context) {
        prefill.chunk = @max(@min(ctx.context, 64), ctx.context);
    }

    const b_ctx = backendMaxContext(hw.backend);
    const ctx_within_max = (model.max_context == 0 or ctx.context <= model.max_context) and (b_ctx == 0 or ctx.context <= b_ctx);
    const per_stream = perStreamBytes(model, ctx.context);
    const kv_headroom = usable -| base_footprint;
    const hw_cap = hardwareLaneCap(hw);
    const effective_cap = if (model.max_model_lanes > 0) @min(hw_cap, model.max_model_lanes) else hw_cap;
    const b_lanes = backendMaxLanes(hw.backend);
    const cache_allowed = backendSupportsPromptCache(hw.backend);

    var parallel: u32 = 1;
    var parallel_origin: DecisionOrigin = .auto;
    var parallel_reason: ReasonCode = .fits_kv_headroom;
    var prompt_cache_bytes: u64 = 0;
    var fits = false;

    if (overrides.explicit_parallel) |req| {
        parallel = req;
        parallel_origin = .user_override;
        parallel_reason = .user_override;
        const needed = addSat(base_footprint, streamsTotalBytes(model, ctx.context, req));
        const lanes_ok = req > 0 and (b_lanes == 0 or req <= b_lanes);
        fits = lanes_ok and draft.ok and ctx_within_max and usable > 0 and needed <= usable;
        prompt_cache_bytes = if (fits and cache_allowed) @min(32 * GiB, pctOf(usable -| needed, 50)) else 0;
    } else {
        const raw_streams = maxStreamsFor(model, ctx.context, kv_headroom, effective_cap);
        if (draft.ok and ctx_within_max and usable > 0 and base_footprint <= usable and raw_streams >= 1) {
            fits = true;
            const cache_reserve = if (cache_allowed and raw_streams >= 4 and kv_headroom >= 4 * GiB) @min(32 * GiB, pctOf(kv_headroom, 25)) else 0;
            const stream_budget = kv_headroom -| cache_reserve;
            const budgeted = maxStreamsFor(model, ctx.context, stream_budget, effective_cap);
            parallel = @max(1, budgeted);
            const uncapped = maxStreamsFor(model, ctx.context, stream_budget, std.math.maxInt(u32));
            if (parallel == 1 and effective_cap > 1) {
                parallel_reason = .tight_memory_single_stream;
            } else if (uncapped > effective_cap or (effective_cap == 1 and parallel == 1)) {
                parallel_reason = if (model.max_model_lanes > 0 and model.max_model_lanes <= hw_cap) .model_lane_cap else .hardware_lane_cap;
            } else {
                parallel_reason = .fits_kv_headroom;
            }
            const used_streams = streamsTotalBytes(model, ctx.context, parallel);
            prompt_cache_bytes = if (cache_allowed) @min(32 * GiB, kv_headroom -| used_streams) else 0;
        } else {
            fits = false;
            parallel = 1;
            parallel_reason = .tight_memory_single_stream;
            prompt_cache_bytes = 0;
        }
    }

    if (overrides.explicit_prefill_chunk) |req| if (req == 0) {
        fits = false;
    };
    const spill = chooseSpill(hw, overrides, fits);
    if (!spill.ok) fits = false;
    const total_used = addSat(addSat(base_footprint, streamsTotalBytes(model, ctx.context, parallel)), prompt_cache_bytes);

    return .{ .fits = fits, .parallel = parallel, .context = ctx.context, .drafts = draft.mode, .draft_steps = draftStepsFor(draft.mode), .prefill_chunk = prefill.chunk, .spill = spill.mode, .spill_risk = spill.risk, .spill_warning = spill.warning, .prompt_cache_bytes = prompt_cache_bytes, .usable_mem_bytes = usable, .reserved_headroom_bytes = mem.reserved, .estimated_footprint_bytes = total_used, .kv_headroom_bytes = kv_headroom, .per_stream_bytes = per_stream, .parallel_origin = parallel_origin, .context_origin = ctx.origin, .drafts_origin = draft.origin, .prefill_chunk_origin = prefill.origin, .spill_origin = spill.origin, .parallel_reason = parallel_reason, .context_reason = ctx.reason, .drafts_reason = draft.reason, .prefill_chunk_reason = prefill.reason, .spill_reason = spill.reason, .drafts_explanation = draft.explanation, .spill_explanation = spill.explanation };
}

/// Writes the concise 1-line summary of chosen auto-defaults.
pub fn formatSummary(p: Plan, writer: *std.Io.Writer) !void {
    try writer.print("auto: parallel={d}, context={d}, drafts={s}, prefill_chunk={d}, spill={s}", .{ p.parallel, p.context, @tagName(p.drafts), p.prefill_chunk, @tagName(p.spill) });
    if (!p.fits) try writer.writeAll(" [unfit]");
}

/// Writes a multi-line explanation showing every chosen setting, origin, reason, and safety warning.
pub fn formatExplain(p: Plan, writer: *std.Io.Writer) !void {
    try formatSummary(p, writer);
    try writer.print("\n  exactness: {s} (kv={s})\n", .{ @tagName(p.exactness), p.kv_precision });
    try writer.print("  parallel: {d} ({s}, {s})\n", .{ p.parallel, @tagName(p.parallel_origin), @tagName(p.parallel_reason) });
    try writer.print("  context: {d} ({s}, {s})\n", .{ p.context, @tagName(p.context_origin), @tagName(p.context_reason) });
    try writer.print("  drafts: {s} ({s}) - {s}\n", .{ @tagName(p.drafts), @tagName(p.drafts_origin), p.drafts_explanation });
    try writer.print("  prefill_chunk: {d} ({s}, {s})\n", .{ p.prefill_chunk, @tagName(p.prefill_chunk_origin), @tagName(p.prefill_chunk_reason) });
    try writer.print("  spill: {s} ({s}) - {s}\n", .{ @tagName(p.spill), @tagName(p.spill_origin), p.spill_explanation });
    if (p.spill_warning) |warn| try writer.print("  warning: {s}\n", .{warn});
}

/// Serializes the full plan as machine-readable JSON for CLI, server, Web UI, and desktop app consumers.
pub fn writeJson(p: Plan, writer: *std.Io.Writer) !void {
    var summary_buf: [192]u8 = undefined;
    var summary_w: std.Io.Writer = .fixed(&summary_buf);
    try formatSummary(p, &summary_w);
    const payload = .{
        .schema = @as(u32, 1),
        .fits = p.fits,
        .exactness = @tagName(p.exactness),
        .kv_precision = p.kv_precision,
        .summary = summary_w.buffered(),
        .settings = .{ .parallel = p.parallel, .context = p.context, .drafts = @tagName(p.drafts), .draft_steps = p.draft_steps, .prefill_chunk = p.prefill_chunk, .spill = @tagName(p.spill), .prompt_cache_bytes = p.prompt_cache_bytes },
        .memory = .{ .usable_mem_bytes = p.usable_mem_bytes, .reserved_headroom_bytes = p.reserved_headroom_bytes, .estimated_footprint_bytes = p.estimated_footprint_bytes, .kv_headroom_bytes = p.kv_headroom_bytes, .per_stream_bytes = p.per_stream_bytes },
        .origins = .{ .parallel = @tagName(p.parallel_origin), .context = @tagName(p.context_origin), .drafts = @tagName(p.drafts_origin), .prefill_chunk = @tagName(p.prefill_chunk_origin), .spill = @tagName(p.spill_origin) },
        .reasons = .{ .parallel = @tagName(p.parallel_reason), .context = @tagName(p.context_reason), .drafts = @tagName(p.drafts_reason), .prefill_chunk = @tagName(p.prefill_chunk_reason), .spill = @tagName(p.spill_reason), .drafts_detail = p.drafts_explanation, .spill_detail = p.spill_explanation },
        .spill_risk = @tagName(p.spill_risk),
        .spill_warning = p.spill_warning,
    };
    try std.json.Stringify.value(payload, .{}, writer);
}

pub fn toJsonAlloc(a: std.mem.Allocator, p: Plan) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try writeJson(p, &out.writer);
    return out.toOwnedSlice();
}

test {
    _ = @import("auto_serve_defaults_test.zig");
}
