//! Opt-in adaptive exact-BF16 QSA Split-K (16/32/64 splits) planner, device profile, and Metal encoder.
const std = @import("std");

pub const env_name = "TF_QWEN4_QSA_SPLITK_ADAPT";
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/qsa_splitk_adapt.metal");
pub const parts_name = "qwen4_qsa_splitk_parts";
pub const merge_name = "qwen4_qsa_splitk_merge";
pub const parts_threads: u32 = 256;
pub const parts_tg_memory: u32 = 0;
pub const merge_threads: u32 = 256;
pub const merge_tg_memory: u32 = 0;
pub const head_dim: u32 = 256;
pub const logical_parts: u32 = 16;
pub const sgs_per_part: u32 = 8;
pub const canonical_slots: u32 = logical_parts * sgs_per_part;
pub const default_parts: u32 = 16;
pub const wide_parts_32: u32 = 32;
pub const wide_parts_64: u32 = 64;
pub const max_parts: u32 = 64;
pub const max_adapt_rows: usize = 16;

/// Whether this process opted into adaptive QSA Split-K (default off; malformed text refused).
pub fn requested() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Strict parser for TF_QWEN4_QSA_SPLITK_ADAPT used by unit tests without mutating process environment.
pub fn parseRequested(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, env_name, raw, false);
}

pub const KvFormat = enum { bf16, fp16, kv8_lossy_rejected };

/// Hard exactness gate: QSA split-K admits BF16 KV cache only; FP16 and lossy KV8 are rejected fail-closed.
pub fn admitKvFormat(fmt: KvFormat) !void {
    return switch (fmt) {
        .bf16 => {},
        .fp16 => error.Qwen4UnsupportedKvFormat,
        .kv8_lossy_rejected => error.Qwen4LossyKvRejected,
    };
}

pub const SplitkArgs = extern struct {
    rows: u32,
    heads: u32,
    kv: u32,
    parts: u32,
    ids_stride: u32,
    capacity: u32,
    proj_w: u32,
    round_mid: u32,
    scale: f32,
    apply_gate: u32,
};

comptime {
    if (@sizeOf(SplitkArgs) != 40) @compileError("SplitkArgs ABI size mismatch");
    if (@offsetOf(SplitkArgs, "scale") != 32) @compileError("SplitkArgs.scale offset mismatch");
    if (@offsetOf(SplitkArgs, "apply_gate") != 36) @compileError("SplitkArgs.apply_gate offset mismatch");
}

pub const GpuProfile = struct {
    gpu_cores: u32 = 0,
    pub const unknown: GpuProfile = .{ .gpu_cores = 0 };
    pub const m_base: GpuProfile = .{ .gpu_cores = 10 };
    pub const m_pro: GpuProfile = .{ .gpu_cores = 20 };
    pub const m5_max: GpuProfile = .{ .gpu_cores = 40 };
    pub const m3_ultra: GpuProfile = .{ .gpu_cores = 60 };
    pub const m5_ultra: GpuProfile = .{ .gpu_cores = 80 };

    pub fn fromDeviceName(dev_name: []const u8) GpuProfile {
        if (std.mem.indexOf(u8, dev_name, "Apple M") == null) return unknown;
        if (std.mem.indexOf(u8, dev_name, " Ultra") != null) {
            if (std.mem.indexOf(u8, dev_name, "M5") != null or std.mem.indexOf(u8, dev_name, "M4") != null) return m5_ultra;
            return m3_ultra;
        }
        if (std.mem.indexOf(u8, dev_name, " Max") != null) return m5_max;
        if (std.mem.indexOf(u8, dev_name, " Pro") != null) return m_pro;
        return m_base;
    }

    /// Reads actual hardware GPU core count via `device.gpuCores()` first; falls back to Apple Silicon chip tier.
    pub fn detect(device: anytype) GpuProfile {
        const D = @TypeOf(device);
        if (comptime @hasDecl(D, "gpuCores")) {
            const c = device.gpuCores();
            if (c > 0) return .{ .gpu_cores = c };
        }
        if (comptime @hasDecl(D, "name")) {
            const raw = device.name();
            const span: []const u8 = if (@TypeOf(raw) == [*:0]const u8) std.mem.span(raw) else raw;
            return fromDeviceName(span);
        }
        return unknown;
    }
};

pub const PlanRequest = struct {
    enabled: bool,
    kv_format: KvFormat = .bf16,
    gpu: GpuProfile = .unknown,
    rows: u32,
    heads: u32,
    kv: u32,
    max_keys: u32,
    ids_stride: u32,
    capacity: u32,
    proj_w: u32 = 0,
    round_mid: bool = false,
    scale: f32 = 0.0625,
    apply_gate: bool = false,
    max_po_bytes: ?usize = null,
    max_pm_bytes: ?usize = null,
};

/// Deterministic split count selection for BF16 KV tails (16 default; 32/64 on wide Apple Silicon when opted in).
pub fn selectParts(enabled: bool, gpu_cores: u32, rows: u32, max_keys: u32) u32 {
    if (!enabled or max_keys < 512 or gpu_cores == 0) return default_parts;
    if (max_keys >= 1536 and gpu_cores >= 32 and (rows <= 8 or gpu_cores >= 60)) return wide_parts_64;
    return wide_parts_32;
}

/// Active threadgroup width for a valid split count (256 for 16, 128 for 32, 64 for 64).
pub fn threadsForParts(parts: u32) !u32 {
    return switch (parts) {
        default_parts => 256,
        wide_parts_32 => 128,
        wide_parts_64 => 64,
        else => error.Qwen4SplitkShape,
    };
}

pub const ScratchLayout = enum { legacy_16, canonical_128 };

/// Storage slot count per (row, head) in PO/PM (16 for legacy fixed-16; 128 canonical 16x8 SG slots for adaptive).
pub fn storageSlots(parts: u32) u32 {
    return if (parts > default_parts) canonical_slots else default_parts;
}

fn slotBytes(rows: u32, heads: u32, slots: u32, elem_bytes: usize) !usize {
    const rh = try std.math.mul(usize, rows, heads);
    return std.math.mul(usize, try std.math.mul(usize, rh, slots), elem_bytes);
}

pub fn poBytes(rows: u32, heads: u32, parts: u32) !usize {
    return slotBytes(rows, heads, storageSlots(parts), @as(usize, head_dim) * @sizeOf(f32));
}

pub fn pmBytes(rows: u32, heads: u32, parts: u32) !usize {
    return slotBytes(rows, heads, storageSlots(parts), 2 * @sizeOf(f32));
}

pub fn canonicalPoBytes(rows: u32, heads: u32) !usize {
    return slotBytes(rows, heads, canonical_slots, @as(usize, head_dim) * @sizeOf(f32));
}

pub fn canonicalPmBytes(rows: u32, heads: u32) !usize {
    return slotBytes(rows, heads, canonical_slots, 2 * @sizeOf(f32));
}

pub const SplitkPlan = struct {
    kv_format: KvFormat = .bf16,
    scratch_layout: ScratchLayout = .legacy_16,
    parts: u32,
    parts_tg_threads: u32,
    po_bytes: usize,
    pm_bytes: usize,
    args: SplitkArgs,

    pub fn init(req: PlanRequest) !SplitkPlan {
        try admitKvFormat(req.kv_format);
        if (req.rows == 0 or req.heads == 0 or req.kv == 0 or req.heads < req.kv or (req.heads % req.kv) != 0) return error.Qwen4SplitkShape;
        if (req.capacity == 0 or !std.math.isFinite(req.scale) or req.scale <= 0.0) return error.Qwen4SplitkShape;
        if (req.apply_gate and req.proj_w < (2 * req.heads) * head_dim) return error.Qwen4SplitkShape;
        var parts = selectParts(req.enabled, req.gpu.gpu_cores, req.rows, req.max_keys);
        var po = try poBytes(req.rows, req.heads, parts);
        var pm = try pmBytes(req.rows, req.heads, parts);
        while (true) {
            const po_ok = if (req.max_po_bytes) |cap| po <= cap else true;
            const pm_ok = if (req.max_pm_bytes) |cap| pm <= cap else true;
            if (po_ok and pm_ok) break;
            if (parts > default_parts) {
                parts = default_parts;
            } else return error.Qwen4SplitkScratchTooSmall;
            po = try poBytes(req.rows, req.heads, parts);
            pm = try pmBytes(req.rows, req.heads, parts);
        }
        return .{
            .kv_format = req.kv_format,
            .scratch_layout = if (parts > default_parts) .canonical_128 else .legacy_16,
            .parts = parts,
            .parts_tg_threads = try threadsForParts(parts),
            .po_bytes = po,
            .pm_bytes = pm,
            .args = .{
                .rows = req.rows,
                .heads = req.heads,
                .kv = req.kv,
                .parts = parts,
                .ids_stride = req.ids_stride,
                .capacity = req.capacity,
                .proj_w = req.proj_w,
                .round_mid = @intFromBool(req.round_mid),
                .scale = req.scale,
                .apply_gate = @intFromBool(req.apply_gate),
            },
        };
    }
};

pub fn Pipes(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: M.Buffer, offset: usize = 0 };
        pub const Buffers = struct { q: Buf, kc: Buf, vc: Buf, ids: Buf, nk: Buf, sparse: Buf, po: Buf, pm: Buf, gp: Buf, out: Buf };

        parts_pipe: M.Pipeline = undefined,
        merge_pipe: M.Pipeline = undefined,
        has_parts: bool = false,
        has_merge: bool = false,

        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{};
            errdefer out.deinit();
            out.parts_pipe = try M.Pipeline.init(device, lib, parts_name, false);
            out.has_parts = true;
            if (out.parts_pipe.simdWidth() != 32 or out.parts_pipe.maxThreads() < parts_threads) return error.Qwen4AttentionThreads;
            out.merge_pipe = try M.Pipeline.init(device, lib, merge_name, false);
            out.has_merge = true;
            if (out.merge_pipe.simdWidth() != 32 or out.merge_pipe.maxThreads() < merge_threads) return error.Qwen4AttentionThreads;
            return out;
        }

        pub fn deinit(self: *Self) void {
            if (self.has_merge) self.merge_pipe.deinit();
            if (self.has_parts) self.parts_pipe.deinit();
            self.* = .{};
        }

        pub fn encode(self: *const Self, enc: M.ComputeEncoder, plan: SplitkPlan, b: Buffers) !void {
            try admitKvFormat(plan.kv_format);
            if (plan.args.rows == 0 or plan.args.heads == 0 or plan.args.kv == 0 or plan.args.heads < plan.args.kv or (plan.args.heads % plan.args.kv) != 0 or plan.args.parts != plan.parts) return error.Qwen4SplitkShape;
            const tg_threads = try threadsForParts(plan.parts);
            const need_po = try canonicalPoBytes(plan.args.rows, plan.args.heads);
            const need_pm = try canonicalPmBytes(plan.args.rows, plan.args.heads);
            if (plan.scratch_layout != .canonical_128 or plan.po_bytes < need_po or plan.pm_bytes < need_pm) return error.Qwen4SplitkScratchTooSmall;
            if (comptime @hasDecl(M.Buffer, "length")) {
                if (b.po.offset > b.po.buffer.length() or b.po.buffer.length() - b.po.offset < need_po) return error.Qwen4SplitkScratchTooSmall;
                if (b.pm.offset > b.pm.buffer.length() or b.pm.buffer.length() - b.pm.offset < need_pm) return error.Qwen4SplitkScratchTooSmall;
            }
            if ((b.po.offset & 3) != 0 or (b.pm.offset & 3) != 0 or (b.ids.offset & 3) != 0) return error.Qwen4AttentionAlignment;
            enc.setPipeline(self.parts_pipe);
            const p_slots = [_]Buf{ b.q, b.kc, b.vc, b.ids, b.nk, b.sparse, b.po, b.pm };
            for (p_slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&plan.args), 8);
            enc.dispatchGroups(M.Size.of(plan.args.heads, plan.args.rows, plan.parts), M.Size.of(tg_threads, 1, 1));
            enc.barrier();
            enc.setPipeline(self.merge_pipe);
            const m_slots = [_]Buf{ b.po, b.pm, b.gp, b.out };
            for (m_slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&plan.args), 4);
            enc.dispatchGroups(M.Size.of(plan.args.heads, plan.args.rows, 1), M.Size.of(merge_threads, 1, 1));
            enc.barrier();
        }
    };
}
