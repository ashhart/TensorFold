//! Opt-in Intel Arc Pro B70 / Xe2 lossless split-KV FlashAttention decode wiring for Nemotron XPU.
const std = @import("std");
const environment = @import("sys").environment;
const xpu = @import("xpu");
const cfgm = @import("xpu_config.zig");

const rt = xpu.rt;
const b70 = xpu.b70_flash_attn;
const Buf = rt.Buffer;

pub const env_name = "TF_XPU_B70_FLASH_ATTN";

/// Two-pass Level Zero kernel handles for the Xe2/B70 split-KV FlashAttention decode image.
pub const Kernels = struct {
    partial: rt.Kernel,
    merge: rt.Kernel,
};

/// Device buffers supplied by Nemotron's decode or window attention site.
pub const Scratch = struct {
    q: Buf,
    kc: Buf,
    vc: Buf,
    out: Buf,
    po: Buf,
    pm: Buf,
    pl: Buf,
};

/// Whether the B70 FlashAttention path ran or fell back cleanly to stock attention.
pub const Outcome = enum { b70, fallback };

/// Parses TF_XPU_B70_FLASH_ATTN: unset or "0" is false, "1" is true, any other text is refused by name.
pub fn flagFromRaw(raw: ?[]const u8) environment.Error!bool {
    return environment.value(bool, env_name, raw, false);
}

/// Reads TF_XPU_B70_FLASH_ATTN from the process environment with strict named refusal on invalid values.
pub fn readFlag() environment.Error!bool {
    return flagFromRaw(environment.rawText(env_name));
}

/// Returns true iff Nemotron's head geometry is supported by the lossless Xe2/B70 split-KV kernel.
pub fn eligibleGeometry(cfg: cfgm.Config) bool {
    if (cfg.head_dim != 64 and cfg.head_dim != 128 and cfg.head_dim != 256) return false;
    if (cfg.num_key_value_heads == 0 or cfg.num_attention_heads == 0) return false;
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) return false;
    const gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
    return gqa >= 1 and gqa <= b70.max_gqa;
}

/// Loads the B70 FlashAttention kernels from the embedded SPIR-V image only when opted in and eligible.
pub fn loadPair(r: *rt.Runtime, cfg: cfgm.Config, enabled: bool) !?Kernels {
    return loadPairWithSpv(r, cfg, xpu.kernels.b70_flash_attn_decode, enabled);
}

/// Loads the B70 FlashAttention kernels from `spv`; returns null with zero driver calls when disabled.
pub fn loadPairWithSpv(r: *rt.Runtime, cfg: cfgm.Config, spv: []const u8, enabled: bool) !?Kernels {
    if (!enabled) return null;
    if (!eligibleGeometry(cfg) or spv.len == 0) return null;
    const gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
    var mod = try r.module(spv);
    const partial = try mod.kernel("b70_flash_attn_partial", .{ b70.xe2_subgroup_size * gqa, 1, 1 });
    const merge = try mod.kernel("b70_flash_attn_merge", .{ b70.xe2_subgroup_size, 1, 1 });
    return .{ .partial = partial, .merge = merge };
}

/// Builds a validated B70 split-KV decode plan bounded by Nemotron's existing partial scratch buffers.
pub fn planFor(cfg: cfgm.Config, cap: u32, kv_len: u32, rows: u32, scale: f32, s: Scratch) b70.Error!b70.Plan {
    const avail_scratch = s.po.len +| s.pm.len +| s.pl.len;
    return b70.planDecode(.{
        .kv_len = kv_len,
        .rows = rows,
        .nq = cfg.num_attention_heads,
        .nkv = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .ring = cap,
        .window = 0,
        .kv_fmt = .bf16,
        .scale = scale,
        .scratch_budget_bytes = @min(b70.default_scratch_budget, avail_scratch),
    });
}

/// Converts Nemotron Level Zero buffer handles into validated B70 buffer descriptors.
pub fn buffersFrom(s: Scratch) b70.Buffers {
    return .{
        .q = addrOf(s.q),
        .q_bytes = s.q.len,
        .kc = addrOf(s.kc),
        .kc_bytes = s.kc.len,
        .vc = addrOf(s.vc),
        .vc_bytes = s.vc.len,
        .out = addrOf(s.out),
        .out_bytes = s.out.len,
        .po = addrOf(s.po),
        .po_bytes = s.po.len,
        .pm = addrOf(s.pm),
        .pm_bytes = s.pm.len,
        .pl = addrOf(s.pl),
        .pl_bytes = s.pl.len,
    };
}

fn addrOf(b: Buf) u64 {
    return if (b.ptr) |p| @intFromPtr(p) else 0;
}

/// Dispatches one decode row through xpu.b70_flash_attn.Pair when opted in and eligible.
pub fn dispatch(
    r: *rt.Runtime,
    kernels: ?*Kernels,
    cfg: cfgm.Config,
    cap: u32,
    kv_len: u32,
    scale: f32,
    enabled: bool,
    s: Scratch,
) !Outcome {
    return dispatchRows(r, kernels, cfg, cap, kv_len, 1, scale, enabled, s);
}

/// Dispatches `rows` causal decode rows through xpu.b70_flash_attn.Pair when opted in and eligible.
pub fn dispatchRows(
    r: *rt.Runtime,
    kernels: ?*Kernels,
    cfg: cfgm.Config,
    cap: u32,
    kv_len: u32,
    rows: u32,
    scale: f32,
    enabled: bool,
    s: Scratch,
) !Outcome {
    if (!enabled) return .fallback;
    const k = kernels orelse return .fallback;
    const plan = planFor(cfg, cap, kv_len, rows, scale, s) catch |err| switch (err) {
        error.UnsupportedHeadDim,
        error.InvalidHeadGeometry,
        error.ContextTooLong,
        error.TooManyRows,
        error.RingTooSmall,
        error.ScratchBudgetExceeded,
        => return .fallback,
        else => return err,
    };
    const bufs = buffersFrom(s);
    b70.validateBuffers(plan, bufs) catch |err| switch (err) {
        error.UnalignedAddress, error.BufferTooSmall => return .fallback,
        else => return err,
    };
    const pair: b70.Pair = .{ .r = r, .partial = &k.partial, .merge = &k.merge };
    try pair.run(plan, bufs);
    return .b70;
}
