//! Opt-in Metal 4 NAX GQA=16 multi-row KV-sharing Split-K attention planner and encoder for Muse Glimmer 1.5 EXL3.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const round = @import("round.zig");

const Ref = store.Ref;

pub const env_name = "TF_MUSE_GLIMMER_NAX_TREE_ATTN";
pub const refusal_message = "Muse Glimmer 1.5: TF_MUSE_GLIMMER_NAX_TREE_ATTN=1 requires a Metal 4 GPU with tensor units (M5+), an EXL3 GQA=16 head_dim=128 checkpoint, and loaded NAX attention pipelines";
pub const tree_min_k_len: u32 = 1024;
pub const tree_max_rows: u32 = 32;
pub const threads_per_group: u32 = 64;

pub const Plan = struct {
    pipe: mtl.Pipeline,
    splits: u32,
    tg_y: u32,
};

pub const Pipelines = struct {
    tree_attn_nax: ?mtl.Pipeline = null,
    attn_nax: ?mtl.Pipeline = null,
    enabled: bool = false,

    /// Loads Metal 4 NAX pipelines when tensor units are present; keeps opt-in dispatch disabled by default.
    pub fn init(dev: mtl.Device, lib: mtl.Library) Pipelines {
        if (!dev.tensorUnits()) return .{};
        const tree_p = mtl.Pipeline.init(dev, lib, "mg_tree_attn_nax_split", false) catch return .{};
        const lin_p = mtl.Pipeline.init(dev, lib, "mg_attn_nax_split", false) catch {
            tree_p.deinit();
            return .{};
        };
        return .{ .tree_attn_nax = tree_p, .attn_nax = lin_p, .enabled = false };
    }

    pub fn deinit(p: *const Pipelines) void {
        if (p.attn_nax) |pp| pp.deinit();
        if (p.tree_attn_nax) |pp| pp.deinit();
    }

    pub fn ready(p: *const Pipelines) bool {
        return p.tree_attn_nax != null and p.attn_nax != null;
    }

    /// Validates hardware, checkpoint, geometry, and pipeline readiness before activating the opt-in path.
    pub fn enable(p: *Pipelines, tensor_units: bool, has_exl3: bool, c: config.Config) error{UnsupportedNaxTreeAttn}!void {
        if (!tensor_units or !has_exl3 or !geometrySupported(c.n_heads, c.n_kv, c.head_dim) or !p.ready()) {
            return error.UnsupportedNaxTreeAttn;
        }
        p.enabled = true;
    }

    /// Single-source-of-truth dispatch & split planner; returns null whenever default-off or outside envelope.
    pub fn plan(
        p: *const Pipelines,
        is_tree: bool,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        ring_mask: u32,
        rows: u32,
        k_len: u32,
    ) ?Plan {
        if (!p.enabled) return null;
        if (!geometrySupported(n_heads, n_kv, head_dim)) return null;
        if (ring_mask != 0 and (ring_mask < 63 or ((ring_mask + 1) & ring_mask) != 0)) return null;
        if (rows == 0 or rows > round.logits_rows_max or k_len == 0) return null;
        if (is_tree) {
            if (rows > tree_max_rows or k_len < tree_min_k_len) return null;
            const pipe = p.tree_attn_nax orelse return null;
            const max_sp: u32 = (round.logits_rows_max * round.max_splits) / rows;
            const want_sp: u32 = if (k_len > 4096 and rows <= 16) 32 else round.max_splits;
            return .{ .pipe = pipe, .splits = @max(@as(u32, 1), @min(want_sp, max_sp)), .tg_y = (rows + 1) / 2 };
        }
        // Linear mode omits a k_len cutoff and uses batch-invariant splits so solo == concurrent bit-for-bit.
        const pipe = p.attn_nax orelse return null;
        const splits: u32 = if (ring_mask == 0) round.max_splits else 4;
        return .{ .pipe = pipe, .splits = splits, .tg_y = (rows + 1) / 2 };
    }

    pub fn encodeSplit(
        pl: Plan,
        e: mtl.ComputeEncoder,
        q: Ref,
        k_cache: Ref,
        v_cache: Ref,
        meta: Ref,
        part_o: Ref,
        part_m: Ref,
        part_l: Ref,
        args: anytype,
        n_kv: u32,
    ) void {
        e.setPipeline(pl.pipe);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(meta.buf, meta.off, 3);
        e.setBuffer(part_o.buf, part_o.off, 4);
        e.setBuffer(part_m.buf, part_m.off, 5);
        e.setBuffer(part_l.buf, part_l.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(n_kv, pl.tg_y, pl.splits), mtl.Size.of(threads_per_group, 1, 1));
    }
};

pub fn geometrySupported(n_heads: u32, n_kv: u32, head_dim: u32) bool {
    return n_kv != 0 and n_heads == n_kv * 16 and head_dim == 128;
}

/// Validates and activates opt-in NAX attention on an optional fused EXL3 pipeline set.
pub fn enableOnFuse(
    want: bool,
    fuse_opt: anytype,
    tensor_units: bool,
    has_exl3: bool,
    c: config.Config,
    problem: *[]const u8,
) error{UnsupportedNaxTreeAttn}!void {
    if (!want) return;
    if (fuse_opt.*) |*fp| {
        fp.nax_attn.enable(tensor_units, has_exl3, c) catch |err| {
            problem.* = refusal_message;
            return err;
        };
        return;
    }
    problem.* = refusal_message;
    return error.UnsupportedNaxTreeAttn;
}

/// Validates startup opt-in preconditions before weight mapping; populates problem on refusal.
pub fn checkStartup(
    want: bool,
    has_gguf: bool,
    c: config.Config,
    tensor_units: bool,
    nax_ready: bool,
    problem: *[]const u8,
) error{UnsupportedNaxTreeAttn}!void {
    if (!want) return;
    if (has_gguf or c.quant != .exl3 or !tensor_units or !geometrySupported(c.n_heads, c.n_kv, c.head_dim) or !nax_ready) {
        problem.* = refusal_message;
        return error.UnsupportedNaxTreeAttn;
    }
}

/// Policy label for EXL3 serving when opt-in non-exact Metal 4 NAX tree/linear attention is active.
pub fn policyText(has_drafter: bool, has_vision: bool) []const u8 {
    if (has_drafter and has_vision)
        return "Muse Glimmer 1.5 native Metal (EXL3 NAX weights, opt-in non-exact NAX GQA=16 tree/linear attention, DFlash-2 drafting, vision + video)";
    if (has_drafter)
        return "Muse Glimmer 1.5 native Metal (EXL3 NAX weights, opt-in non-exact NAX GQA=16 tree/linear attention, DFlash-2 drafting)";
    if (has_vision)
        return "Muse Glimmer 1.5 native Metal (EXL3 NAX weights, opt-in non-exact NAX GQA=16 tree/linear attention, vision + video)";
    return "Muse Glimmer 1.5 native Metal (EXL3 NAX weights, opt-in non-exact NAX GQA=16 tree/linear attention)";
}
