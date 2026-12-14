//! Thor (sm_110a) Bit-Exact Rank-1 Journaled GDN RecoverSSM + Fused Keep/Shift + Batched Meta Kernels.
//!
//! Policy:
//!   - TF_THOR_GDN_RECOVER_SSM=0 -> disabled (reverts cleanly to legacy spare-state swap path)
//!   - TF_THOR_GDN_RECOVER_SSM=1 -> enabled (default ON on cc 11.0 with 16K/32V DeltaNet geometry)
//!   - TF_THOR_GDN_RECOVER_COMMIT=<N> -> commit pending journal rows in-place when np > N (default 12, clamped 1..40)
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
pub const GdnStateFmt = @import("cuda_seq_bytes.zig").GdnStateFmt;

pub const env = "TF_THOR_GDN_RECOVER_SSM";
pub const commit_env = "TF_THOR_GDN_RECOVER_COMMIT";
pub const v15_opt_env = "TF_THOR_V15_GDN_RECOVER_OPT";
pub const v15_store_above_env = "TF_THOR_V15_GDN_STORE_ABOVE";
pub const v15_master_env = "TF_THOR_V15";
pub const v16_opt_env = "TF_THOR_V16_RECOVER_OPT";
pub const v161_recover_64reg_env = "TF_THOR_V161_RECOVER_64REG";
pub const v163_recover_smem_env = "TF_THOR_V163_RECOVER_SMEM";
pub const v164_recover_fast_env = "TF_THOR_V164_RECOVER_FAST";
pub const capability: usize = 110;
/// Optimal Thor commit cadence (4): balances GDN DRAM writes vs replay compute across C1..C64 while 100% bit-exact.
pub const default_commit: u32 = 4;
/// V16-C2 default commit cadence (2): preserves proven C64 STORE_ABOVE=2 optimum when TF_THOR_V15_GDN_STORE_ABOVE is omitted
/// (never silently regressing -40.3 tok/s; safe with zero flushes for all verify depths 1..15: 2 + 2*16 = 34 <= 48).
pub const v16_default_commit: u32 = 2;
pub const max_lanes: usize = 64;

pub const FrontLane = extern struct {
    proj: u64 = 0,
    conv: u64 = 0,
    log: u64 = 0,
    ctl: u64 = 0,
    row0: c_int = 0,
    rows: c_int = 0,
};

pub const FrontLanes = extern struct {
    l: [max_lanes]FrontLane = @splat(.{}),
    n: c_int = 0,
};

pub const RecoverLane = extern struct {
    state: u64 = 0,
    log: u64 = 0,
    ctl: u64 = 0,
    row0: c_int = 0,
    rows: c_int = 0,
};

pub const RecoverLanes = extern struct {
    l: [max_lanes]RecoverLane = @splat(.{}),
    n: c_int = 0,
};

pub const KeepShiftLane = extern struct {
    proj: u64 = 0,
    conv: u64 = 0,
    keep_proj: u64 = 0,
    keep_hist: u64 = 0,
    rows: c_int = 0,
    _pad: c_int = 0,
};

pub const KeepShiftLanes = extern struct {
    l: [max_lanes]KeepShiftLane = @splat(.{}),
    n: c_int = 0,
};

pub const U32SetItem = extern struct {
    dst: u64 = 0,
    val: u32 = 0,
    _pad: u32 = 0,
};

pub const U32SetBatch = extern struct {
    item: [max_lanes]U32SetItem = @splat(.{}),
    n: c_int = 0,
};

pub const CopyU4Item = extern struct {
    dst: u64 = 0,
    src: u64 = 0,
    n_u4: c_int = 0,
    _pad: c_int = 0,
};

pub const CopyU4Batch = extern struct {
    item: [max_lanes]CopyU4Item = @splat(.{}),
    n: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(FrontLane) == 40 and @sizeOf(FrontLanes) == 2568);
    std.debug.assert(@sizeOf(RecoverLane) == 32 and @sizeOf(RecoverLanes) == 2056);
    std.debug.assert(@sizeOf(KeepShiftLane) == 40 and @sizeOf(KeepShiftLanes) == 2568);
    std.debug.assert(@sizeOf(U32SetItem) == 16 and @sizeOf(U32SetBatch) == 1032);
    std.debug.assert(@sizeOf(CopyU4Item) == 24 and @sizeOf(CopyU4Batch) == 1544);
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

fn isTrue(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// Default ON on Thor (cc 11.0); TF_THOR_GDN_RECOVER_SSM=0 disables cleanly.
pub fn wanted(explicit: ?[]const u8) bool {
    return !isFalse(explicit);
}

pub fn wantedEnv() bool {
    return wanted(envSlice(env));
}

/// V15-C4 quarter-warp RecoverSSM toggle: TF_THOR_V15_GDN_RECOVER_OPT=1 (or TF_THOR_V15=1 unless explicitly =0).
pub fn v15OptWanted(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| {
        if (isFalse(s)) return false;
        return isTrue(s);
    }
    return isTrue(master);
}

/// V16-C2 barrier-free warp-shuffle RecoverSSM + fused front/keep_shift + warp-only norm (`TF_THOR_V16_RECOVER_OPT=1`).
/// Strictly opt-in (default OFF -> 100% byte-identical V15.1 behavior).
pub fn v16OptWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.1-L4 64-reg / 50%-occupancy single-shuffle RecoverSSM (`TF_THOR_V161_RECOVER_64REG=1`).
/// Strictly opt-in (default OFF -> 100% Step-0 invariant; keeps `_v16` untouched for 1-flag A/B).
pub fn v161Recover64RegWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.3-L2c 64-reg / 50%-occupancy zero-shuffle SMEM `k/q` RecoverSSM (`TF_THOR_V163_RECOVER_SMEM=1`).
/// Strictly opt-in (default OFF -> 100% V16.1/V16.2 invariant; keeps `_v161` and `_v16` untouched for 1-flag A/B).
pub fn v163RecoverSmemWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.4-L2a 48-reg / 62.5%-occupancy packed-half2 & clamp-free RecoverSSM (`TF_THOR_V164_RECOVER_FAST=1`).
/// Strictly opt-in (default OFF -> 100% V16.3 invariant; keeps `_v163`, `_v161`, `_v16` untouched for 1-flag A/B).
pub fn v164RecoverFastWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// Pure symbol priority selector for compact FP16/BF16 RecoverSSM chain kernels (`v161 > v16 > v15 > base`).
pub fn chainSymbolFor(
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v161) return v161_sym;
    if (use_v16) return v16_sym;
    if (use_v15) return v15_sym;
    return base_sym;
}

/// Pure symbol priority selector including V16.3-L2c SMEM-0SHFL (`v163 > v161 > v16 > v15 > base`).
pub fn chainSymbolForV163(
    use_v163: bool,
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v163_sym: [:0]const u8,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v163) return v163_sym;
    return chainSymbolFor(use_v161, use_v16, use_v15, v161_sym, v16_sym, v15_sym, base_sym);
}

/// Pure symbol priority selector including V16.4-L2a 48-reg packed-half2 / clamp-free (`v164 > v163 > v161 > v16 > v15 > base`).
pub fn chainSymbolForV164(
    use_v164: bool,
    use_v163: bool,
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v164_sym: [:0]const u8,
    v163_sym: [:0]const u8,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v164) return v164_sym;
    return chainSymbolForV163(use_v163, use_v161, use_v16, use_v15, v163_sym, v161_sym, v16_sym, v15_sym, base_sym);
}

/// Exact worst-case journal ring occupancy `np + n` across consecutive rounds of width <= `max_window_rows`
/// before commit: `pending` after `keptLate` is at most `store_above + max_window_rows`, so the next round
/// accesses at most `store_above + 2 * max_window_rows` slots in the `parts.late_rows` (48) ring.
pub fn journalMaxOccupancy(store_above: u32, max_window_rows: u32) u32 {
    return store_above + 2 * max_window_rows;
}

/// True iff `store_above` never triggers an out-of-band `flushLate` and never wraps/overflows the `parts.late_rows` ring
/// under verify windows up to `max_window_rows` (for `store_above=2`: depth=6 -> 16 <= 48, depth=15 -> 34 <= 48).
pub fn journalWindowFitsNoFlush(store_above: u32, max_window_rows: u32) bool {
    return journalMaxOccupancy(store_above, max_window_rows) <= @as(u32, @intCast(parts.late_rows));
}

pub fn commitFrom(raw: ?[]const u8) u32 {
    const s = raw orelse return default_commit;
    const v = std.fmt.parseInt(u32, s, 10) catch return default_commit;
    return @max(@as(u32, 1), @min(@as(u32, @intCast(parts.late_rows - 8)), v));
}

/// V15-C4 store_above resolver: TF_THOR_V15_GDN_STORE_ABOVE overrides TF_THOR_GDN_RECOVER_COMMIT so kernel & host/device ctl match.
pub fn commitFromEnv(v15_override: ?[]const u8, legacy: ?[]const u8) u32 {
    if (v15_override) |s| {
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return @max(@as(u32, 1), @min(@as(u32, @intCast(parts.late_rows - 8)), v));
        } else |_| {}
    }
    return commitFrom(legacy);
}

/// V16-C2 store_above resolver: when `v16_opt=true` and neither override env is set, uses `v16_default_commit` (2);
/// when `v16_opt=false`, identical to `commitFromEnv` (4 default). Explicit `TF_THOR_V15_GDN_STORE_ABOVE` always wins.
pub fn commitFromEnvV16(v15_override: ?[]const u8, legacy: ?[]const u8, v16_opt: bool) u32 {
    if (v15_override != null or legacy != null or !v16_opt) {
        return commitFromEnv(v15_override, legacy);
    }
    return v16_default_commit;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

pub const RecoverSsm = struct {
    mod: cuda.Module,
    chain: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_keep_shift: cuda.Function,
    batch_u32_set: cuda.Function,
    batch_copy_u4: cuda.Function,
    lanes_front_dev: ?cuda.Function = null,
    lanes_chain_dev: ?cuda.Function = null,
    lanes_keep_shift_dev: ?cuda.Function = null,
    batch_u32_set_dev: ?cuda.Function = null,
    batch_copy_u4_dev: ?cuda.Function = null,
    batch_copy_bytes_dev: ?cuda.Function = null,
    chain_f16: ?cuda.Function = null,
    lanes_chain_f16: ?cuda.Function = null,
    lanes_chain_dev_f16: ?cuda.Function = null,
    chain_bf16: ?cuda.Function = null,
    lanes_chain_bf16: ?cuda.Function = null,
    lanes_chain_dev_bf16: ?cuda.Function = null,
    f32_to_f16: ?cuda.Function = null,
    f16_to_f32: ?cuda.Function = null,
    f32_to_bf16: ?cuda.Function = null,
    bf16_to_f32: ?cuda.Function = null,
    v16_opt: bool = false,
    v161_recover_64reg: bool = false,
    v163_recover_smem: bool = false,
    v164_recover_fast: bool = false,
    lanes_front_keep_shift_dev_v16: ?cuda.Function = null,
    gdn_norm_v16: ?cuda.Function = null,
    gdn_norm_v16_mx8: ?cuda.Function = null,
    store_above: u32,

    pub fn load(d: *const cuda.Driver) !?RecoverSsm {
        if (!wantedEnv()) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_lane.len == 0) return null;
        if ((try d.currentCapability()) != capability) return null;
        if (gdn.nk != 16 or gdn.nv != 32 or gdn.dk != 128 or gdn.dv != 128) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        const v15_opt = v15OptWanted(envSlice(v15_opt_env), envSlice(v15_master_env));
        const v16_opt = v16OptWanted(envSlice(v16_opt_env));
        const v161_64reg = v161Recover64RegWanted(envSlice(v161_recover_64reg_env));
        const v163_smem = v163RecoverSmemWanted(envSlice(v163_recover_smem_env));
        const v164_fast = v164RecoverFastWanted(envSlice(v164_recover_fast_env));
        const loadOpt = struct {
            fn get(m: cuda.Module, use_v164: bool, use_v163: bool, use_v161: bool, use_v16: bool, use_v15: bool, v164_sym: [:0]const u8, v163_sym: [:0]const u8, v161_sym: [:0]const u8, v16_sym: [:0]const u8, v15_sym: [:0]const u8, base_sym: [:0]const u8) ?cuda.Function {
                if (use_v164) {
                    if (m.function(v164_sym)) |f| return f else |_| {}
                }
                if (use_v163) {
                    if (m.function(v163_sym)) |f| return f else |_| {}
                }
                if (use_v161) {
                    if (m.function(v161_sym)) |f| return f else |_| {}
                }
                if (use_v16) {
                    if (m.function(v16_sym)) |f| return f else |_| {}
                }
                if (use_v15) {
                    if (m.function(v15_sym)) |f| return f else |_| {}
                }
                return m.function(base_sym) catch null;
            }
        }.get;
        return .{
            .mod = mod,
            .chain = mod.function("tf_thor_gdn_recover_chain_v32") catch return null,
            .lanes_front = mod.function("tf_thor_gdn_lanes_front_v32") catch return null,
            .lanes_chain = mod.function("tf_thor_gdn_recover_lanes_chain_v32") catch return null,
            .lanes_keep_shift = mod.function("tf_thor_gdn_lanes_keep_shift_v32") catch return null,
            .batch_u32_set = mod.function("tf_thor_batch_u32_set") catch return null,
            .batch_copy_u4 = mod.function("tf_thor_batch_copy_u4") catch return null,
            .lanes_front_dev = mod.function("tf_thor_gdn_lanes_front_dev_v32") catch null,
            .lanes_chain_dev = mod.function("tf_thor_gdn_recover_lanes_chain_dev_v32") catch null,
            .lanes_keep_shift_dev = mod.function("tf_thor_gdn_lanes_keep_shift_dev_v32") catch null,
            .batch_u32_set_dev = mod.function("tf_thor_batch_u32_set_dev") catch null,
            .batch_copy_u4_dev = mod.function("tf_thor_batch_copy_u4_dev") catch null,
            .batch_copy_bytes_dev = mod.function("tf_thor_batch_copy_bytes_dev") catch null,
            .chain_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_chain_v32_f16_v164", "tf_thor_gdn_recover_chain_v32_f16_v163", "tf_thor_gdn_recover_chain_v32_f16_v161", "tf_thor_gdn_recover_chain_v32_f16_v16", "tf_thor_gdn_recover_chain_v32_f16_v15", "tf_thor_gdn_recover_chain_v32_f16"),
            .lanes_chain_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_v32_f16_v164", "tf_thor_gdn_recover_lanes_chain_v32_f16_v163", "tf_thor_gdn_recover_lanes_chain_v32_f16_v161", "tf_thor_gdn_recover_lanes_chain_v32_f16_v16", "tf_thor_gdn_recover_lanes_chain_v32_f16_v15", "tf_thor_gdn_recover_lanes_chain_v32_f16"),
            .lanes_chain_dev_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v164", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16"),
            .chain_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_chain_v32_bf16_v164", "tf_thor_gdn_recover_chain_v32_bf16_v163", "tf_thor_gdn_recover_chain_v32_bf16_v161", "tf_thor_gdn_recover_chain_v32_bf16_v16", "tf_thor_gdn_recover_chain_v32_bf16_v15", "tf_thor_gdn_recover_chain_v32_bf16"),
            .lanes_chain_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_v32_bf16_v164", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v163", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v161", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v16", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v15", "tf_thor_gdn_recover_lanes_chain_v32_bf16"),
            .lanes_chain_dev_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v164", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v163", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v161", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v16", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v15", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16"),
            .f32_to_f16 = mod.function("tf_thor_gdn_state_f32_to_f16") catch null,
            .f16_to_f32 = mod.function("tf_thor_gdn_state_f16_to_f32") catch null,
            .f32_to_bf16 = mod.function("tf_thor_gdn_state_f32_to_bf16") catch null,
            .bf16_to_f32 = mod.function("tf_thor_gdn_state_bf16_to_f32") catch null,
            .v16_opt = v16_opt,
            .v161_recover_64reg = v161_64reg,
            .v163_recover_smem = v163_smem,
            .v164_recover_fast = v164_fast,
            .lanes_front_keep_shift_dev_v16 = if (v16_opt) (mod.function("tf_thor_gdn_lanes_front_keep_shift_dev_v32_v16") catch null) else null,
            .gdn_norm_v16 = if (v16_opt) (mod.function("tf_thor_gdn_norm_v32_v16") catch null) else null,
            .gdn_norm_v16_mx8 = if (v16_opt) (mod.function("tf_thor_gdn_norm_v32_v16_mx8") catch null) else null,
            .store_above = commitFromEnvV16(envSlice(v15_store_above_env), envSlice(commit_env), v16_opt or v161_64reg or v163_smem or v164_fast),
        };
    }

    pub fn supportsFmt(r: RecoverSsm, fmt: GdnStateFmt) bool {
        return switch (fmt) {
            .f32 => true,
            .f16 => r.chain_f16 != null and r.lanes_chain_f16 != null and r.lanes_chain_dev_f16 != null and r.f32_to_f16 != null and r.f16_to_f32 != null,
            .bf16 => r.chain_bf16 != null and r.lanes_chain_bf16 != null and r.lanes_chain_dev_bf16 != null and r.f32_to_bf16 != null and r.bf16_to_f32 != null,
        };
    }

    pub fn convertF32ToCompact(r: RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_f32: u64, dst_compact: u64, n_elems: usize) !void {
        if (fmt == .f32 or n_elems == 0) return;
        const f = switch (fmt) {
            .f16 => r.f32_to_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.f32_to_bf16 orelse return error.OptionNotBuilt,
            .f32 => return,
        };
        var a: cuda.Args = .{};
        a.add(src_f32);
        a.add(dst_compact);
        a.add(cint(n_elems));
        const n4 = (n_elems + 3) / 4;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(@min((n4 + 255) / 256, 1024)) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn convertCompactToF32(r: RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_compact: u64, dst_f32: u64, n_elems: usize) !void {
        if (fmt == .f32 or n_elems == 0) return;
        const f = switch (fmt) {
            .f16 => r.f16_to_f32 orelse return error.OptionNotBuilt,
            .bf16 => r.bf16_to_f32 orelse return error.OptionNotBuilt,
            .f32 => return,
        };
        var a: cuda.Args = .{};
        a.add(src_compact);
        a.add(dst_f32);
        a.add(cint(n_elems));
        const n4 = (n_elems + 3) / 4;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(@min((n4 + 255) / 256, 1024)) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn unload(r: *RecoverSsm) void {
        r.mod.unload();
    }

    /// Read-only verify recurrence on committed state + periodic in-place commit (ZERO state_out write).
    pub fn soloChain(r: RecoverSsm, stream: cuda.Stream, gq: u64, log: u64, ctl: u64, state: u64, rows: usize, ys: u64) !void {
        return r.soloChainFmt(stream, gq, log, ctl, state, rows, ys, .f32);
    }

    pub fn soloChainFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, log: u64, ctl: u64, state: u64, rows: usize, ys: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.chain,
            .f16 => r.chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.chain_bf16 orelse return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        a.add(gq);
        a.add(log);
        a.add(ctl);
        a.add(cint(parts.late_rows));
        a.add(@as(c_int, @intCast(r.store_above)));
        a.add(state);
        a.add(cint(rows));
        a.add(ys);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// Explicit flushLate: commit all pending journal rows in-place into state (rows == 0).
    pub fn flush(r: RecoverSsm, stream: cuda.Stream, log: u64, ctl: u64, state: u64) !void {
        return r.flushFmt(stream, log, ctl, state, .f32);
    }

    pub fn flushFmt(r: RecoverSsm, stream: cuda.Stream, log: u64, ctl: u64, state: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.chain,
            .f16 => r.chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.chain_bf16 orelse return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        a.add(@as(u64, 0));
        a.add(log);
        a.add(ctl);
        a.add(cint(parts.late_rows));
        a.add(cint(parts.late_rows));
        a.add(state);
        a.add(@as(c_int, 0));
        a.add(@as(u64, 0));
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// Fused keep_hist + compact conv_dim keep_proj + in-place conv shift for one lane (1 launch).
    pub fn keepShiftSolo(r: RecoverSsm, stream: cuda.Stream, proj: u64, conv: u64, keep_proj: u64, keep_hist: u64, rows: usize) !void {
        var t: KeepShiftLanes = .{ .n = 1 };
        t.l[0] = .{ .proj = proj, .conv = conv, .keep_proj = keep_proj, .keep_hist = keep_hist, .rows = @intCast(rows) };
        try r.lanesKeepShift(stream, t);
    }

    /// Shared-round 64-lane DeltaNet front (conv + silu + l2norm + gate/beta) for Plain & RecoverSSM in 1 launch.
    pub fn lanesFront(r: RecoverSsm, stream: cuda.Stream, cw: u64, a_log: u64, dt: u64, gq: u64, gk: u64, gv: u64, ggb: u64, widest: usize, t: FrontLanes) !void {
        var f: cuda.Args = .{};
        f.add(cw);
        f.add(a_log);
        f.add(dt);
        f.add(gq);
        f.add(gk);
        f.add(gv);
        f.add(ggb);
        f.add(cint(parts.late_rows));
        f.add(t);
        try cuda.launch.launch(r.lanes_front, .{ .grid = .{ .x = @intCast(widest), .y = gdn.nk + gdn.nv, .z = @intCast(t.n) }, .block = .{ .x = 128 } }, stream, &f);
    }

    /// Shared-round RecoverSSM/Plain recurrence across up to 64 lanes in 1 launch (ZERO state_out writes).
    pub fn lanesChain(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, t: RecoverLanes) !void {
        return r.lanesChainFmt(stream, gq, gk, gv, ggb, ys, t, .f32);
    }

    pub fn lanesChainFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, t: RecoverLanes, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.lanes_chain,
            .f16 => r.lanes_chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_bf16 orelse return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(ys);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(t);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = @intCast(t.n) }, .block = .{ .x = 128 } }, stream, &c);
    }

    /// Shared-round fused keep_hist + compact conv_dim keep_proj + conv shift across up to 64 lanes in 1 launch.
    pub fn lanesKeepShift(r: RecoverSsm, stream: cuda.Stream, t: KeepShiftLanes) !void {
        var a: cuda.Args = .{};
        a.add(t);
        // C_U4 = conv_dim / 8 = 8192 / 8 = 1024; 4 blocks x 256 threads = 1024 threads exact.
        try cuda.launch.launch(r.lanes_keep_shift, .{ .grid = .{ .x = @intCast(cdiv(gdn.conv_dim / 8, 256)), .y = @intCast(t.n) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Batched u32 ctl updates for up to 64 lanes in 1 launch (replaces C x cuMemsetD32Async).
    pub fn batchSetU32(r: RecoverSsm, stream: cuda.Stream, b: U32SetBatch) !void {
        if (b.n <= 0) return;
        var a: cuda.Args = .{};
        a.add(b);
        try cuda.launch.launch(r.batch_u32_set, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, stream, &a);
    }

    /// Batched 16-byte device-to-device copies for up to 16 lanes in 1 launch (replaces C x cuMemcpyDtoDAsync).
    pub fn batchCopyU4(r: RecoverSsm, stream: cuda.Stream, b: CopyU4Batch) !void {
        if (b.n <= 0) return;
        var max_u4: usize = 0;
        for (b.item[0..@intCast(b.n)]) |it| max_u4 = @max(max_u4, @as(usize, @intCast(it.n_u4)));
        if (max_u4 == 0) return;
        const bx = @min(@as(usize, 64), cdiv(max_u4, 256));
        var a: cuda.Args = .{};
        a.add(b);
        try cuda.launch.launch(r.batch_copy_u4, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(b.n) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn lanesFrontDev(r: RecoverSsm, stream: cuda.Stream, cw: u64, a_log: u64, dt: u64, gq: u64, gk: u64, gv: u64, ggb: u64, widest: usize, n_lanes: usize, dev_ptr: u64) !void {
        var f: cuda.Args = .{};
        f.add(cw);
        f.add(a_log);
        f.add(dt);
        f.add(gq);
        f.add(gk);
        f.add(gv);
        f.add(ggb);
        f.add(cint(parts.late_rows));
        f.add(dev_ptr);
        try cuda.launch.launch(r.lanes_front_dev.?, .{ .grid = .{ .x = @intCast(widest), .y = gdn.nk + gdn.nv, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, stream, &f);
    }

    pub fn lanesChainDev(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, n_lanes: usize, dev_ptr: u64) !void {
        return r.lanesChainDevFmt(stream, gq, gk, gv, ggb, ys, n_lanes, dev_ptr, .f32);
    }

    pub fn lanesChainDevFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, n_lanes: usize, dev_ptr: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.lanes_chain_dev orelse return error.OptionNotBuilt,
            .f16 => r.lanes_chain_dev_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_dev_bf16 orelse return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(ys);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(dev_ptr);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, stream, &c);
    }

    pub fn lanesKeepShiftDev(r: RecoverSsm, stream: cuda.Stream, n_lanes: usize, dev_ptr: u64) !void {
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.lanes_keep_shift_dev.?, .{ .grid = .{ .x = @intCast(cdiv(gdn.conv_dim / 8, 256)), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn batchCopyU4Dev(r: RecoverSsm, stream: cuda.Stream, dev_ptr: u64, max_u4: usize, n_lanes: usize) !void {
        if (max_u4 == 0 or n_lanes == 0) return;
        const bx = @min(@as(usize, 64), cdiv(max_u4, 256));
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.batch_copy_u4_dev.?, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn batchCopyBytesDev(r: RecoverSsm, stream: cuda.Stream, dev_ptr: u64, max_bytes: usize, n_lanes: usize) !void {
        if (max_bytes == 0 or n_lanes == 0) return;
        const bx = @min(@as(usize, 128), cdiv((max_bytes + 15) / 16, 256));
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.batch_copy_bytes_dev.?, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V16-C2 fused `gdn_lanes_front` + `gdn_lanes_keep_shift` (1 launch, reads conv/proj/cw once per channel).
    pub fn lanesFrontKeepShiftDevV16(
        r: RecoverSsm,
        stream: cuda.Stream,
        cw: u64,
        a_log: u64,
        dt: u64,
        gq: u64,
        gk: u64,
        gv: u64,
        ggb: u64,
        n_lanes: usize,
        front_dev_ptr: u64,
        keep_dev_ptr: u64,
    ) !void {
        const f = r.lanes_front_keep_shift_dev_v16 orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(cw);
        a.add(a_log);
        a.add(dt);
        a.add(gq);
        a.add(gk);
        a.add(gv);
        a.add(ggb);
        a.add(cint(parts.late_rows));
        a.add(front_dev_ptr);
        a.add(keep_dev_ptr);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nk + gdn.nv, .y = @intCast(n_lanes), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V16-C2 barrier-free warp-only `gdn_norm` (0 B SMEM, 0 __syncthreads(), 4x fewer CTAs, bit-exact `out` & `xs`).
    /// Under `TF_THOR_V165_DECODE_PREQUANT=1`, dual-emits MXFP8 `(out_q, out_sf)` into `thor_lane.PrequantPool` for `out_proj`.
    pub fn gdnNormV16(
        r: RecoverSsm,
        stream: cuda.Stream,
        ys: u64,
        proj: u64,
        norm_w: u64,
        eps_val: f32,
        out: u64,
        xs: u64,
        rows: usize,
    ) !void {
        if (rows == 0) return;
        if (r.gdn_norm_v16_mx8) |f_mx8| {
            if (cuda.thor_lane.v165DecodePrequantOn()) {
                if (cuda.thor_lane.tryAcquireGdnOutProjMxfp8(stream, rows)) |sl| {
                    var aq: cuda.Args = .{};
                    aq.add(ys);
                    aq.add(proj);
                    aq.add(norm_w);
                    aq.add(eps_val);
                    aq.add(out);
                    aq.add(xs);
                    aq.add(sl.x_q);
                    aq.add(sl.x_sf);
                    aq.add(cint(rows));
                    try cuda.launch.launch(f_mx8, .{ .grid = .{ .x = @intCast(cdiv(sl.rp_m * gdn.nv, 4)), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &aq);
                    cuda.thor_lane.publishPrequantGlobal(stream, out, gdn.value_dim, rows, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
                    return;
                }
            }
        }
        const f = r.gdn_norm_v16 orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(ys);
        a.add(proj);
        a.add(norm_w);
        a.add(eps_val);
        a.add(out);
        a.add(xs);
        a.add(cint(rows));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(rows * gdn.nv, 4)), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }
};

/// Batched pre-window setup for verifyMany: settle, flush if full, then emit ctl words & tail saves in <= 2 launches.
pub fn prepareVerifyMany(o: anytype, seqs: anytype, ds: anytype, idss: []const []const u32, wins: anytype) !void {
    const st = o.e.stream.*;
    const rec = o.e.batch_k.gdn_recover;
    const batch_ok = rec != null and seqs.len <= max_lanes;
    var ctls: U32SetBatch = .{};
    var tails: CopyU4Batch = .{};
    const tail_bytes = wt.ple_tail_n * wt.wide * 2;
    for (seqs, ds, idss, wins) |seq, d, ids, *w| {
        const n = ids.len;
        d.settle(seq);
        var keeps = false;
        if (d.log == null) {
            keeps = n > 1;
        } else {
            if (d.pending + n > parts.late_rows) try o.flushLate(seq, d);
            keeps = !(n == 1 and d.pending == 0);
            if (keeps) {
                const word = d.log_first | (d.pending << 16);
                if (batch_ok) {
                    ctls.item[@intCast(ctls.n)] = .{ .dst = d.log.?.ptr, .val = word };
                    ctls.n += 1;
                } else {
                    try st.d.check(st.d.api.cuMemsetD32Async(d.log.?.ptr, word, 1, st.handle), "cuMemsetD32Async");
                }
            }
        }
        d.fed0 = seq.fed;
        d.rows = n;
        d.history = seq.history;
        @memcpy(d.ids[0..n], ids);
        if (keeps) {
            const dst = d.saved.ptr + d.layout.tail_at;
            const src = seq.tail.ptr;
            if (batch_ok and ((dst | src | tail_bytes) & 15) == 0) {
                tails.item[@intCast(tails.n)] = .{ .dst = dst, .src = src, .n_u4 = @intCast(tail_bytes / 16) };
                tails.n += 1;
            } else {
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, tail_bytes, st.handle), "cuMemcpyDtoDAsync");
            }
        }
        const skip_l = d.skip_logits;
        d.skip_logits = false;
        w.* = .{ .seq = seq, .ids = ids, .keep = if (keeps) &d.keep else null, .streams = d.streams.ptr, .logits = if (skip_l) 0 else d.logits.ptr, .head_k = d.head_k };
    }
    if (rec) |r| {
        if (ctls.n > 0) try r.batchSetU32(st, ctls);
        if (tails.n > 0) try r.batchCopyU4(st, tails);
    }
}

/// Batched post-window ple_nrow save for verifyMany in 1 launch (replaces C x cuMemcpyDtoDAsync).
pub fn finishVerifyMany(o: anytype, ds: anytype, idss: []const []const u32, wins: anytype) !void {
    const st = o.e.stream.*;
    const rec = o.e.batch_k.gdn_recover;
    const batch_ok = rec != null and ds.len <= max_lanes;
    var nrows: CopyU4Batch = .{};
    const ple_nrow = o.e.batch_s.?.ple_nrow;
    var row0: usize = 0;
    for (ds, idss, wins) |d, ids, w| {
        const keeps = w.keep != null;
        if (keeps) {
            const dst = d.saved.ptr + d.layout.nrow_at;
            const src = ple_nrow + row0 * wt.wide * 2;
            const bytes = ids.len * wt.wide * 2;
            if (batch_ok and ((dst | src | bytes) & 15) == 0) {
                nrows.item[@intCast(nrows.n)] = .{ .dst = dst, .src = src, .n_u4 = @intCast(bytes / 16) };
                nrows.n += 1;
            } else {
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, st.handle), "cuMemcpyDtoDAsync");
            }
        }
        d.open = keeps;
        row0 += ids.len;
    }
    if (rec) |r| {
        if (nrows.n > 0) try r.batchCopyU4(st, nrows);
    }
}

test "TF_THOR_GDN_RECOVER_SSM policy and commit threshold clamping" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(wanted("true"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!wanted("false"));
    try std.testing.expectEqual(default_commit, commitFrom(null));
    try std.testing.expectEqual(@as(u32, 1), commitFrom("0"));
    try std.testing.expectEqual(@as(u32, 20), commitFrom("20"));
    try std.testing.expectEqual(@as(u32, 40), commitFrom("999"));
    try std.testing.expectEqual(default_commit, commitFrom("bogus"));
    // V15-C4 opt flag + store_above override
    try std.testing.expect(!v15OptWanted(null, null));
    try std.testing.expect(v15OptWanted("1", null));
    try std.testing.expect(v15OptWanted(null, "1"));
    try std.testing.expect(!v15OptWanted("0", "1"));
    try std.testing.expectEqual(@as(u32, 16), commitFromEnv("16", "4"));
    try std.testing.expectEqual(@as(u32, 8), commitFromEnv(null, "8"));
    try std.testing.expectEqual(@as(u32, 40), commitFromEnv("999", "4"));
}

test "RecoverSSM ring journal accounting matches exact token count across mixed full and partial accepts" {
    const late_rows: u32 = @intCast(parts.late_rows);
    const store_above: u32 = 12;
    var committed: u32 = 0;
    var log_first: u32 = 0;
    var pending: u32 = 0;
    const accepts = [_]u32{ 8, 5, 3, 8, 1, 7, 2, 8, 4, 6, 1, 1, 8, 3, 5, 8, 7 };
    var total_tokens: u32 = 0;
    for (accepts) |keep| {
        // Before verify of window size 8: flush if pending + 8 > late_rows
        if (pending + 8 > late_rows) {
            committed += pending;
            log_first = 0;
            pending = 0;
        }
        // During verify: if pending > store_above, kernel commits all pending rows in-place at p == pending.
        const kernel_committed = pending > store_above;
        if (kernel_committed) committed += pending;
        // Post-round settle (keep == 8) or rollback (keep < 8): identical ring update!
        if (pending > store_above) {
            log_first = (log_first + pending) % late_rows;
            pending = keep;
        } else {
            pending += keep;
        }
        total_tokens += keep;
        try std.testing.expectEqual(total_tokens, committed + pending);
        try std.testing.expect(pending <= store_above + 8);
    }
    // Final flushLate commits all remaining pending rows.
    committed += pending;
    pending = 0;
    try std.testing.expectEqual(total_tokens, committed);
}

test "V16-C2 RecoverSSM opt-in policy and STORE_ABOVE=2 default journal ring bounds across depth=3..6 and depth=15" {
    const t = std.testing;
    // Default OFF preserves exact V15.1 commit=4; V16-C2 ON defaults cleanly to STORE_ABOVE=2 (no silent regression!).
    try t.expect(!v16OptWanted(null));
    try t.expect(!v16OptWanted("0"));
    try t.expect(!v16OptWanted("false"));
    try t.expect(v16OptWanted("1"));
    try t.expect(v16OptWanted("true"));
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, true));
    try t.expectEqual(@as(u32, 8), commitFromEnvV16("8", null, true));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16("2", "4", false));
    try t.expectEqual(@as(u32, 10), commitFromEnvV16(null, "10", true));

    // Exact ring bounds proof for STORE_ABOVE=2 across depth=3..6 (window n=4..7) and solo depth=15 (n=16):
    // late_rows = 48 => np + n <= store_above + 2*n <= 48 holds with ZERO flushes and ZERO ring overlap!
    const late_rows: u32 = @intCast(parts.late_rows);
    try t.expectEqual(@as(u32, 48), late_rows);
    for ([_]u32{ 4, 5, 6, 7, 16 }) |win_n| {
        try t.expect(journalWindowFitsNoFlush(2, win_n));
        var committed: u32 = 0;
        var log_first: u32 = 0;
        var pending: u32 = 0;
        var total_tokens: u32 = 0;
        var flushes: u32 = 0;
        var max_occ: u32 = 0;
        for (0..64) |step| {
            const keep: u32 = @intCast((step % win_n) + 1);
            if (pending + win_n > late_rows) {
                committed += pending;
                log_first = 0;
                pending = 0;
                flushes += 1;
            }
            const occ = pending + win_n;
            max_occ = @max(max_occ, occ);
            // Prove every slot accessed in Phase 1 [first .. first+pending) and Phase 2 [first+pending .. first+pending+win_n)
            // is strictly distinct modulo late_rows (no write-over-unread-read hazard).
            try t.expect(occ <= late_rows);
            if (pending > 2) {
                committed += pending;
                log_first = (log_first + pending) % late_rows;
                pending = keep;
            } else {
                pending += keep;
            }
            total_tokens += keep;
            try t.expectEqual(total_tokens, committed + pending);
        }
        try t.expectEqual(@as(u32, 0), flushes);
        try t.expect(max_occ <= journalMaxOccupancy(2, win_n));
    }
}

test "V16.1-L4 TF_THOR_V161_RECOVER_64REG opt-in policy, _v161 symbol selection, and STORE_ABOVE=2 preservation" {
    const t = std.testing;
    // Strict OFF invariance: unset/0/false keeps base/v15/v16 selection and commit=4 default untouched.
    try t.expect(!v161Recover64RegWanted(null));
    try t.expect(!v161Recover64RegWanted("0"));
    try t.expect(!v161Recover64RegWanted("false"));
    try t.expect(v161Recover64RegWanted("1"));
    try t.expect(v161Recover64RegWanted("true"));
    try t.expect(v161Recover64RegWanted("on"));

    // Symbol priority: v161 > v16 > v15 > base (leaves _v16 untouched for 1-flag A/B).
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolFor(false, false, false, s161, s16, s15, sbase));
    try t.expectEqualStrings(s15, chainSymbolFor(false, false, true, s161, s16, s15, sbase));
    try t.expectEqualStrings(s16, chainSymbolFor(false, true, true, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolFor(true, false, false, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolFor(true, true, true, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V161_RECOVER_64REG=1 (standalone or with v16_opt),
    // while OFF stays commit=4 and explicit overrides always win.
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, false or v161Recover64RegWanted("1")));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, true or v161Recover64RegWanted("1")));
    try t.expectEqual(@as(u32, 6), commitFromEnvV16("6", null, v161Recover64RegWanted("1")));
    try t.expect(journalWindowFitsNoFlush(2, 16));
}

test "V16.3-L2c TF_THOR_V163_RECOVER_SMEM opt-in policy, _v163 symbol priority, STORE_ABOVE=2, and 0-conflict SMEM bijection" {
    const t = std.testing;
    // Strict default-OFF invariance: unset/0/false keeps V16.1/V16.2 untouched.
    try t.expect(!v163RecoverSmemWanted(null));
    try t.expect(!v163RecoverSmemWanted("0"));
    try t.expect(!v163RecoverSmemWanted("false"));
    try t.expect(v163RecoverSmemWanted("1"));
    try t.expect(v163RecoverSmemWanted("true"));
    try t.expect(v163RecoverSmemWanted("on"));

    // Symbol priority: v163 > v161 > v16 > v15 > base.
    const s163 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163";
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolForV163(false, false, false, false, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolForV163(false, true, true, true, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV163(true, false, false, false, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV163(true, true, true, true, s163, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V163_RECOVER_SMEM=1 (standalone or combined).
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, v163RecoverSmemWanted("1")));
    try t.expectEqual(@as(u32, 8), commitFromEnvV16("8", null, v163RecoverSmemWanted("1")));

    // Mathematical proof of `gdn_v163_f4_wr` bijection on [0..31], exact element mapping for k0..k3/q0..q3,
    // and 0-way SMEM bank conflicts across every 8-thread 128-bit store & load group (8 * 4 banks = 32 distinct banks).
    const wr = struct {
        fn map(w: usize) usize {
            return (w & 16) | ((w & 1) << 3) | (((w >> 1) & 7) ^ ((w & 1) << 2));
        }
    }.map;
    var seen: [32]bool = @splat(false);
    for (0..32) |w| {
        const idx = wr(w);
        try t.expect(!seen[idx]);
        seen[idx] = true;
    }
    // Check exact k0/k1/k2/k3 logical-to-swizzled correspondence for every qlane in 0..7.
    for (0..8) |ql| {
        try t.expectEqual(ql, wr(ql * 2));
        try t.expectEqual(8 + (ql ^ 4), wr(ql * 2 + 1));
        try t.expectEqual(16 + ql, wr(16 + ql * 2));
        try t.expectEqual(24 + (ql ^ 4), wr(16 + ql * 2 + 1));
    }
    // Check 0-way bank conflicts for all 4 8-thread 16B write groups (tid = 0..7, 8..15, 16..23, 24..31).
    for (0..4) |grp| {
        var bank_group_hit: [8]bool = @splat(false);
        for (0..8) |lane8| {
            const bg = wr(grp * 8 + lane8) & 7; // 1 float4 = 4 banks -> mod 8 selects disjoint 4-bank quartet
            try t.expect(!bank_group_hit[bg]);
            bank_group_hit[bg] = true;
        }
    }
    // Check 0-way bank conflicts for all 4 quarter-warp LDS.128 reads (k0, k1, k2, k3).
    for (0..4) |pass| {
        var bank_group_hit: [8]bool = @splat(false);
        for (0..8) |ql| {
            const idx = switch (pass) {
                0 => ql,
                1 => 8 + (ql ^ 4),
                2 => 16 + ql,
                3 => 24 + (ql ^ 4),
                else => unreachable,
            };
            const bg = idx & 7;
            try t.expect(!bank_group_hit[bg]);
            bank_group_hit[bg] = true;
        }
    }
}

test "V16.4-L2a TF_THOR_V164_RECOVER_FAST opt-in policy, _v164 symbol priority, STORE_ABOVE=2, and 10-CTA SMEM budget" {
    const t = std.testing;
    // Strict default-OFF invariance: unset/0/false keeps V16.3 and commit=4 default completely untouched.
    try t.expect(!v164RecoverFastWanted(null));
    try t.expect(!v164RecoverFastWanted("0"));
    try t.expect(!v164RecoverFastWanted("false"));
    try t.expect(v164RecoverFastWanted("1"));
    try t.expect(v164RecoverFastWanted("true"));
    try t.expect(v164RecoverFastWanted("on"));

    // Symbol priority: v164 > v163 > v161 > v16 > v15 > base.
    const s164 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v164";
    const s163 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163";
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolForV164(false, false, false, false, false, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV164(false, true, true, true, true, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s164, chainSymbolForV164(true, false, false, false, false, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s164, chainSymbolForV164(true, true, true, true, true, s164, s163, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V164_RECOVER_FAST=1 (standalone or combined); explicit override wins.
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, v164RecoverFastWanted("1")));
    try t.expectEqual(@as(u32, 6), commitFromEnvV16("6", null, v164RecoverFastWanted("1")));
    try t.expect(journalWindowFitsNoFlush(2, 16));

    // StageV164 = 512 (k) + 512 (q) + 64 (v) + 8 (gb) + 8 (pad) = 1104 B -> SmemV164 = 2208 B fits 10 CTAs/SM on Thor (227 KiB).
    const stage_bytes: usize = 32 * 16 + 32 * 16 + 16 * 4 + 8 + 8;
    const smem_bytes: usize = 2 * stage_bytes;
    try t.expectEqual(@as(usize, 1104), stage_bytes);
    try t.expectEqual(@as(usize, 2208), smem_bytes);
    try t.expect(10 * (smem_bytes + 1024) <= 227 * 1024);
}
