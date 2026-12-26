//! Intel Arc Pro B70 / Xe2 lossless F16/BF16 split-KV FlashAttention decode planner and Level Zero dispatcher.
const std = @import("std");
const rt = @import("rt.zig");

/// Native Xe2 SIMD16 subgroup width, Arc Pro B70 XVE count, and default partial scratch cap (32 MiB).
pub const xe2_subgroup_size: u32 = 16;
pub const tile_k: u32 = 16;
pub const b70_xe_cores: u32 = 20;
pub const b70_xve_count: u32 = 160;
pub const b70_target_wgs: u32 = 160;
pub const default_scratch_budget: usize = 32 << 20;
pub const max_context: u32 = 262_144;
pub const min_split_kv: u32 = 64;
pub const max_split_kv: u32 = 4096;
pub const max_batch_rows: u32 = 64;
pub const max_gqa: u32 = 16;
pub const device_align_bytes: u64 = 64;
pub const partial_arg_count: usize = 16;
pub const merge_arg_count: usize = 11;

/// Lossless 16-bit KV cache storage formats supported on Xe2 (no lossy KV quantization).
pub const KvFormat = enum(u32) {
    f16 = 0,
    bf16 = 1,
};

pub const Error = error{
    ZeroKvLen,
    ContextTooLong,
    ZeroRows,
    TooManyRows,
    UnsupportedHeadDim,
    InvalidHeadGeometry,
    RingTooSmall,
    InvalidScale,
    ScratchBudgetExceeded,
    ZeroAddress,
    UnalignedAddress,
    AddressOverlap,
    BufferTooSmall,
    SplitCountOverflow,
};

/// Host-validated geometry and budget for one Arc Pro B70 / Xe2 FlashAttention decode pass.
pub const Config = struct {
    kv_len: u32,
    rows: u32 = 1,
    nq: u32,
    nkv: u32,
    head_dim: u32,
    ring: u32 = 0,
    window: u32 = 0,
    kv_fmt: KvFormat = .f16,
    scale: f32 = 0.0,
    scratch_budget_bytes: usize = default_scratch_budget,
};

/// Planned split-KV launch dimensions, scratch byte sizes, and validated geometry.
pub const Plan = struct {
    kv_len: u32,
    pos0: u32,
    rows: u32,
    nq: u32,
    nkv: u32,
    gqa: u32,
    head_dim: u32,
    ring: u32,
    window: u32,
    kv_fmt: KvFormat,
    scale: f32,
    max_visible_keys: u32,
    split_kv: u32,
    num_splits: u32,
    partial_grid: [3]u32,
    partial_local: [3]u32,
    merge_grid: [3]u32,
    merge_local: [3]u32,
    q_bytes: usize,
    kv_bytes: usize,
    out_bytes: usize,
    po_bytes: usize,
    pm_bytes: usize,
    pl_bytes: usize,
    total_scratch_bytes: usize,
};

/// Device buffer addresses and byte capacities for one FlashAttention decode pass.
pub const Buffers = struct {
    q: u64,
    q_bytes: usize,
    kc: u64,
    kc_bytes: usize,
    vc: u64,
    vc_bytes: usize,
    out: u64,
    out_bytes: usize,
    po: u64,
    po_bytes: usize,
    pm: u64,
    pm_bytes: usize,
    pl: u64,
    pl_bytes: usize,
};

pub const PartialArgs = struct {
    q: u64,
    kc: u64,
    vc: u64,
    po: u64,
    pm: u64,
    pl: u64,
    pos0: u32,
    split_kv: u32,
    ring: u32,
    window: u32,
    nkv: u32,
    gqa: u32,
    head_dim: u32,
    max_splits: u32,
    kv_fmt: KvFormat,
    scale: f32,
};

pub const MergeArgs = struct {
    po: u64,
    pm: u64,
    pl: u64,
    out: u64,
    pos0: u32,
    split_kv: u32,
    window: u32,
    nq: u32,
    head_dim: u32,
    max_splits: u32,
    kv_fmt: KvFormat,
};

fn mulChecked(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.ScratchBudgetExceeded;
}

fn addChecked(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.ScratchBudgetExceeded;
}

fn scratchBytes(rows: u32, nq: u32, splits: u32, head_dim: u32) Error!struct { po: usize, pm: usize, pl: usize, total: usize } {
    const slots = try mulChecked(try mulChecked(rows, nq), splits);
    const pm = try mulChecked(slots, @sizeOf(f32));
    const pl = pm;
    const po = try mulChecked(try mulChecked(slots, head_dim), @sizeOf(f32));
    const total = try addChecked(po, try addChecked(pm, pl));
    return .{ .po = po, .pm = pm, .pl = pl, .total = total };
}

/// First key index visible to a query at position `p` under `window` (0 = full causal).
pub fn keyLo(p: u32, window: u32) u32 {
    const end = @as(u64, p) + 1;
    if (window == 0 or end <= window) return 0;
    return @intCast(end - window);
}

/// Plans an Xe2 / Arc Pro B70 split-KV decode launch that saturates XVEs within the scratch cap.
pub fn planDecode(cfg: Config) Error!Plan {
    if (cfg.kv_len == 0) return error.ZeroKvLen;
    if (cfg.rows == 0) return error.ZeroRows;
    if (cfg.rows > max_batch_rows) return error.TooManyRows;
    if (cfg.head_dim != 64 and cfg.head_dim != 128 and cfg.head_dim != 256) return error.UnsupportedHeadDim;
    if (cfg.nkv == 0 or cfg.nq == 0 or cfg.nq % cfg.nkv != 0) return error.InvalidHeadGeometry;
    const gqa = cfg.nq / cfg.nkv;
    if (gqa == 0 or gqa > max_gqa) return error.InvalidHeadGeometry;
    const pos0: u32 = cfg.kv_len - 1;
    const end64: u64 = @as(u64, pos0) + @as(u64, cfg.rows);
    if (end64 > max_context) return error.ContextTooLong;
    const max_visible: u32 = if (cfg.window == 0) @intCast(end64) else @intCast(@min(end64, @as(u64, cfg.window)));
    if (max_visible == 0) return error.ZeroKvLen;
    if (cfg.ring != 0 and cfg.ring < max_visible) return error.RingTooSmall;
    const scale: f32 = if (cfg.scale == 0.0) 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))) else cfg.scale;
    if (!std.math.isFinite(scale) or scale <= 0.0) return error.InvalidScale;

    var split_kv: u32 = min_split_kv;
    var num_splits: u32 = (max_visible + split_kv - 1) / split_kv;
    while (split_kv < max_split_kv) {
        const next_split = split_kv * 2;
        const next_num = (max_visible + next_split - 1) / next_split;
        const next_wgs: u64 = @as(u64, cfg.rows) * @as(u64, cfg.nkv) * @as(u64, next_num);
        const cur_mem = scratchBytes(cfg.rows, cfg.nq, num_splits, cfg.head_dim) catch null;
        const over_budget = if (cur_mem) |m| m.total > cfg.scratch_budget_bytes else true;
        if (over_budget or next_wgs >= b70_target_wgs) {
            split_kv = next_split;
            num_splits = next_num;
        } else {
            break;
        }
    }
    var mem = try scratchBytes(cfg.rows, cfg.nq, num_splits, cfg.head_dim);
    while (mem.total > cfg.scratch_budget_bytes and num_splits > 1) {
        const grown: u64 = @as(u64, split_kv) * 2;
        if (grown > max_context) return error.ScratchBudgetExceeded;
        split_kv = @intCast(grown);
        num_splits = (max_visible + split_kv - 1) / split_kv;
        mem = try scratchBytes(cfg.rows, cfg.nq, num_splits, cfg.head_dim);
    }
    if (mem.total > cfg.scratch_budget_bytes) return error.ScratchBudgetExceeded;
    if (num_splits == 0) return error.SplitCountOverflow;

    const kv_slots: usize = if (cfg.ring != 0) cfg.ring else @intCast(end64);
    const q_bytes = try mulChecked(try mulChecked(cfg.rows, cfg.nq), try mulChecked(cfg.head_dim, @sizeOf(u16)));
    const kv_bytes = try mulChecked(try mulChecked(kv_slots, cfg.nkv), try mulChecked(cfg.head_dim, @sizeOf(u16)));
    return .{
        .kv_len = cfg.kv_len,
        .pos0 = pos0,
        .rows = cfg.rows,
        .nq = cfg.nq,
        .nkv = cfg.nkv,
        .gqa = gqa,
        .head_dim = cfg.head_dim,
        .ring = cfg.ring,
        .window = cfg.window,
        .kv_fmt = cfg.kv_fmt,
        .scale = scale,
        .max_visible_keys = max_visible,
        .split_kv = split_kv,
        .num_splits = num_splits,
        .partial_grid = .{ cfg.nkv, num_splits, cfg.rows },
        .partial_local = .{ xe2_subgroup_size * gqa, 1, 1 },
        .merge_grid = .{ cfg.nq, cfg.rows, 1 },
        .merge_local = .{ xe2_subgroup_size, 1, 1 },
        .q_bytes = q_bytes,
        .kv_bytes = kv_bytes,
        .out_bytes = q_bytes,
        .po_bytes = mem.po,
        .pm_bytes = mem.pm,
        .pl_bytes = mem.pl,
        .total_scratch_bytes = mem.total,
    };
}

fn rangesOverlap(a_base: u64, a_len: usize, b_base: u64, b_len: usize) Error!bool {
    const a_end = std.math.add(u64, a_base, @intCast(a_len)) catch return error.BufferTooSmall;
    const b_end = std.math.add(u64, b_base, @intCast(b_len)) catch return error.BufferTooSmall;
    return a_base < b_end and b_base < a_end;
}

/// Validates alignment, non-null device addresses, capacities, and non-aliasing before launch.
pub fn validateBuffers(plan: Plan, b: Buffers) Error!void {
    const addrs = [_]u64{ b.q, b.kc, b.vc, b.out, b.po, b.pm, b.pl };
    for (addrs) |addr| {
        if (addr == 0) return error.ZeroAddress;
        if (addr % device_align_bytes != 0) return error.UnalignedAddress;
    }
    if (b.q_bytes < plan.q_bytes or b.kc_bytes < plan.kv_bytes or b.vc_bytes < plan.kv_bytes or
        b.out_bytes < plan.out_bytes or b.po_bytes < plan.po_bytes or b.pm_bytes < plan.pm_bytes or
        b.pl_bytes < plan.pl_bytes) return error.BufferTooSmall;

    const writers = [_]struct { u64, usize }{
        .{ b.out, plan.out_bytes },
        .{ b.po, plan.po_bytes },
        .{ b.pm, plan.pm_bytes },
        .{ b.pl, plan.pl_bytes },
    };
    const readers = [_]struct { u64, usize }{
        .{ b.q, plan.q_bytes },
        .{ b.kc, plan.kv_bytes },
        .{ b.vc, plan.kv_bytes },
    };
    for (writers, 0..) |w, i| {
        for (writers[i + 1 ..]) |w2| {
            if (try rangesOverlap(w[0], w[1], w2[0], w2[1])) return error.AddressOverlap;
        }
        for (readers) |r| {
            if (try rangesOverlap(w[0], w[1], r[0], r[1])) return error.AddressOverlap;
        }
    }
}

/// Real Level Zero launcher pair for the embedded b70_flash_attn_decode SPIR-V image.
pub const Pair = struct {
    r: *rt.Runtime,
    partial: *rt.Kernel,
    merge: *rt.Kernel,

    pub fn run(p: Pair, plan: Plan, b: Buffers) !void {
        try dispatchDecode(p, plan, b);
    }

    pub fn launchPartial(p: Pair, grid: [3]u32, args: PartialArgs) !void {
        try setArgs(p.r, p.partial, .{
            args.q,        args.kc,         args.vc,                  args.po,
            args.pm,       args.pl,         args.pos0,                args.split_kv,
            args.ring,     args.window,     args.nkv,                 args.gqa,
            args.head_dim, args.max_splits, @backingInt(args.kv_fmt), args.scale,
        });
        try p.partial.launch(grid);
    }

    pub fn launchMerge(p: Pair, grid: [3]u32, args: MergeArgs) !void {
        try setArgs(p.r, p.merge, .{
            args.po,       args.pm,         args.pl,                  args.out,
            args.pos0,     args.split_kv,   args.window,              args.nq,
            args.head_dim, args.max_splits, @backingInt(args.kv_fmt),
        });
        try p.merge.launch(grid);
    }
};

/// Validates buffers and dispatches Pass 1 (partial) then Pass 2 (merge) on `sink`.
pub fn dispatchDecode(sink: anytype, plan: Plan, b: Buffers) !void {
    try validateBuffers(plan, b);
    try sink.launchPartial(plan.partial_grid, .{
        .q = b.q,
        .kc = b.kc,
        .vc = b.vc,
        .po = b.po,
        .pm = b.pm,
        .pl = b.pl,
        .pos0 = plan.pos0,
        .split_kv = plan.split_kv,
        .ring = plan.ring,
        .window = plan.window,
        .nkv = plan.nkv,
        .gqa = plan.gqa,
        .head_dim = plan.head_dim,
        .max_splits = plan.num_splits,
        .kv_fmt = plan.kv_fmt,
        .scale = plan.scale,
    });
    try sink.launchMerge(plan.merge_grid, .{
        .po = b.po,
        .pm = b.pm,
        .pl = b.pl,
        .out = b.out,
        .pos0 = plan.pos0,
        .split_kv = plan.split_kv,
        .window = plan.window,
        .nq = plan.nq,
        .head_dim = plan.head_dim,
        .max_splits = plan.num_splits,
        .kv_fmt = plan.kv_fmt,
    });
}

fn setArgs(r: *rt.Runtime, k: *rt.Kernel, args: anytype) !void {
    inline for (args, 0..) |v, i| switch (@TypeOf(v)) {
        u64 => try k.setBuffer(i, .{ .rt = r, .ptr = @ptrFromInt(@as(usize, @intCast(v))), .len = 0 }),
        u32 => try k.setU32(i, v),
        f32 => try k.setF32(i, v),
        else => @compileError("b70_flash_attn: expected u64, u32, or f32 argument"),
    };
}
