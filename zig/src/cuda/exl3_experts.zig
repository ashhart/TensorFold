//! The EXL3 routed experts (exl3/experts.cu's device code): the group, the grouped GEMMs, the epilogues.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const exl3 = @import("exl3.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const DType = exl3.DType;
pub const Codebook = exl3.Codebook;
pub const prompt = @import("exl3_prompt.zig");
/// Minimum GPU SM count for narrow 64/32-column k8 decode tiles (keeps 48-SM GPUs on 128-col grouped).
pub const high_sm_min: usize = 96;

/// One layer's routed experts (experts.py's Exl3RoutedExperts): per-expert trellis pointers, stacked scales, the clamp.
pub const Layer = struct {
    gate: u64, // int64 [E], one trellis pointer per expert
    up: u64,
    down: u64,
    gate_k2: u64, // int32 [E], half-bits a value (2 * bits)
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]
    svh_d: u64, // fp16 [E, D]
    experts: usize, // E
    dims: usize, // D (model width)
    width: usize, // I (expert width)
    codebook: Codebook,
    uniform_k2: u32 = 0, // nonzero only when the loader verified this half-bit width for every projection
    uniform_k2_gu: u32 = 0, // nonzero when the loader verified this half-bit width for every gate and up matrix
    uniform_k2_d: u32 = 0, // nonzero when the loader verified this half-bit width for every down matrix
    mixed_gu: u32 = 0, // bit k2 for each width of an expert's gate and up (the loader verified the two alike), else 0
    mixed_d: u32 = 0, // bit k2 for each down width, else 0
    shared_input: bool = false, // the loader verified identical gate/up input scales across every expert
    gu_stride: usize = 0, // gate/up trellis row stride in tiles (0: contiguous per projection)
    limit: f32 = 0, // the SwiGLU clamp (0: none)
    // 0: GLM's bf16 roundings (RED-SNOW), 1: fp32, 2: SwiGLU-OAI (Grouped only)
    act_mode: i32 = 0, // 3: softcaps
    alpha: f32 = 0, // SwiGLU-OAI's sigmoid scale (act_mode 2)
    caps: [2]f32 = .{ 0, 0 }, // the gate and up softcaps (act_mode 3, Inkling 2)
};

/// The item plan a call takes: the family's Router, the plan buffer the caller holds, and members an item.
pub const Items = struct {
    router: *const grouped.Router,
    plan: grouped.Plan,
    tile: usize = 16, // 16, or 32 for the 64-column wide kernel (mul1 only)
    reject_invalid: bool = false, // true: omit picks outside [0, l.experts), as Inkling's old group did
};

/// Maximum rotated input bytes per gate/up item run.
pub const fold_x_bytes: usize = 6 << 20;

/// The kernels' ItemRun after a per-pair kernel's own arguments: the plan and the run's first item.
fn itemRun(a: *launch_.Args, uids: u64, ucount: u64, members: u64, first: usize) void {
    a.add(uids);
    a.add(ucount);
    a.add(members);
    a.add(@as(i32, @intCast(first)));
}

/// Select the split count for a projection.
pub fn plan(k: usize, n: usize, gateup: bool) !u32 {
    const cands = [_]usize{ if (gateup) 4 else 1, 2, 1 };
    for (cands) |sk| {
        if (k % (16 * sk * 4) == 0 and n % 128 == 0) return @intCast(sk);
    }
    return error.TileNotBuilt;
}

/// One call's buffers (exl3/experts.py Scratch), laid out in scratch()'s order, each 256-byte aligned.
pub const Scratch = struct {
    xg: u64, // fp16 [P, D], the rotated gate inputs
    xu: u64, // fp16 [P, D], the rotated up inputs
    xd: u64, // fp16 [P, I], the rotated gate and up outputs (the down inputs)
    z: u64, // fp32, gate and up write 2 * sk_gu * P * I partials, down sk_d * P * D
    y: u64, // fp32 [P, D], the per-slot outputs
    ids: u64, // int32 [min(P, E)], distinct routed experts in id order
    count: u64, // int32 [1]
    members: u64, // int32 [min(P, E), rows], row * 32 + slot, -1 after the last member
    rows: usize, // the row capacity the buffers hold
    slots: usize, // slots a row, at most 32
};

/// The byte size of the scratch buffers for a layer and row capacity, or error.TileNotBuilt when plan() fails.
pub fn scratchBytes(l: Layer, rows: usize, slots: usize) !usize {
    return layoutBytes(l, rows, slots, l.dims * 4);
}

/// The decode item plan's scratch: scratchBytes() without y, which the down epilogue writes into `ey` instead.
pub fn fusedBytes(l: Layer, rows: usize, slots: usize) !usize {
    return layoutBytes(l, rows, slots, 0);
}

fn layoutBytes(l: Layer, rows: usize, slots: usize, y_pair: usize) !usize {
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const p = rows * slots;
    const maxu = @min(p, l.experts);
    return align256(p * l.dims * 2) + align256(p * l.dims * 2) + align256(p * l.width * 2) +
        align256(@max(2 * g_sk * l.width, d_sk * l.dims) * p * 4) + align256(p * y_pair) +
        align256(maxu * 4) + 256 + align256(maxu * rows * 4);
}

fn align256(n: usize) usize {
    return (n + 255) / 256 * 256;
}

/// The pointers into one allocation of scratchBytes(), or error.TileNotBuilt when plan() fails.
pub fn scratch(base: u64, l: Layer, rows: usize, slots: usize) !Scratch {
    return carve(base, l, rows, slots, l.dims * 4);
}

/// The pointers into one allocation of fusedBytes(); y is 0 (the down epilogue writes the caller's `ey` rows).
pub fn fusedScratch(base: u64, l: Layer, rows: usize, slots: usize) !Scratch {
    var sc = try carve(base, l, rows, slots, 0);
    sc.y = 0;
    return sc;
}

fn carve(base: u64, l: Layer, rows: usize, slots: usize, y_pair: usize) !Scratch {
    const p = rows * slots;
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const maxu = @min(p, l.experts);
    var at = base;
    const take = struct {
        fn f(a: *u64, bytes: usize) u64 {
            const r = a.*;
            a.* = r + align256(bytes);
            return r;
        }
    }.f;
    const xg = take(&at, p * l.dims * 2);
    const xu = take(&at, p * l.dims * 2);
    const xd = take(&at, p * l.width * 2);
    const z = take(&at, @max(2 * g_sk * l.width, d_sk * l.dims) * p * 4);
    const y = take(&at, p * y_pair);
    const ids = take(&at, maxu * 4);
    const count = take(&at, 4);
    const members = take(&at, maxu * rows * 4);
    return .{ .xg = xg, .xu = xu, .xd = xd, .z = z, .y = y, .ids = ids, .count = count, .members = members, .rows = rows, .slots = slots };
}

/// The loaded kernels.
pub const Experts = struct {
    mod: Module,
    group: Function,
    rot_in: Function,
    grouped: [3]Function, // one per codebook
    gateup: Function,
    down_combine: Function,
    wide: Function = undefined, // tf_exl3_grouped_wide_2: 32-member items by 64 columns, mul1
    k8_nt4: Function = undefined, // tf_exl3_grouped_mul1_k8_nt4: 4-bit mul1, 64 columns
    k8_nt2: Function = undefined, // tf_exl3_grouped_mul1_k8_nt2: 4-bit mul1, 32 columns
    sm_count: usize = 0, // GPU SM count; narrow k8 tiles activate at >= high_sm_min SMs
    /// tf_exl3_down_items_2: a 16-pair item's down projection and its rows' end in one program (mul1, one K split).
    down_items: ?Function = null,
    /// tf_exl3_gateup_fold_2: an item's gate or up sums over all four K splits in one program (mul1, 16-pair items).
    gateup_fold: ?Function = null,
    /// Rotate and finish a contiguous run of items on large passes.
    rot_in_items: ?Function = null,
    gateup_items: ?Function = null,
    capped: Function = undefined, // the gate/up epilogue for act_mode 3
    prompt: prompt.Kernels = undefined,
    plan_rotate: Function = undefined,
    plan_finish: Function = undefined,
    plan_finish_after: Function = undefined, // the same, the clamp on silu's output (experts.Layer.after: Ling)

    pub fn load(d: *const Driver) !Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var e: Experts = .{
            .mod = try Module.load(d, kernels.exl3_experts),
            .group = undefined,
            .rot_in = undefined,
            .grouped = undefined,
            .gateup = undefined,
            .down_combine = undefined,
        };
        errdefer e.mod.unload();
        e.prompt = try prompt.Kernels.resolve(e.mod);
        e.plan_rotate = try e.mod.function("tf_exl3_plan_rotate");
        e.plan_finish = try e.mod.function("tf_exl3_plan_finish");
        e.plan_finish_after = try e.mod.function("tf_exl3_plan_finish_after");
        e.group = try e.mod.function("tf_exl3_group");
        try e.group.allowDynamicShared(64 * 1024);
        e.rot_in = try e.mod.function("tf_exl3_experts_rot_in");
        e.grouped = .{
            try e.mod.function("tf_exl3_grouped_0"),
            try e.mod.function("tf_exl3_grouped_1"),
            try e.mod.function("tf_exl3_grouped_2"),
        };
        e.gateup = try e.mod.function("tf_exl3_gateup_epilogue");
        e.wide = try e.mod.function("tf_exl3_grouped_wide_2");
        e.k8_nt4 = try e.mod.function("tf_exl3_grouped_mul1_k8_nt4");
        e.k8_nt2 = try e.mod.function("tf_exl3_grouped_mul1_k8_nt2");
        e.capped = try e.mod.function("tf_exl3_gateup_capped");
        e.down_combine = try e.mod.function("tf_exl3_down_combine");
        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        e.sm_count = @intCast(@max(sms, 1));
        return e;
    }

    pub fn loadItemKernels(e: *Experts) !void {
        e.down_items = try e.mod.function("tf_exl3_down_items_2");
        e.gateup_fold = try e.mod.function("tf_exl3_gateup_fold_2");
        e.rot_in_items = try e.mod.function("tf_exl3_experts_rot_in_items");
        e.gateup_items = try e.mod.function("tf_exl3_gateup_epilogue_items");
    }

    pub fn unload(e: *Experts) void {
        e.mod.unload();
    }

    /// Per-slot FP32 outputs after the same BF16-up contract; the caller owns its routing-weight reduction.
    pub fn runSlots(e: *const Experts, s: Stream, l: Layer, x: u64, stride: usize, dtype: DType, pick: u64, rows: usize, sc: Scratch) !void {
        try e.run(s, l, x, stride, dtype, pick, 0, rows, 0, sc);
    }

    /// The routed experts of `rows` rows: group, rotate in, grouped gate/up, SwiGLU, grouped down, wts-weighted sum.
    pub fn run(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch) !void {
        try e.runWith(s, l, x, x_stride, x_dtype, pick, wts, rows, out, sc, 0, null);
    }

    /// run() on an item plan (`it`): the grouped kernels in standard mode, the slot rows in `ey` (0: scratch y).
    pub fn runWith(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch, ey: u64, it: ?Items) !void {
        const d = l.dims;
        const w = l.width;
        const slots = sc.slots;
        std.debug.assert(rows >= 1 and rows <= sc.rows);
        std.debug.assert(slots >= 1 and slots <= 32);
        std.debug.assert(l.experts >= 1 and l.experts <= 4096);
        // SwiGLU-OAI: Grouped only
        if (l.act_mode != 0 and l.act_mode != 1 and l.act_mode != 3) return error.BadExperts;
        const g_sk = try plan(d, w, true);
        const d_sk = try plan(w, d, false);
        const p = rows * slots;
        const maxu = @min(p, l.experts);
        const mt = (rows + 15) / 16;
        const i32d = struct {
            fn f(v: usize) i32 {
                return @intCast(v);
            }
        }.f;
        // An item plan: the picks grouped into 16- or 32-pair items, the grouped kernels in standard mode.
        const items = it != null;
        const tile: usize = if (items) it.?.tile else 16;
        const wide = tile == 32; // 32-pair items take the wide kernel, built for mul1
        if (items and (it.?.plan.members == 0 or it.?.plan.items == 0 or it.?.plan.counts == 0)) return error.TileNotBuilt;
        if ((tile != 16 and !wide) or (wide and l.codebook != .mul1)) return error.TileNotBuilt;
        const nx: usize = if (items) grouped.maxItems(p, l.experts + 1, tile) else maxu; // grid x and nexp_max
        const mtu: usize = if (items) 1 else mt; // member tiles a program (one item, or ceil(rows/16))
        const uids = if (items) it.?.plan.items else sc.ids;
        const ucount = if (items) it.?.plan.counts else sc.count;
        const members = if (items) it.?.plan.members else sc.members;
        const maxm_a: i32 = if (items) i32d(tile) else i32d(rows);
        const proj = if (wide) e.wide else e.grouped[@backingInt(l.codebook)];
        const cols: usize = if (wide) 64 else 128;
        const std_a: i32 = if (items) 1 else 0;
        const skip_a: i32 = if (items) i32d(l.experts) else -1;

        if (items) {
            const route_experts = if (it.?.reject_invalid) l.experts else l.experts + 1;
            try it.?.router.route(s, pick, p, route_experts, tile, it.?.plan);
        } else {
            var a: launch_.Args = .{};
            a.add(pick);
            a.add(sc.ids);
            a.add(sc.count);
            a.add(sc.members);
            a.add(i32d(rows));
            a.add(i32d(slots));
            a.add(i32d(l.experts));
            a.add(i32d(rows));
            try launch_.launch(e.group, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .shared = @intCast(rows * slots * 4) }, s, &a);
        }

        var r: launch_.Args = .{};
        r.add(x);
        r.add(i32d(x_stride));
        r.add(@as(i32, @backingInt(x_dtype)));
        r.add(pick);
        r.add(l.suh_g);
        r.add(l.suh_u);
        r.add(sc.xg);
        r.add(sc.xu);
        r.add(i32d(d));
        r.add(i32d(slots));
        r.add(i32d(l.experts));

        // Finish four gate/up splits in the original order within one block.
        const fold: ?Function = if (!l.shared_input and items and !wide and l.codebook == .mul1 and g_sk == 4 and (d / 16) % 16 == 0) e.gateup_fold else null;
        const fold_items: usize = @min(nx, @max(1, fold_x_bytes / (tile * d * 2)));
        const ep_sk: usize = if (fold != null) 1 else g_sk;
        // Chunk larger passes to reuse recently rotated inputs.
        const rot_run: ?Function = if (fold != null and p * d * 4 > 4 * fold_x_bytes) e.rot_in_items else null;
        const ep_run: ?Function = if (rot_run != null and l.act_mode != 3) e.gateup_items else null;
        if (rot_run == null) try launch_.launch(e.rot_in, .{ .grid = .{ .x = @intCast(p), .y = @intCast(d / 128), .z = if (l.shared_input) 1 else 2 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);

        const kw = prompt.widths(l);
        const narrow_k8 = !wide and l.codebook == .mul1 and e.sm_count >= high_sm_min;
        const gu_k8 = narrow_k8 and kw.gu == 8 and w % 64 == 0;
        const gu_fn = if (gu_k8) e.k8_nt4 else proj;
        const gu_cols: usize = if (gu_k8) 64 else cols;
        var g: launch_.Args = .{};
        g.add(sc.xg);
        g.add(if (l.shared_input) sc.xg else sc.xu);
        g.add(l.gate);
        g.add(l.up);
        g.add(l.gate_k2);
        g.add(l.up_k2);
        g.add(uids);
        g.add(ucount);
        g.add(members);
        g.add(sc.z);
        g.add(i32d(d));
        g.add(i32d(w));
        g.add(i32d(p));
        g.add(i32d(g_sk));
        g.add(maxm_a);
        g.add(i32d(slots));
        g.add(i32d(nx));
        g.add(@as(i32, 2));
        g.add(i32d(l.gu_stride));
        g.add(std_a);
        g.add(skip_a);
        if (fold == null) try launch_.launch(gu_fn, .{ .grid = .{ .x = @intCast(nx), .y = @intCast(w / gu_cols), .z = @intCast(2 * g_sk * mtu) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &g);

        var ep: launch_.Args = .{};
        ep.add(sc.z);
        ep.add(pick);
        ep.add(l.svh_g);
        ep.add(l.svh_u);
        ep.add(l.suh_d);
        ep.add(sc.xd);
        ep.add(i32d(p));
        ep.add(i32d(w));
        ep.add(i32d(ep_sk));
        ep.add(i32d(l.experts));
        ep.add(l.limit);
        ep.add(l.act_mode);
        if (l.act_mode == 3) for (l.caps) |c| ep.add(c); // tf_exl3_gateup_capped's CappedArgs
        if (fold) |f| {
            var first: usize = 0;
            while (first < nx) : (first += fold_items) {
                const n = @min(fold_items, nx - first);
                const pairs: launch_.Config = .{ .grid = .{ .x = @intCast(16 * n), .y = @intCast(d / 128), .z = 2 }, .block = .{ .x = 32, .y = 1, .z = 1 } };
                if (rot_run) |rf| {
                    var ra = r;
                    itemRun(&ra, uids, ucount, members, first);
                    try launch_.launch(rf, pairs, s, &ra);
                }
                var fa = g;
                fa.add(@as(i64, @intCast(first))); // FoldArgs.first
                try launch_.launch(f, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w / 128), .z = 2 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &fa);
                if (ep_run) |ef| {
                    var ea = ep;
                    itemRun(&ea, uids, ucount, members, first);
                    try launch_.launch(ef, .{ .grid = .{ .x = pairs.grid.x, .y = @intCast(w / 128), .z = 1 }, .block = pairs.block }, s, &ea);
                }
            }
        }
        if (ep_run == null) try launch_.launch(if (l.act_mode == 3) e.capped else e.gateup, .{ .grid = .{ .x = @intCast(p), .y = @intCast(w / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &ep);

        const dn_k8_nt2 = narrow_k8 and kw.d == 8 and rows <= 2 and d % 32 == 0;
        const dn_k8_nt4 = !dn_k8_nt2 and narrow_k8 and kw.d == 8 and d % 64 == 0;
        const dn_fn = if (dn_k8_nt2) e.k8_nt2 else if (dn_k8_nt4) e.k8_nt4 else proj;
        const dn_cols: usize = if (dn_k8_nt2) 32 else if (dn_k8_nt4) 64 else cols;
        var dn: launch_.Args = .{};
        dn.add(sc.xd);
        dn.add(sc.xd);
        dn.add(l.down);
        dn.add(l.down);
        dn.add(l.down_k2);
        dn.add(l.down_k2);
        dn.add(uids);
        dn.add(ucount);
        dn.add(members);
        dn.add(sc.z);
        dn.add(i32d(w));
        dn.add(i32d(d));
        dn.add(i32d(p));
        dn.add(i32d(d_sk));
        dn.add(maxm_a);
        dn.add(i32d(slots));
        dn.add(i32d(nx));
        dn.add(@as(i32, 1));
        dn.add(@as(i32, 0));
        dn.add(std_a);
        dn.add(skip_a);
        // Finish unweighted slot outputs directly when the down projection has one split.
        const down_items: ?Function = if (items and !wide and l.codebook == .mul1 and d_sk == 1 and wts == 0) e.down_items else null;
        if (down_items) |f| {
            dn.add(l.svh_d);
            dn.add(if (ey != 0) ey else sc.y);
            return launch_.launch(f, .{ .grid = .{ .x = @intCast(nx), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);
        }
        try launch_.launch(dn_fn, .{ .grid = .{ .x = @intCast(nx), .y = @intCast(d / dn_cols), .z = @intCast(d_sk * mtu) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);

        var cb: launch_.Args = .{};
        cb.add(sc.z);
        cb.add(pick);
        cb.add(l.svh_d);
        cb.add(if (ey != 0) ey else sc.y); // ey: write the caller's routed slot rows in place (no copy back)
        cb.add(wts);
        cb.add(out);
        cb.add(i32d(p));
        cb.add(i32d(d));
        cb.add(i32d(d_sk));
        cb.add(i32d(l.experts));
        cb.add(i32d(slots));
        try launch_.launch(e.down_combine, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = @intCast(32 * slots), .y = 1, .z = 1 } }, s, &cb);
    }
};

test "the plan matches experts.py's for known shapes" {
    try std.testing.expectEqual(@as(u32, 4), try plan(4096, 2048, true)); // GLM_GATEUP
    try std.testing.expectEqual(@as(u32, 1), try plan(2048, 4096, false)); // GLM_DOWN
    try std.testing.expectEqual(@as(u32, 4), try plan(512, 256, true));
    try std.testing.expectEqual(@as(u32, 1), try plan(256, 512, false));
    try std.testing.expectError(error.TileNotBuilt, plan(300, 256, true));
}

test "the scratch layout is 256-aligned and covered by scratchBytes" {
    const l: Layer = .{
        .gate = 0,
        .up = 0,
        .down = 0,
        .gate_k2 = 0,
        .up_k2 = 0,
        .down_k2 = 0,
        .suh_g = 0,
        .suh_u = 0,
        .svh_g = 0,
        .svh_u = 0,
        .suh_d = 0,
        .svh_d = 0,
        .experts = 9,
        .dims = 512,
        .width = 256,
        .codebook = .mul1,
    };
    const bytes = try scratchBytes(l, 64, 8);
    var buf: [4096]u8 align(256) = undefined;
    const sc = try scratch(@intFromPtr(&buf), l, 64, 8);
    try std.testing.expectEqual(@as(u64, @intFromPtr(&buf)), sc.xg);
    try std.testing.expectEqual(@as(u64, 0), sc.xg % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xu % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xd % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.z % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.y % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.ids % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.count % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.members % 256);
    try std.testing.expectEqual(@as(usize, @intFromPtr(&buf) + bytes), sc.members + @as(usize, 9) * 64 * 4);
}
