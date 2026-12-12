//! The EXL3 routed experts (exl3/experts.cu's device code): the group, the grouped GEMMs, the epilogues.
const std = @import("std");
const platform = @import("sys");
const driver = @import("driver.zig");
const abi = @import("abi.zig");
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

const c_stdio = struct {
    const FILE = opaque {};
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fclose(stream: *FILE) c_int;
};

fn loadExternalOr(d: *const Driver, comptime name: []const u8, embedded: []const u8) !Module {
    if (platform.getenv("TF_THOR_FATBIN_DIR")) |dir| {
        if (dir.len > 0) {
            var path_buf: [1024]u8 = undefined;
            if (std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}.fatbin", .{ dir, name }, 0)) |path_z| {
                if (c_stdio.fopen(path_z.ptr, "rb")) |fp| {
                    _ = c_stdio.fclose(fp);
                    return Module.loadExternal(d, name, null);
                }
            } else |_| {}
        }
    }
    if (!kernels.available) return error.BuiltWithoutKernels;
    return Module.load(d, embedded);
}

pub const DType = exl3.DType;
pub const Codebook = exl3.Codebook;
pub const prompt = @import("exl3_prompt.zig");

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

/// What one projection launches (experts.py default_config): the 8-tile 4-warp K splits, shape-fixed; n % 128 required.
pub fn plan(k: usize, n: usize, gateup: bool) !u32 {
    const cands = [_]usize{ if (gateup) 4 else 1, 2, 1 };
    for (cands) |sk| {
        if (k % (16 * sk * 4) == 0 and n % 128 == 0) return @intCast(sk);
    }
    return error.TileNotBuilt;
}

/// Parse `TF_EXL3_MOE_GSK` env override (`1`, `2`, or `4`); returns 0 when unset or invalid.
pub fn parseGskOverride(env_override: ?[]const u8) u32 {
    const raw = env_override orelse return 0;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return 0;
    const parsed = std.fmt.parseInt(u32, trimmed, 10) catch return 0;
    return switch (parsed) {
        1, 2, 4 => parsed,
        else => 0,
    };
}

/// Row-aware gate/up Split-K bounded by `plan(d, w, true)` (never exceeds worst-case `z` scratch).
/// On `<= 24`-SM GPUs (Thor): `g_sk=2` for `rows <= 2` (`128..256` CTAs) and `g_sk=1` for `rows >= 3` (zero Split-K partials!).
pub fn gateUpSkFor(sm_count: c_int, d: usize, w: usize, rows: usize, override: u32) !u32 {
    const max_sk = try plan(d, w, true);
    if (override == 1 or override == 2 or override == 4) {
        const sk = @min(override, max_sk);
        if (d % (16 * sk * 4) == 0) return sk;
    }
    if (sm_count > 0 and sm_count <= 24) {
        const want: u32 = if (rows <= 2) 2 else 1;
        const sk = @min(want, max_sk);
        if (d % (16 * sk * 4) == 0) return sk;
    }
    return max_sk;
}

fn deviceSmCount(d: *const Driver) c_int {
    var dev: abi.Device = 0;
    var sm_count: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success or
        d.api.cuDeviceGetAttribute(&sm_count, .multiprocessor_count, dev) != abi.success)
    {
        return 0;
    }
    return sm_count;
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
    grouped_k8: ?Function = null, // tf_exl3_grouped_2_k8: specialized 4-bit mul1 (no 15-way switch bloat)
    gateup: Function,
    down_combine: Function,
    wide: Function = undefined, // tf_exl3_grouped_wide_2: 32-member items by 64 columns, mul1
    capped: Function = undefined, // the gate/up epilogue for act_mode 3
    prompt: prompt.Kernels = undefined,
    plan_rotate: Function = undefined,
    plan_finish: Function = undefined,
    plan_finish_after: Function = undefined, // the same, the clamp on silu's output (experts.Layer.after: Ling)
    sm_count: c_int = 0,
    g_sk_override: u32 = 0,

    pub fn load(d: *const Driver) !Experts {
        var e: Experts = .{
            .mod = try loadExternalOr(d, "exl3_experts", kernels.exl3_experts),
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
        e.grouped_k8 = e.mod.function("tf_exl3_grouped_2_k8") catch null;
        e.gateup = try e.mod.function("tf_exl3_gateup_epilogue");
        e.wide = try e.mod.function("tf_exl3_grouped_wide_2");
        e.capped = try e.mod.function("tf_exl3_gateup_capped");
        e.down_combine = try e.mod.function("tf_exl3_down_combine");
        e.sm_count = deviceSmCount(d);
        e.g_sk_override = parseGskOverride(platform.getenv("TF_EXL3_MOE_GSK"));
        return e;
    }

    pub fn unload(e: *Experts) void {
        e.mod.unload();
    }

    /// Gate/up Split-K for this loaded device, honoring `TF_EXL3_MOE_GSK` and row-aware Thor scheduling.
    pub fn gateUpSk(e: *const Experts, d: usize, w: usize, rows: usize) !u32 {
        return gateUpSkFor(e.sm_count, d, w, rows, e.g_sk_override);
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
        if (ey == 0 and sc.y == 0) return error.BadExperts;
        const g_sk = try e.gateUpSk(d, w, rows);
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
        const can_k8 = !wide and l.codebook == .mul1 and e.grouped_k8 != null;
        const proj_gu = if (can_k8 and (l.uniform_k2_gu == 8 or l.uniform_k2 == 8)) e.grouped_k8.? else proj;
        const proj_dn = if (can_k8 and (l.uniform_k2_d == 8 or l.uniform_k2 == 8)) e.grouped_k8.? else proj;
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
        try launch_.launch(e.rot_in, .{ .grid = .{ .x = @intCast(p), .y = @intCast(d / 128), .z = 2 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);

        var g: launch_.Args = .{};
        g.add(sc.xg);
        g.add(sc.xu);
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
        try launch_.launch(proj_gu, .{ .grid = .{ .x = @intCast(nx), .y = @intCast(w / cols), .z = @intCast(2 * g_sk * mtu) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &g);

        var ep: launch_.Args = .{};
        ep.add(sc.z);
        ep.add(pick);
        ep.add(l.svh_g);
        ep.add(l.svh_u);
        ep.add(l.suh_d);
        ep.add(sc.xd);
        ep.add(i32d(p));
        ep.add(i32d(w));
        ep.add(i32d(g_sk));
        ep.add(i32d(l.experts));
        ep.add(l.limit);
        ep.add(l.act_mode);
        if (l.act_mode == 3) for (l.caps) |c| ep.add(c); // tf_exl3_gateup_capped's CappedArgs
        try launch_.launch(if (l.act_mode == 3) e.capped else e.gateup, .{ .grid = .{ .x = @intCast(p), .y = @intCast(w / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &ep);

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
        try launch_.launch(proj_dn, .{ .grid = .{ .x = @intCast(nx), .y = @intCast(d / cols), .z = @intCast(d_sk * mtu) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);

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

test "Qwen4-35B-A3B fusedBytes/fusedScratch and runWith (slots=9, act_mode=1, tile 16 & 32, skip_a=256)" {
    const Trace = struct {
        var n: usize = 0;
        var fns: [16]usize = undefined;
        var grids: [16][3]u32 = undefined;
        var blocks: [16]u32 = undefined;
        var gu_skip: i32 = -99;
        var dn_skip: i32 = -99;
        var ep_act_mode: i32 = -99;
        var dc_y: u64 = 0;
        var dc_wts: u64 = 1;
        var dc_slots: i32 = 0;

        fn reset() void {
            n = 0;
            gu_skip = -99;
            dn_skip = -99;
            ep_act_mode = -99;
            dc_y = 0;
            dc_wts = 1;
            dc_slots = 0;
        }
        fn launchFn(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const id = @intFromPtr(f);
            fns[n] = id;
            grids[n] = .{ gx, gy, gz };
            blocks[n] = bx;
            if (id == 3 or id == 4) {
                const mats = @as(*const i32, @ptrCast(@alignCast(args.?[17].?))).*;
                const skip = @as(*const i32, @ptrCast(@alignCast(args.?[20].?))).*;
                if (mats == 2) gu_skip = skip else dn_skip = skip;
            } else if (id == 5) {
                ep_act_mode = @as(*const i32, @ptrCast(@alignCast(args.?[11].?))).*;
            } else if (id == 6) {
                dc_y = @as(*const u64, @ptrCast(@alignCast(args.?[3].?))).*;
                dc_wts = @as(*const u64, @ptrCast(@alignCast(args.?[4].?))).*;
                dc_slots = @as(*const i32, @ptrCast(@alignCast(args.?[10].?))).*;
            }
            n += 1;
            return 0;
        }
    };

    var d: Driver = undefined;
    d.api.cuLaunchKernel = Trace.launchFn;
    var exp: Experts = undefined;
    exp.rot_in = .{ .d = &d, .handle = @ptrFromInt(2) };
    exp.grouped = .{ .{ .d = &d, .handle = @ptrFromInt(30) }, .{ .d = &d, .handle = @ptrFromInt(31) }, .{ .d = &d, .handle = @ptrFromInt(3) } };
    exp.grouped_k8 = null;
    exp.wide = .{ .d = &d, .handle = @ptrFromInt(4) };
    exp.gateup = .{ .d = &d, .handle = @ptrFromInt(5) };
    exp.down_combine = .{ .d = &d, .handle = @ptrFromInt(6) };
    exp.sm_count = 0;
    exp.g_sk_override = 0;

    var router: grouped.Router = undefined;
    router.plan_small = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rows = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rank = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_offsets = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_scatter = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rank_rows = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_scatter_rows = .{ .d = &d, .handle = @ptrFromInt(1) };

    const l: Layer = .{
        .gate = 0x10,
        .up = 0x20,
        .down = 0x30,
        .gate_k2 = 0x40,
        .up_k2 = 0x50,
        .down_k2 = 0x60,
        .suh_g = 0x70,
        .suh_u = 0x80,
        .svh_g = 0x90,
        .svh_u = 0xa0,
        .suh_d = 0xb0,
        .svh_d = 0xc0,
        .experts = 256,
        .dims = 2048,
        .width = 512,
        .codebook = .mul1,
        .act_mode = 1,
    };

    const fbytes = try fusedBytes(l, 64, 9);
    const sc = try fusedScratch(0x1000_0000, l, 64, 9);
    try std.testing.expectEqual(@as(u64, 0), sc.y);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + fbytes), sc.members + 256 * 64 * 4);
    const pl: grouped.Plan = .{ .members = 0x2000, .items = 0x3000, .counts = 0x4000, .rank = 0x5000, .hist = 0x6000 };
    const s: Stream = .{ .d = &d, .handle = null };
    const ey: u64 = 0x9000_0000;

    // Missing both ey and sc.y is refused before any launch
    try std.testing.expectError(error.BadExperts, exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, 1, 0, sc, 0, .{ .router = &router, .plan = pl, .tile = 16 }));

    for ([_]struct { rows: usize, tile: usize, proj_id: usize, gu_gy: u32, dn_gy: u32 }{
        .{ .rows = 1, .tile = 16, .proj_id = 3, .gu_gy = 4, .dn_gy = 16 },
        .{ .rows = 64, .tile = 16, .proj_id = 3, .gu_gy = 4, .dn_gy = 16 },
        .{ .rows = 64, .tile = 32, .proj_id = 4, .gu_gy = 8, .dn_gy = 32 },
    }) |c| {
        Trace.reset();
        try exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, c.rows, 0, sc, ey, .{ .router = &router, .plan = pl, .tile = c.tile });
        try std.testing.expectEqual(@as(i32, 256), Trace.gu_skip);
        try std.testing.expectEqual(@as(i32, 256), Trace.dn_skip);
        try std.testing.expectEqual(@as(i32, 1), Trace.ep_act_mode);
        try std.testing.expectEqual(ey, Trace.dc_y);
        try std.testing.expectEqual(@as(u64, 0), Trace.dc_wts);
        try std.testing.expectEqual(@as(i32, 9), Trace.dc_slots);
        // Verify the two grouped launches (gate/up and down) used the expected kernel & column grid
        const gu_idx = Trace.n - 4;
        const dn_idx = Trace.n - 2;
        try std.testing.expectEqual(c.proj_id, Trace.fns[gu_idx]);
        try std.testing.expectEqual(c.gu_gy, Trace.grids[gu_idx][1]);
        try std.testing.expectEqual(@as(u32, 8), Trace.grids[gu_idx][2]); // 2 mats * sk_gu(4) * 1
        try std.testing.expectEqual(c.proj_id, Trace.fns[dn_idx]);
        try std.testing.expectEqual(c.dn_gy, Trace.grids[dn_idx][1]);
        try std.testing.expectEqual(@as(u32, 1), Trace.grids[dn_idx][2]); // 1 mat * sk_d(1) * 1
        try std.testing.expectEqual(@as(u32, 32 * 9), Trace.blocks[Trace.n - 1]); // down_combine: 9 warps
    }
}

test "gateUpSk honors Thor 20-SM row-aware Split-K and TF_EXL3_MOE_GSK override, and runWith dispatches grouped_k8" {
    try std.testing.expectEqual(@as(u32, 0), parseGskOverride(null));
    try std.testing.expectEqual(@as(u32, 0), parseGskOverride(""));
    try std.testing.expectEqual(@as(u32, 0), parseGskOverride("3"));
    try std.testing.expectEqual(@as(u32, 0), parseGskOverride("8"));
    try std.testing.expectEqual(@as(u32, 1), parseGskOverride("1"));
    try std.testing.expectEqual(@as(u32, 2), parseGskOverride(" 2 "));
    try std.testing.expectEqual(@as(u32, 4), parseGskOverride("4"));

    // Thor (20 SMs): rows <= 2 -> g_sk=2; rows >= 3 -> g_sk=1
    try std.testing.expectEqual(@as(u32, 2), try gateUpSkFor(20, 2048, 512, 1, 0));
    try std.testing.expectEqual(@as(u32, 2), try gateUpSkFor(20, 2048, 512, 2, 0));
    try std.testing.expectEqual(@as(u32, 1), try gateUpSkFor(20, 2048, 512, 3, 0));
    try std.testing.expectEqual(@as(u32, 1), try gateUpSkFor(20, 2048, 512, 11, 0));
    try std.testing.expectEqual(@as(u32, 1), try gateUpSkFor(24, 2048, 512, 16, 0));
    // Large GPUs (>24 SMs) and unknown SM count keep plan() default (4)
    try std.testing.expectEqual(@as(u32, 4), try gateUpSkFor(25, 2048, 512, 11, 0));
    try std.testing.expectEqual(@as(u32, 4), try gateUpSkFor(128, 2048, 512, 1, 0));
    try std.testing.expectEqual(@as(u32, 4), try gateUpSkFor(0, 2048, 512, 11, 0));
    // Env overrides always apply and never exceed plan(d, w, true)
    try std.testing.expectEqual(@as(u32, 1), try gateUpSkFor(20, 2048, 512, 1, 1));
    try std.testing.expectEqual(@as(u32, 4), try gateUpSkFor(20, 2048, 512, 11, 4));
    try std.testing.expectEqual(@as(u32, 2), try gateUpSkFor(128, 2048, 512, 11, 2));
    try std.testing.expectEqual(@as(u32, 1), try gateUpSkFor(20, 64, 128, 1, 4)); // max_sk=1 bounds override
    try std.testing.expectError(error.TileNotBuilt, gateUpSkFor(20, 300, 256, 1, 0));

    const Trace = struct {
        var n: usize = 0;
        var fns: [16]usize = undefined;
        var grids: [16][3]u32 = undefined;
        var gu_sk_arg: i32 = -1;
        var ep_sk_arg: i32 = -1;

        fn reset() void {
            n = 0;
            gu_sk_arg = -1;
            ep_sk_arg = -1;
        }
        fn launchFn(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const id = @intFromPtr(f);
            fns[n] = id;
            grids[n] = .{ gx, gy, gz };
            if (id == 3 or id == 4 or id == 7) {
                const mats = @as(*const i32, @ptrCast(@alignCast(args.?[17].?))).*;
                if (mats == 2) gu_sk_arg = @as(*const i32, @ptrCast(@alignCast(args.?[13].?))).*;
            } else if (id == 5) {
                ep_sk_arg = @as(*const i32, @ptrCast(@alignCast(args.?[8].?))).*;
            }
            n += 1;
            return 0;
        }
    };

    var d: Driver = undefined;
    d.api.cuLaunchKernel = Trace.launchFn;
    var exp: Experts = undefined;
    exp.rot_in = .{ .d = &d, .handle = @ptrFromInt(2) };
    exp.grouped = .{ .{ .d = &d, .handle = @ptrFromInt(30) }, .{ .d = &d, .handle = @ptrFromInt(31) }, .{ .d = &d, .handle = @ptrFromInt(3) } };
    exp.grouped_k8 = .{ .d = &d, .handle = @ptrFromInt(7) };
    exp.wide = .{ .d = &d, .handle = @ptrFromInt(4) };
    exp.gateup = .{ .d = &d, .handle = @ptrFromInt(5) };
    exp.down_combine = .{ .d = &d, .handle = @ptrFromInt(6) };
    exp.sm_count = 20;
    exp.g_sk_override = 0;

    var router: grouped.Router = undefined;
    router.plan_small = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rows = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rank = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_offsets = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_scatter = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_rank_rows = .{ .d = &d, .handle = @ptrFromInt(1) };
    router.plan_scatter_rows = .{ .d = &d, .handle = @ptrFromInt(1) };

    var l: Layer = .{
        .gate = 0x10,
        .up = 0x20,
        .down = 0x30,
        .gate_k2 = 0x40,
        .up_k2 = 0x50,
        .down_k2 = 0x60,
        .suh_g = 0x70,
        .suh_u = 0x80,
        .svh_g = 0x90,
        .svh_u = 0xa0,
        .suh_d = 0xb0,
        .svh_d = 0xc0,
        .experts = 256,
        .dims = 2048,
        .width = 512,
        .codebook = .mul1,
        .uniform_k2 = 8,
        .uniform_k2_gu = 8,
        .uniform_k2_d = 8,
        .act_mode = 1,
    };
    const sc = try fusedScratch(0x1000_0000, l, 16, 9);
    const pl: grouped.Plan = .{ .members = 0x2000, .items = 0x3000, .counts = 0x4000, .rank = 0x5000, .hist = 0x6000 };
    const s: Stream = .{ .d = &d, .handle = null };
    const ey: u64 = 0x9000_0000;

    // Thor M=1: g_sk=2 (grid.z = 2*2 = 4), both gate/up and down dispatch grouped_k8 (id=7)
    Trace.reset();
    try exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, 1, 0, sc, ey, .{ .router = &router, .plan = pl, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 7), Trace.fns[Trace.n - 4]);
    try std.testing.expectEqual(@as(u32, 4), Trace.grids[Trace.n - 4][2]);
    try std.testing.expectEqual(@as(i32, 2), Trace.gu_sk_arg);
    try std.testing.expectEqual(@as(i32, 2), Trace.ep_sk_arg);
    try std.testing.expectEqual(@as(usize, 7), Trace.fns[Trace.n - 2]);

    // Thor M=11 (verify step): g_sk=1 (grid.z = 2*1 = 2), both dispatch grouped_k8 (id=7)
    Trace.reset();
    try exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, 11, 0, sc, ey, .{ .router = &router, .plan = pl, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 7), Trace.fns[Trace.n - 4]);
    try std.testing.expectEqual(@as(u32, 2), Trace.grids[Trace.n - 4][2]);
    try std.testing.expectEqual(@as(i32, 1), Trace.gu_sk_arg);
    try std.testing.expectEqual(@as(i32, 1), Trace.ep_sk_arg);
    try std.testing.expectEqual(@as(usize, 7), Trace.fns[Trace.n - 2]);

    // Mixed uniform widths (gu=8, d=6): gate/up takes grouped_k8 (7), down falls back to grouped[2] (3)
    l.uniform_k2 = 0;
    l.uniform_k2_gu = 8;
    l.uniform_k2_d = 6;
    Trace.reset();
    try exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, 4, 0, sc, ey, .{ .router = &router, .plan = pl, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 7), Trace.fns[Trace.n - 4]);
    try std.testing.expectEqual(@as(usize, 3), Trace.fns[Trace.n - 2]);

    // Wide tile=32 keeps wide kernel (id=4) even when uniform_k2 == 8
    l.uniform_k2 = 8;
    l.uniform_k2_d = 8;
    Trace.reset();
    try exp.runWith(s, l, 0x100, 2048, .bf16, 0x200, 0, 16, 0, sc, ey, .{ .router = &router, .plan = pl, .tile = 32 });
    try std.testing.expectEqual(@as(usize, 4), Trace.fns[Trace.n - 4]);
    try std.testing.expectEqual(@as(usize, 4), Trace.fns[Trace.n - 2]);
}
