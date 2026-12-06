//! --drafter on Flash Next CUDA: Qwen's DFlash2 drafter (families/qwen3_5/cuda_draft.zig) over a host that lends it
//! the target's BF16 embedding rows and its language head, quantized to affine-4 as the drafter's own weights are.
//! Adapted from drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (Apache-2.0) for dual-shape Flash Next.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const q35 = @import("qwen35");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const prompt = @import("cuda_prompt.zig");
const Glue = @import("cuda_glue.zig").Glue;
const head2bit_mod = @import("cuda_dflash_head2.zig");

const draft = q35.draft;
const Proj = q35.engine.Proj;
const Draft = draft.DraftOf(Host);

/// What the drafter's frame reads of an engine (cuda_draft.zig's DraftOf).
pub const Host = struct {
    d: *const cuda.Driver,
    stream: cuda.Stream,
    g: q35.engine.Geometry,
    affine: cuda.qlinear.Affine4Kernels,
    draws: cuda.sample.Draws,
    fns: struct { sums: cuda.Function, norm: cuda.Function, mlp_act: cuda.Function },
    head: Proj,
    head2bit: ?*head2bit_mod.Head2Bit = null,
    learning: ?*const anyopaque = null,
    pockets: struct {
        pub fn any(_: @This()) bool {
            return false;
        }
    } = .{},
    mods: [6]cuda.Module,
    /// The head's affine-4 tiles.
    arena: cuda.DeviceBuffer,
    arena_at: usize = 0,
    glue: *const Glue,
    /// The target's embedding rows [vocab, dims] bf16 on the device.
    table: u64,
    ring_rows: usize,

    pub fn alloc(e: *Host, bytes: usize) !u64 {
        const at = (e.arena_at + 255) & ~@as(usize, 255);
        if (at + bytes > e.arena.len) return error.ArenaExhausted;
        e.arena_at = at + bytes;
        return e.arena.ptr + at;
    }

    pub fn run(e: *Host, f: cuda.Function, grid: [3]usize, block: [3]usize, args: anytype) !void {
        var a: cuda.Args = .{};
        inline for (args) |v| a.add(v);
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(block[0]), .y = @intCast(block[1]), .z = @intCast(block[2]) } };
        try cuda.launch.launch(f, cfg, e.stream, &a);
    }

    /// Token rows of the target's embedding, one stream each.
    pub fn embed(e: *Host, ids: u64, out: u64, rows: usize, _: u64) !void {
        try e.glue.embedDense(e.stream, ids, e.table, out, wt.dims, 1, rows);
    }

    pub fn tapRows(e: *const Host) usize {
        return e.ring_rows;
    }

    pub fn projSums(e: *Host, l: Proj, x: u64, xs: u64, out: u64, rows: usize, _: bool, _: u64) !void {
        switch (l) {
            .a4 => |q| try draft.precision.affine(e, q, x, xs, out, rows, true, .proposal),
            else => return error.UnsupportedQuantization,
        }
    }

    pub fn projManySums(e: *Host, ls: []const Proj, x: u64, xs: u64, outs: []const u64, rows: usize, _: bool, _: u64) !void {
        for (ls, outs, 0..) |l, out, i| switch (l) {
            .a4 => |q| try draft.precision.affine(e, q, x, xs, out, rows, i == 0, .proposal),
            else => return error.UnsupportedQuantization,
        };
    }

    fn deinit(e: *Host) void {
        if (e.head2bit) |h| h.deinit();
        e.affine.deinit();
        e.arena.free();
        for (&e.mods) |*m| m.unload();
    }
};

pub const Opened = struct {
    drafter: lanes.drafter.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
};

/// What the drafter's holds asked and its next absorbs kept, by depth: logged when the drafter closes.
const Stats = struct {
    asked: [16]u64 = @splat(0),
    kept: [16]u64 = @splat(0),
    last: std.AutoHashMapUnmanaged(*lanes.Stream, u32) = .empty,
};

const Held = struct {
    gpa: std.mem.Allocator,
    host: *Host,
    draft: *Draft,
    shared_cap: u32 = 0,
    shared_depth_ladder: [6]u32 = .{ 0, 0, 0, 0, 0, 0 },
    stats: Stats = .{},
    table: lanes.drafter.Drafter.VTable = undefined,
    inner: lanes.drafter.Drafter = undefined,

    fn of(p: *anyopaque) *Held {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return of(p).inner.taps();
    }
    fn facts(p: *anyopaque) lanes.drafter.Facts {
        const h = of(p);
        var f = h.inner.facts();
        if (h.shared_cap > 0) f.shared_cap = h.shared_cap;
        if (h.shared_depth_ladder[0] > 0) f.shared_depth_ladder = h.shared_depth_ladder;
        return f;
    }
    fn openStream(p: *anyopaque, s: *lanes.Stream) anyerror!void {
        return of(p).inner.open(s);
    }
    fn absorb(p: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const h = of(p);
        for (items) |it| if (!it.prompt) if (h.stats.last.fetchRemove(it.stream)) |asked| {
            // a window's kept rows: the pending token's and each accepted draft's
            const depth = @min(asked.value, 15);
            h.stats.asked[depth] += 1;
            h.stats.kept[depth] += (if (it.rows) |r| r.len else it.features.rows) -| 1;
        };
        return h.inner.vtable.absorb(h.inner.ptr, items);
    }
    fn hold(p: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const h = of(p);
        for (items) |it| h.stats.last.put(h.gpa, it.stream, it.depth) catch {};
        return h.inner.vtable.hold(h.inner.ptr, items);
    }
    fn held(p: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) anyerror!void {
        return of(p).inner.held(streams, out);
    }
    fn release(p: *anyopaque, s: *lanes.Stream) void {
        const h = of(p);
        _ = h.stats.last.remove(s);
        h.inner.release(s);
    }
};

fn attribute(d: *const cuda.Driver, which: anytype) !usize {
    var device: cuda.abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
    var v: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&v, which, device), "cuDeviceGetAttribute");
    return @intCast(v);
}

/// The drafter in `dir` over `engine`, on the engine's stream: its frames queue behind the passes whose taps they read.
pub fn open(gpa: std.mem.Allocator, io: std.Io, engine: *prompt.Engine, stream: cuda.Stream, glue: *const Glue, ring_rows: usize, dir: []const u8, bits: u8) !Opened {
    if (bits != 4) return error.DrafterBitsUnsupported;
    if (!q35.draft_config.declared(gpa, io, dir)) return error.UnsupportedDrafterFormat;
    const model = engine.model();
    if (!model.table_dense) return error.UnsupportedDrafterFormat;
    const d: *const cuda.Driver = engine.driver;
    const host = try gpa.create(Host);
    errdefer gpa.destroy(host);
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack, kk.qwen35, kk.sample };
    var mods: [images.len]cuda.Module = undefined;
    var loaded: usize = 0;
    errdefer for (mods[0..loaded]) |*m| m.unload();
    for (images, &mods) |image, *m| {
        m.* = try cuda.Module.load(d, image);
        loaded += 1;
    }
    const sms = try attribute(d, .multiprocessor_count);
    const cc_maj = try attribute(d, .compute_capability_major);
    const cc_min = try attribute(d, .compute_capability_minor);
    const gb10 = cc_maj == 12 and cc_min == 1;
    const thor = cc_maj == 11 and cc_min == 0;
    const h2b_env = if (std.c.getenv("TF_THOR_DFLASH_HEAD_2BIT")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    const bf16_head: ?cuda.qmmf.Weight = if (model.head.native) |nw| (if (nw.mode == .bf16) nw else null) else null;
    const use_head2bit = thor and h2b_env and bf16_head != null;
    var affine = try cuda.qlinear.Affine4Kernels.resolve(d, mods[0], mods[1], mods[2], mods[3], sms, gb10);
    errdefer affine.deinit();
    var arena = if (use_head2bit)
        cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 }
    else
        try cuda.DeviceBuffer.alloc(d, draft.weights.packedBytes(wt.vocab, wt.dims) + 1024);
    errdefer arena.free();
    host.* = .{
        .d = d,
        .stream = stream,
        .g = .{ .hidden = wt.dims, .intermediate = wt.moe_w, .layers = wt.layers_n, .vocab = wt.vocab, .k_heads = gdn.nk, .v_heads = gdn.nv, .q_heads = wt.q_heads, .kv_heads = wt.kv_heads, .eps = wt.eps, .tied = false, .context = wt.window, .linear = @splat(false) },
        .affine = affine,
        .draws = try cuda.sample.Draws.resolve(mods[5]),
        .fns = .{ .sums = try mods[4].function("tf_q35_sums"), .norm = try mods[4].function("tf_q35_norm"), .mlp_act = try mods[4].function("tf_q35_mlp_act") },
        .head = .{ .bf = .{ .w = 0, .n = wt.vocab, .k = wt.dims } },
        .mods = mods,
        .arena = arena,
        .glue = glue,
        .table = model.table_w,
        .ring_rows = ring_rows,
    };
    errdefer if (host.head2bit) |h| h.deinit();
    {
        var store = try wt.Store.open(gpa, io, engine.model_dir);
        defer store.deinit();
        const t = try store.tensor("language_model.lm_head.weight");
        if (!t.is(.bf16, &.{ wt.vocab, wt.dims })) return error.UnsupportedDrafterFormat;
        if (use_head2bit) {
            const nw = bf16_head.?;
            host.head2bit = try head2bit_mod.Head2Bit.init(gpa, d, stream, t.bytes, nw.codes, nw.scale, wt.vocab, wt.dims);
        } else {
            // fallback: MLX affine-4, groups of 64
            var stage = try cuda.DeviceBuffer.alloc(d, draft.weights.rawBytes(wt.vocab, wt.dims));
            defer stage.free();
            host.head = .{ .a4 = try draft.weights.linearRows(gpa, host, &stage, host, std.mem.bytesAsSlice(u16, t.bytes), wt.vocab, wt.dims) };
        }
    }
    const drafter = try Draft.init(gpa, io, host, dir);
    errdefer drafter.deinit();
    drafter.chains = true; // the target's verify takes a chain's rows alone
    drafter.target_taps = ring_rows * drafter.c.n_taps * wt.dims * 2;
    var shared_cap: u32 = 0;
    var shared_depth_ladder: [6]u32 = .{ 0, 0, 0, 0, 0, 0 };
    if (thor and drafter.c.kind == .dflash2) {
        const env = @import("sys").environment;
        if (env.rawText("TF_DFLASH_GRAPH") == null) drafter.graphs.on = true;
        if (env.rawText("TF_Q35_DFLASH_ABSORB_BATCH") == null) drafter.absorb_batch = true;
        const wide_v = if (std.c.getenv("TF_THOR_DFLASH_WIDE_VERIFY")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        host.affine.wide_verify = wide_v;
        const ctrim = if (std.c.getenv("TF_THOR_DFLASH_CAUSAL_TRIM")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        drafter.causal_trim = ctrim and drafter.c.causal;
        const sl_raw = std.c.getenv("TF_THOR_DFLASH_VOCAB_SHORTLIST");
        const sl_default: usize = 98304;
        const sl_val: usize = if (sl_raw) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch sl_default) else sl_default;
        if (sl_val == 0) {
            drafter.shortlist_n = if (host.head2bit != null) wt.vocab else 98304;
            drafter.shortlist_rate = false;
        } else {
            const sl_max: usize = if (host.head2bit != null) wt.vocab else 98304;
            const clamped = @min(@max((sl_val / 128) * 128, 16384), sl_max);
            drafter.shortlist_n = clamped;
            drafter.shortlist_rate = clamped < 248032;
        }
        const gpu_sel_env = if (std.c.getenv("TF_THOR_DFLASH_GPU_SELECT")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        if (host.head2bit) |h2b| {
            if (gpu_sel_env and drafter.chains and drafter.trace == null and drafter.c.block == 8) {
                try h2b.enableGpuSelect(drafter.w.predecessor, drafter.w.successor);
                // Free host codebooks once uploaded to device (~254 MB host RAM saved).
                gpa.free(drafter.w.predecessor);
                gpa.free(drafter.w.successor);
                drafter.w.predecessor = &.{};
                drafter.w.successor = &.{};
            }
        }
        try drafter.retimeHold();
        // Batch-scaled causal DFlash2 ladder (C1-2->7, C3-4->3, C5-8->3, C9+->1): keeps every tier <= 32 rows.
        const cap_env = std.c.getenv("TF_THOR_DFLASH_SHARED_CAP");
        const ladder_env = std.c.getenv("TF_THOR_DFLASH_DEPTH_LADDER");
        const default_cap: u32 = if (drafter.causal_trim and drafter.c.block == 8) 3 else 0;
        const ladder_off = if (ladder_env) |v| std.mem.eql(u8, std.mem.span(v), "0") or std.mem.eql(u8, std.mem.span(v), "false") else false;
        if (cap_env) |v| {
            shared_cap = std.fmt.parseInt(u32, std.mem.span(v), 10) catch default_cap;
        }
        if (!ladder_off and drafter.causal_trim and drafter.c.block == 8 and (cap_env == null or ladder_env != null)) {
            shared_depth_ladder = parseLadder(if (ladder_env) |v| std.mem.span(v) else null);
        } else if (cap_env == null) {
            shared_cap = default_cap;
        }
        const gsel_on = if (host.head2bit) |h2b| h2b.gpu_select else false;
        std.log.info("flashnext(thor): DFlash2 head2bit={}, gpu_select={}, shortlist={d} (rate={}), causal_trim={}, ladder={d}/{d}/{d}/{d}/{d}/{d}, shared_cap={d}, wide_verify={}, graphs={}, absorb_batch={}", .{ host.head2bit != null, gsel_on, drafter.shortlist_n, drafter.shortlist_rate, drafter.causal_trim, shared_depth_ladder[0], shared_depth_ladder[1], shared_depth_ladder[2], shared_depth_ladder[3], shared_depth_ladder[4], shared_depth_ladder[5], shared_cap, host.affine.wide_verify, drafter.graphs.on, drafter.absorb_batch });
    }
    const held = try gpa.create(Held);
    held.* = .{ .gpa = gpa, .host = host, .draft = drafter, .shared_cap = shared_cap, .shared_depth_ladder = shared_depth_ladder };
    std.log.info("flashnext: DFlash2 drafter, block {d}, {s} block attention, a hold level {d:.2} ms", .{ drafter.c.block, if (drafter.c.causal) "causal" else "whole", drafter.step_ms });
    held.inner = drafter.drafter();
    held.table = .{ .taps = Held.taps, .facts = Held.facts, .open = Held.openStream, .absorb = Held.absorb, .hold = Held.hold, .held = Held.held, .release = Held.release };
    return .{ .drafter = .{ .kind = "DFlash2", .ptr = held, .vtable = &held.table }, .ctx = held, .close = close, .reserve = reserve };
}

pub const CostPoint = struct { width: u32, ms: f64 };

/// The target's window ms for the depth rule: `one` for a row and `row` for each more, up to two blocks of rows.
pub fn setCosts(p: *anyopaque, one: f64, row: f64) void {
    const h: *Held = @ptrCast(@alignCast(p));
    for (1..2 * h.draft.c.block + 1) |rows| h.draft.setCost(@intCast(rows), one + row * @as(f64, @floatFromInt(rows - 1)));
    std.log.info("flashnext: a window of one row takes {d:.1} ms, {d:.2} ms a row more", .{ one, row });
}

/// Piecewise-linear window ms across 1..16 (dense for solo family_costs) + sparse anchors > 16 up to 256 (for extendCosts).
pub fn setCostsTable(p: *anyopaque, points: []const CostPoint) void {
    const h: *Held = @ptrCast(@alignCast(p));
    if (points.len == 0) return;
    const max_w = points[points.len - 1].width;
    const dense_end = @min(max_w, @as(u32, 16));
    var seg: usize = 0;
    var w: u32 = 1;
    while (w <= dense_end) : (w += 1) {
        while (seg + 1 < points.len and points[seg + 1].width < w) seg += 1;
        const ms = if (w <= points[0].width)
            points[0].ms
        else if (seg + 1 >= points.len)
            points[points.len - 1].ms
        else blk: {
            const a = points[seg];
            const b = points[seg + 1];
            const span: f64 = @floatFromInt(b.width - a.width);
            break :blk a.ms + (b.ms - a.ms) * @as(f64, @floatFromInt(w - a.width)) / span;
        };
        h.draft.setCost(w, ms);
    }
    for (points) |pt| {
        if (pt.width > dense_end) h.draft.setCost(pt.width, pt.ms);
    }
    std.log.info("flashnext(thor): Head2+graph window costs calibrated: 1:{d:.2}ms 8:{d:.2}ms 16:{d:.2}ms 32:{d:.2}ms 64:{d:.2}ms 128:{d:.2}ms {d}:{d:.2}ms", .{
        costAt(points, 1), costAt(points, 8), costAt(points, 16), costAt(points, 32), costAt(points, 64), costAt(points, 128), max_w, points[points.len - 1].ms,
    });
}

fn costAt(points: []const CostPoint, w: u32) f64 {
    for (points) |pt| if (pt.width == w) return pt.ms;
    return points[points.len - 1].ms;
}

/// Default batch-scaled DFlash2 depth ladder [C1-2, C3-4, C5-8, C9-16, C17-32, C33+]; accepts 4- or 6-value TF_THOR_DFLASH_DEPTH_LADDER.
pub fn parseLadder(raw: ?[]const u8) [6]u32 {
    const default: [6]u32 = .{ 7, 3, 3, 2, 3, 3 };
    const s = raw orelse return default;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return default;
    var out = default;
    var it = std.mem.splitScalar(u8, s, ',');
    var i: usize = 0;
    while (it.next()) |tok| : (i += 1) {
        if (i >= 6) return default;
        const v = std.fmt.parseInt(u32, std.mem.trim(u8, tok, " \t"), 10) catch return default;
        if (v == 0 or v > 7) return default;
        out[i] = v;
    }
    if (i == 4) {
        out[4] = out[3];
        out[5] = out[3];
        return out;
    }
    return if (i == 6) out else default;
}

fn reserve(p: *anyopaque, streams: u32) anyerror!void {
    const h: *Held = @ptrCast(@alignCast(p));
    try h.draft.reserve(streams);
}

fn close(p: *anyopaque) void {
    const h: *Held = @ptrCast(@alignCast(p));
    for (h.stats.asked, h.stats.kept, 0..) |asked, kept, depth| {
        if (asked != 0) std.log.info("flashnext: DFlash2 holds of {d} drafts: {d} verified, {d:.2} drafts kept a round", .{ depth, asked, @as(f64, @floatFromInt(kept)) / @as(f64, @floatFromInt(asked)) });
    }
    h.stats.last.deinit(h.gpa);
    h.draft.deinit();
    h.host.deinit();
    h.gpa.destroy(h.host);
    h.gpa.destroy(h);
}
