//! The forward's KV in the paged pool: comp and index-key families in kv.DevicePool, split KV and its exchanges.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const cuda = @import("cuda");
const tp = @import("tp");
const kv = @import("kv");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const buffers = @import("buffers.zig");
const run = @import("run.zig");
const Config = @import("config.zig").Config;

const sessions = kv.sessions;

pub const Error = error{ PoolTooSmall, BadGlue, NoPool };

pub const Options = struct {
    /// TF_DSV41_POOL_TOKENS (whole pages of every residue)
    tokens: u64,
    /// TF_DSV41_KV_SPLIT (needs TP > 1)
    split: bool = false,
    /// the live slot's capacity in positions (Forward's limit)
    capacity: u64,
    /// TF_DSV41_KV_SPLIT_UNION_MIB, bytes
    union_cap: u64 = 128 << 20,
    /// live slots (slots.zig, TF_DSV41_SLOTS): the pool's slots and the device tables' rows
    slots: u32 = 1,
    /// bytes the plan holds resident beyond the measured terms (the long-prompt stream scratch); added to boot growth
    resident: u64 = 0,
    /// TF_DSV41_PF_4K / TF_DSV41_PF_TBO: a long prompt's prefill workspace; worst MemAvailable minus it clears floor
    workspace: u64 = 0,
    /// TF_CUDA_CARVEOUT=1: the display carveout the pool's family tensors are taken from first (cuda_model.zig)
    carve: ?*cuda.Carveout = null,
};

/// TF_DSV41_KV_SPLIT: defaults on for TP > 1 unless piece-runs/TBO opt out; explicit 1 on TP = 1 refuses.
pub fn splitFromEnv(world: u32) !bool {
    const e = @import("sys").environment;
    const raw = e.rawText("TF_DSV41_KV_SPLIT");
    if (raw != null and std.mem.trim(u8, raw.?, " \t\r\n").len > 0) {
        const split = try e.read(bool, "TF_DSV41_KV_SPLIT", false);
        if (split and world < 2) return error.SplitNeedsTp;
        return split;
    }
    if (world < 2) return false;
    const piece_runs = e.read(bool, "TF_DSV41_PIECE_RUNS", false) catch false;
    const pf_tbo = e.read(bool, "TF_DSV41_PF_TBO", false) catch false;
    return !piece_runs and !pf_tbo;
}

/// Rounds explicit pool token count up to a multiple of `unit`, failing cleanly on u64 overflow.
pub fn roundPoolTokens(tokens: u64, unit: u64) !u64 {
    if (unit == 0) return error.InvalidEnvironment;
    const pages = std.math.divCeil(u64, tokens, unit) catch return error.InvalidEnvironment;
    return std.math.mul(u64, pages, unit) catch return error.InvalidEnvironment;
}

/// TF_DSV41_POOL_TOKENS / TF_DSV41_KV_SPLIT / TF_DSV41_KV_SPLIT_UNION_MIB (null: unset or 0, no explicit pool).
pub fn optionsFromEnv(capacity: u64, world: u32) !?Options {
    const tokens = (try @import("sys").environment.read(?u64, "TF_DSV41_POOL_TOKENS", null)) orelse return null;
    if (tokens == 0) return null;
    const split = try splitFromEnv(world);
    const mib = try @import("sys").environment.read(u64, "TF_DSV41_KV_SPLIT_UNION_MIB", 128);
    // pool settings: rounded up to whole pages of every residue
    const unit: u64 = 256 * @as(u64, if (split) world else 1);
    return .{ .tokens = try roundPoolTokens(tokens, unit), .split = split, .capacity = capacity, .union_cap = mib << 20 };
}

/// TF_CUDA_CARVEOUT=1 from the card or a lending daemon: the pool's family tensors go there first; null off.
pub fn openCarveout(gpa: std.mem.Allocator, d: *const cuda.Driver, pooled: bool, environment: anytype) !?*cuda.Carveout {
    const want = (try carveoutWanted(environment)) orelse return null;
    if (!pooled) {
        if (!quiet) std.log.err("TF_CUDA_CARVEOUT=1: the display carveout holds the KV pool, and TF_DSV41_POOL_TOKENS is unset", .{});
        return error.CarveoutWithoutPool;
    }
    const c = try gpa.create(cuda.Carveout);
    errdefer gpa.destroy(c);
    c.* = try cuda.Carveout.from(d, want);
    if (!quiet) std.log.info("display carveout: {d} MiB, {s}; the KV pool goes there first", .{ c.bytes() >> 20, c.how() });
    return c;
}

/// The carveout's request, null when off; a malformed row is refused by its name and accepted forms.
fn carveoutWanted(environment: anytype) !?cuda.carveout.Request {
    return cuda.carveout.requested(.read(false, environment)) catch |err| {
        if (!quiet) {
            if (err == error.CarveoutTooSmall) std.log.err("TF_CUDA_CARVEOUT_MIB: under the source's unit (a 2 MiB slice, a framebuffer row)", .{});
            const rows = .{ "TF_CUDA_CARVEOUT", "TF_CUDA_CARVEOUT_SOURCE", "TF_CUDA_CARVEOUT_MIB", "TF_CUDA_CARVEOUT_SOCKET", "TF_CUDA_CARVEOUT_KEY", "TF_CUDA_CARVEOUT_KEY_FILE", "TF_DRM_CARD" };
            inline for (rows) |name| @import("sys").environment.check(name, environment.get(name)) catch {};
        }
        return err;
    };
}

/// Closes what `openCarveout` opened, once every span taken from it is given back.
pub fn closeCarveout(gpa: std.mem.Allocator, c: *cuda.Carveout) void {
    c.close();
    gpa.destroy(c);
}

/// The boot check's figures for the measured check at the end of boot (`afterBoot`); pool_gib is its device part.
pub const Boot = struct { rank: u32, at_check: f64, pool_gib: f64, pool_tokens: u64, bytes_a_token: f64, reserve: f64, dip: f64, hard: f64, target: f64, workspace: u64, place: ?kv.placement.Placement = null };

/// Before the pool (GB10): refuses a pool that cannot fit at all; growth is measured at boot's end (null: not GB10).
pub fn bootCheck(gpa: std.mem.Allocator, ctx: *const cuda.Context, cfg: *const Config, o: Options, rank: u32, world: u32) !?Boot {
    const budget = kv.budget;
    const mi = budget.meminfo() catch |e| {
        if (!quiet) std.log.warn("kv: no /proc/meminfo ({t}): the measured boot check is skipped", .{e});
        return null;
    };
    const dev = try ctx.memInfo();
    const integrated = (ctx.attribute(.integrated) catch 0) != 0;
    if (!budget.measuredApplies(budget.modeFromEnv(), integrated, dev.total, mi.total)) return null;
    var knobs: budget.Knobs = .{};
    knobs.hard_gib = (try budget.hardFloorGiB());
    // TF_DSV41_FLOOR_GIB (5): the floor target the load plans for (0 < hard <= target)
    const target = try budget.targetFloorGiB(knobs.hard_gib);
    if (!(knobs.hard_gib > 0 and knobs.hard_gib <= target)) {
        std.log.err("kv: TF_DSV41_FLOOR_HARD_GIB={d} / TF_DSV41_FLOOR_GIB={d}: expected 0 < hard <= target", .{ knobs.hard_gib, target });
        return error.BadFloor;
    }
    var layout = try kv.Layout.fromConfig(cfg, .{ .split = o.split and world > 1 });
    // Zig's terms, not the reference's: its plan holds from boot what a caching allocator takes while serving
    var terms = try budget.zigFromEnv();
    terms.growth += @as(f64, @floatFromInt(o.resident)) / budget.GiB;
    const carved = try carvedBytes(gpa, &layout, o, rank, world);
    const measured: budget.Measured = .{ .rank = rank, .avail_gib = @as(f64, @floatFromInt(mi.available)) / budget.GiB, .terms = terms, .carved = carved };
    var r = budget.serveCheck(knobs, measured, layout.pool(), world, o.tokens);
    // the hint with a carveout: first-fit placement recomputed at each candidate size, not this pool's carried
    const place = if (o.carve) |c| kv.placement.Placement.of(layout.pool(), world, c.spans) else null;
    if (place) |*p| {
        r.largest = kv.placement.largestAtLoad(knobs, measured, p);
        r.largest_paged = r.largest;
    }
    var buf: [1024]u8 = undefined;
    if (!r.ok) {
        std.log.err("kv: {s}", .{r.message(&buf)});
        return error.PoolDoesNotFit;
    }
    std.log.info("kv: before the pool: {s}; the boot's growth is measured at its end", .{r.message(&buf)});
    return .{ .rank = rank, .at_check = r.avail_gib, .pool_gib = r.pool_gib - r.carved_gib, .pool_tokens = o.tokens, .bytes_a_token = r.bytes_a_token, .reserve = try budget.reserveFromEnv(), .dip = terms.dip, .hard = r.hard, .target = target, .workspace = o.workspace, .place = place };
}

/// The pool over `layout`: a split layout's residues are the ranks', an unsplit one's is a single residue.
fn poolOf(gpa: std.mem.Allocator, layout: *kv.Layout, tokens: u64, rank: u32, world: u32) !sessions.Pool {
    const split = layout.opts.split;
    return sessions.Pool.init(gpa, layout.pool(), tokens, if (split) world else 1, if (split) rank else 0);
}

/// Bytes of the pool `o.carve` will hold (kv.DevicePool's placement over the pool Kv.init makes); 0 without one.
fn carvedBytes(gpa: std.mem.Allocator, layout: *kv.Layout, o: Options, rank: u32, world: u32) !u64 {
    if (o.carve == null) return 0;
    var pool = try poolOf(gpa, layout, o.tokens, rank, world);
    defer pool.deinit();
    return kv.DevicePool.carvedBytes(&pool, o.carve);
}

/// At boot's end: idle - dip >= the hard floor or the pool is refused; a 4K workspace past it warns (wsAgreed).
pub fn afterBoot(b: Boot) !void {
    const budget = kv.budget;
    const idle = @as(f64, @floatFromInt((try budget.meminfo()).available)) / budget.GiB;
    var x = budget.afterBoot(b.at_check, b.pool_gib, idle, b.reserve, b.dip, b.hard, b.pool_tokens, b.bytes_a_token);
    if (b.place) |*p| x.largest = kv.placement.largestAfterBoot(x.worst, b.hard, b.pool_gib, p);
    const msg = "kv: rank {d}: boot growth {d:.2} GiB measured (MemAvailable {d:.2} at the check - pool {d:.2} - {d:.2} now); worst serving point {d:.2} GiB (post-boot reserve {d:.2}, TF_DSV41_POST_BOOT_GIB; dip {d:.2}, TF_DSV41_SERVE_DIP_GIB; hard floor {d:.1})";
    const args = .{ b.rank, x.growth, b.at_check, b.pool_gib, idle, x.worst, b.reserve, b.dip, b.hard };
    if (!x.ok) {
        std.log.err(msg ++ ": the pool does not fit; the largest that does: TF_DSV41_POOL_TOKENS={d}", args ++ .{x.largest});
        return error.PoolDoesNotFit;
    }
    std.log.info(msg, args);
    if (b.workspace > 0) {
        const ws = @as(f64, @floatFromInt(b.workspace)) / budget.GiB;
        const left = x.worst - ws;
        if (left < b.hard) if (!quiet) std.log.warn("kv: rank {d}: the prefill workspace ({d:.2} GiB, TF_DSV41_PF_4K / TF_DSV41_PF_TBO) at the worst point leaves {d:.2} GiB, under the {d:.1} GiB hard floor: long prompts there run 2,048-row segments", .{ b.rank, ws, left, b.hard });
    }
    if (x.worst < b.target) if (!quiet) std.log.warn("kv: memory: floor {d:.2} GiB is under the {d} GiB target (TF_DSV41_FLOOR_GIB)", .{ x.worst, b.target });
}

pub const Kv = struct {
    gpa: std.mem.Allocator,
    layout: kv.Layout,
    pool: sessions.Pool,
    dev: kv.DevicePool,
    /// the current slot (one-slot operations), one of `slots`
    slot: *sessions.Slot,
    slots: []*sessions.Slot = &.{},
    opts: Options,
    world: u32,
    rank: u32,
    comm: tp.collective.Collective,
    /// the forward's runner (kernels, stream) for the exchange's copies
    runner: *run.Runner,
    /// a union's device list of local rows to send (grows)
    phys: ?cuda.DeviceBuffer = null,
    /// the exchange (kv/split.zig, dense or TF_DSV41_KV_SPLIT_COMPACT) and its persistent int32 [W] owner lengths
    x: kv.split.Exchange = undefined,
    ops: Ops = undefined,
    lens: ?cuda.DeviceBuffer = null,
    /// TF_DSV41_KV_SPLIT_DEDUP's map and scratch (kv/split.zig Dedup)
    dedup: ?cuda.DeviceBuffer = null,
    /// Every rank's selections for packed exchanges (kv/split.zig Agree)
    agree: ?cuda.DeviceBuffer = null,
    /// TF_DSV41_KV_SPLIT_HISTORY: a union that fits the cap sends the slot's owned rows (kv/split.zig HistArgs)
    hist: bool = false,
    stats: Stats = .{},
    /// the last union's row blocks when it took several (empty: one block); longpf.zig exchanges them block by block
    blocks: std.ArrayList(kv.split.Block) = .empty,
    block_phys: std.ArrayList(u32) = .empty,
    union_at: UnionBuffers = .{},
    /// a union's pinned staging: the selection read back, the tokens and rows sent up (reused after the next drain)
    pin_sel: ?cuda.HostBuffer = null,
    pin_up: ?cuda.HostBuffer = null,

    pub const Stats = struct { dense: u64 = 0, unions: u64 = 0, union_rows_max: u64 = 0, bytes: u64 = 0, union_padding_saved: u64 = 0 };
    const UnionBuffers = struct { comp: u64 = 0, send: u64 = 0, recv: u64 = 0, selection_agreed: bool = false };

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, ctx: *const cuda.Context, cfg: *const Config, o: Options, runner: *run.Runner, comm: tp.collective.Collective) !*Kv {
        const world: u32 = @intCast(comm.world());
        const k = try gpa.create(Kv);
        errdefer gpa.destroy(k);
        k.* = .{ .gpa = gpa, .layout = try kv.Layout.fromConfig(cfg, .{ .split = o.split and world > 1 }), .pool = undefined, .dev = undefined, .slot = undefined, .opts = o, .world = world, .rank = @intCast(comm.rank()), .comm = comm, .runner = runner };
        errdefer if (k.lens) |*b| b.free();
        errdefer if (k.dedup) |*b| b.free();
        errdefer if (k.agree) |*b| b.free();
        k.pool = try poolOf(gpa, &k.layout, o.tokens, k.rank, world);
        errdefer k.pool.deinit();
        k.slots = try gpa.alloc(*sessions.Slot, @max(o.slots, 1));
        errdefer gpa.free(k.slots);
        for (k.slots) |*s| s.* = try k.pool.newSlot(o.capacity);
        k.slot = k.slots[0];
        k.dev = try kv.DevicePool.init(gpa, d, ctx, &k.pool, runner.stream, @intCast(k.slots.len), k.slot.max_pages, o.carve);
        errdefer k.dev.deinit();
        k.dev.skip_clean_sync = try kv.device.skipCleanSyncOn();
        if (o.carve != null and !quiet) k.logCarved();
        k.ops = .{ .r = runner };
        if (k.layout.opts.split) {
            k.lens = try cuda.DeviceBuffer.alloc(d, 4 * @as(usize, world));
            // the compact mode's transport agreement happens here, once, outside any graph
            k.x = try kv.split.Exchange.init(comm, k.ops.kernels(), try kv.split.compactMode());
            if ((try kv.split.dedupOn())) try k.initDedup(d, cfg.index_topk);
            if (k.x.compact != .off) try k.initAgree(d, cfg.index_topk);
            if (try kv.split.historyOn()) {
                if (runner.kernels.ops.kv_hist != null) {
                    k.hist = true;
                } else if (kv.split.historyExplicit()) {
                    if (!quiet) std.log.err("[tensorfold] TF_DSV41_KV_SPLIT_HISTORY=1: kvsplit lacks history kernels", .{});
                    return error.MissingKernel;
                }
            }
        }
        return k;
    }

    /// Every rank's selection of a row window (64 rows, the row graphs' cap; a larger window exchanges dense).
    fn initAgree(k: *Kv, d: *const cuda.Driver, topk: u32) !void {
        const entries = 64 * @as(u64, topk);
        const buf = try cuda.DeviceBuffer.alloc(d, @intCast(4 * entries * k.world));
        k.agree = buf;
        k.x.agree = .{ .buf = buf.ptr, .entries = entries };
        if (k.rank == 0) std.log.info("[tensorfold] split KV agree: rank 0's selection packed ({d} KiB)", .{buf.len >> 10});
    }

    /// The dedup scratch: a key map over every slot's rows (ratio 1), INT_MAX; entries for 64 rows (wider: no dedup).
    fn initDedup(k: *Kv, d: *const cuda.Driver, topk: u32) !void {
        if (k.runner.kernels.ops.kv_dedup == null) {
            std.log.err("[tensorfold] TF_DSV41_KV_SPLIT_DEDUP=1: the kvsplit fatbin has no dedup kernels (rebuild it)", .{});
            return error.MissingKernel;
        }
        const slot_rows = @as(u64, k.slot.max_pages) * block.Pool.page;
        const map_rows = slot_rows * k.slots.len;
        const entries = 64 * @as(u64, topk);
        const bcnt = (entries + 255) / 256 * kv.split.max_world;
        const buf = try cuda.DeviceBuffer.alloc(d, @intCast(4 * (map_rows + 2 * entries + bcnt)));
        k.dedup = buf;
        try buf.fill32(std.math.maxInt(i32), null);
        k.x.dedup = .{ .map = buf.ptr, .map_rows = map_rows, .first = buf.ptr + 4 * map_rows, .place = buf.ptr + 4 * (map_rows + entries), .bcnt = buf.ptr + 4 * (map_rows + 2 * entries), .entries = entries, .slots = @intCast(k.slots.len) };
        if (k.rank == 0) std.log.info("[tensorfold] split KV dedup: {d} MiB (map {d} rows, {d} entries)", .{ buf.len >> 20, map_rows, entries });
    }

    /// TF_CUDA_CARVEOUT=1: how much of the pool the display carveout took, and how many family tensors.
    fn logCarved(k: *const Kv) void {
        var held: usize = 0;
        for (k.dev.tensors) |b| held += @intFromBool(b.borrowed);
        const all = k.pool.tensorBytes();
        std.log.info("kv: rank {d}: {d} of the pool's {d} MiB in the display carveout ({d} of {d} family tensors), {d} MiB in device memory", .{ k.rank, k.dev.carved >> 20, all >> 20, held, k.dev.tensors.len, (all - k.dev.carved) >> 20 });
    }

    pub fn drain(k: *Kv) !void {
        try k.runner.stream.synchronize();
        try k.dev.io.synchronize();
    }
    pub fn close(k: *Kv) !void {
        try k.drain();
        k.deinitAfterDrain();
    }
    pub fn deinitAfterDrain(k: *Kv) void {
        k.dropBlocks();
        k.blocks.deinit(k.gpa);
        k.block_phys.deinit(k.gpa);
        if (k.phys) |*b| b.free();
        if (k.lens) |*b| b.free();
        if (k.dedup) |*b| b.free();
        if (k.agree) |*b| b.free();
        if (k.pin_sel) |*b| b.free();
        if (k.pin_up) |*b| b.free();
        k.dev.deinit();
        k.pool.deinit();
        k.gpa.free(k.slots);
        k.gpa.destroy(k);
    }

    /// Slot i becomes the current one (slots.zig: one-slot operations on slot i).
    pub fn select(k: *Kv, i: u32) void {
        k.slot = k.slots[i];
    }

    /// The emitter's view of the pool (block.Options.pool).
    pub fn options(k: *Kv) !block.Pool {
        const fams = k.layout.families();
        return .{
            .comp_pages = k.pool.familyTensorPages(fams[0]),
            .ik_pages = k.pool.familyTensorPages(fams[1]),
            .pts = k.slot.max_pages,
            .split = k.layout.opts.split,
            .early = k.layout.opts.split and (try kv.split.earlyOn()),
            .union_cap = @intCast(k.opts.union_cap),
        };
    }

    /// Points the window's pool roles at the device pool's buffers (before Runner.bind), checking their coverage.
    pub fn bind(k: *Kv, r: *run.Runner, plan: *const buffers.Plan) !void {
        var nb: [64]u8 = undefined;
        for (k.layout.sources[0..k.layout.nsources]) |L| {
            const c = k.layout.compOf(L).?;
            try k.external(r, plan, try std.fmt.bufPrint(&nb, "s.kv.comp.L{d}", .{L}), k.dev.tensors[c]);
            try k.external(r, plan, try std.fmt.bufPrint(&nb, "s.kv.ik.L{d}", .{L}), k.dev.tensors[c + 1]);
        }
        try k.external(r, plan, "s.kv.pt", k.dev.table);
        try k.external(r, plan, "s.kv.ct", k.dev.local);
    }

    fn external(_: *Kv, r: *run.Runner, plan: *const buffers.Plan, role: []const u8, b: cuda.DeviceBuffer) !void {
        if (plan.sizes.get(role)) |need| if (need > b.len) return error.PoolTooSmall;
        try r.external(role, b.ptr);
    }

    /// Maps every page holding positions < end and uploads the changed table entries (before a window's launches).
    pub fn reserve(k: *Kv, end: u64) !void {
        try k.slot.ensure(end);
        try k.dev.syncTables();
    }

    /// Keeps the pages holding positions < keep (a rollback, or a release at 0).
    pub fn truncate(k: *Kv, keep: u64) !void {
        _ = try k.slot.truncate(keep);
        try k.dev.syncTables();
    }

    /// The slot's pages back to the pool (a session entry may still hold them).
    pub fn release(k: *Kv) !void {
        _ = try k.slot.releaseAll();
        try k.dev.syncTables();
    }

    // -- split KV's exchange (block.zig Emitter.exchange: sel, comp family, split table, send, recv, tokens, psh) --

    pub fn glue(k: *Kv, r: *run.Runner, c: *const calls.Call, step: []const u8) !void {
        k.dropBlocks();
        if (std.mem.eql(u8, step, "kx_dense")) return k.dense(r, c);
        if (std.mem.eql(u8, step, "kx_union")) return k.unionOf(r, c);
        return error.BadGlue;
    }

    fn args(r: *run.Runner, c: *const calls.Call) !struct { sel: calls.Tensor, comp: u64, table: u64, send: u64, recv: u64, tok: u64, psh: u32 } {
        const x = c.args;
        if (x.len != 7) return error.BadGlue;
        return .{
            .sel = x[0].arg.t,
            .comp = try r.tensorAddr(x[1].arg.t),
            .table = try r.tensorAddr(x[2].arg.t),
            .send = try r.tensorAddr(x[3].arg.t),
            .recv = try r.tensorAddr(x[4].arg.t),
            .tok = try r.tensorAddr(x[5].arg.t),
            .psh = @intCast(x[6].arg.i),
        };
    }

    /// Every rank sends its owned selected rows (a discard row elsewhere) in one all-gather; token owner x R x K + j.
    fn dense(k: *Kv, r: *run.Runner, c: *const calls.Call) !void {
        const a = try args(r, c);
        const rows: u32 = @intCast(a.sel.shape[0]);
        const kk: u32 = @intCast(a.sel.shape[1]);
        const da: kv.split.DenseArgs = .{
            .sel = try r.tensorAddr(a.sel),
            .rows = rows,
            .k = kk,
            .table = a.table,
            .pts = 0,
            .rslot = 0,
            .psh = a.psh,
            .base = a.comp,
            .row_bytes = block.Pool.row_bytes,
            .world = k.world,
            .send = a.send,
            .tok = a.tok,
        };
        const bytes = @as(usize, rows) * kk * block.Pool.row_bytes;
        // packed where the compact mode and the transport take it (the same answer on every rank), else dense
        try k.x.window(kv.split.PackArgs.of(da, k.rank, k.lens.?.ptr), a.recv, r.stream.handle);
        k.stats.dense += 1;
        k.stats.bytes += bytes * k.world;
    }

    /// A prefill segment's union: sorted unique selected rows, padded per owner (one host sync), token owner x M + i.
    fn unionOf(k: *Kv, r: *run.Runner, c: *const calls.Call) !void {
        var activity: @import("round_progress.zig").Progress.Scope = if (r.progress) |progress| progress.begin(.kv_union) else .{ .owner = null };
        defer activity.end();
        const a = try args(r, c);
        const n: usize = @intCast(a.sel.shape[0]);
        const kk: u32 = @intCast(a.sel.shape[1]);
        if (k.hist) {
            const m = kv.split.historyRows(k.slot.len, a.psh, k.world);
            if (m > 0 and m <= k.opts.union_cap / ((@as(u64, k.world) + 1) * block.Pool.row_bytes)) return k.historyOf(r, a, n, kk, m);
        }
        const entries = n * kk;
        const selected = try r.tensorAddr(a.sel);
        const gathered = try k.x.gatherUnionSelection(selected, entries, r.stream.handle);
        // the drain completes the selection gather and the last union's async uploads
        try r.stream.synchronize();
        if (gathered != null) try k.comm.check();
        const read_entries = if (gathered != null) entries * k.world else entries;
        const readback = (try pinned(r.d, &k.pin_sel, 4 * read_entries)).slice(i32)[0..read_entries];
        try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = gathered orelse selected, .len = 4 * read_entries }, 0, std.mem.sliceAsBytes(readback));
        const sel = if (gathered != null) try kv.split.agreedUnionSelection(readback, entries) else readback;
        const buf: UnionBuffers = .{ .comp = a.comp, .send = a.send, .recv = a.recv, .selection_agreed = gathered != null };
        const table = try k.gpa.alloc(u32, k.slot.max_pages);
        defer k.gpa.free(table);
        for (table, 0..) |*t, i| t.* = k.slot.localTableAt(@intCast(i));
        var blocks: std.ArrayList(kv.split.Block) = .empty;
        defer {
            for (blocks.items) |*b| b.deinit(k.gpa);
            blocks.deinit(k.gpa);
        }
        try kv.split.planUnion(k.gpa, .{ .sel = sel, .k = kk, .table = table, .psh = a.psh, .world = k.world, .rank = k.rank, .row_bytes = block.Pool.row_bytes, .cap = k.opts.union_cap }, &blocks);
        if (blocks.items.len != 1) return k.keepBlocks(r, buf, a.tok, kk, &blocks);
        const b = blocks.items[0];
        const lengths = k.x.unionLengths(b, block.Pool.row_bytes, buf.selection_agreed);
        const phys_words = b.phys.len + if (lengths != null) @as(usize, k.world) else 0;
        if (k.phys == null or k.phys.?.len < 4 * phys_words) {
            if (k.phys) |*p| p.free();
            k.phys = null;
            k.phys = try cuda.DeviceBuffer.alloc(r.d, @max(4 * phys_words, 256));
        }
        const up = (try pinned(r.d, &k.pin_up, 4 * (phys_words + b.tokens.len))).slice(u32);
        @memcpy(up[0..b.phys.len], b.phys);
        if (lengths) |l| @memcpy(up[b.phys.len..phys_words], l.lengths[0..k.world]);
        const token_words = up[phys_words..][0..b.tokens.len];
        @memcpy(token_words, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b.tokens)));
        try cuda.DeviceBuffer.uploadAsync(k.phys.?, 0, std.mem.sliceAsBytes(up[0..phys_words]), r.stream.handle);
        try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = a.tok, .len = 4 * b.tokens.len }, 0, std.mem.sliceAsBytes(token_words), r.stream.handle);
        try k.sendUnion(r, buf, b, k.phys.?.ptr, lengths);
    }

    /// The union by history (TF_DSV41_KV_SPLIT_HISTORY): no selection read back, no plan, no drain; M rows an owner.
    fn historyOf(k: *Kv, r: *run.Runner, a: anytype, n: usize, kk: u32, m: u32) !void {
        const h: kv.split.HistArgs = .{
            .sel = try r.tensorAddr(a.sel),
            .rows = @intCast(n),
            .k = kk,
            .table = a.table,
            .pages = k.slot.len,
            .psh = a.psh,
            .rank = k.rank,
            .world = k.world,
            .m = m,
            .row_bytes = block.Pool.row_bytes,
            .base = a.comp,
            .send = a.send,
            .tok = a.tok,
        };
        try k.x.history(h, a.recv, r.stream.handle);
        k.recordUnion(m, null);
    }

    /// A pinned staging buffer of at least `len` bytes (grown, never shrunk).
    fn pinned(d: *const cuda.Driver, b: *?cuda.HostBuffer, len: usize) !cuda.HostBuffer {
        if (b.*) |x| if (x.bytes.len >= len) return x;
        if (b.*) |*x| x.free();
        b.* = null;
        b.* = try cuda.HostBuffer.alloc(d, @max(len, 256));
        return b.*.?;
    }

    fn dropBlocks(k: *Kv) void {
        for (k.blocks.items) |*b| b.deinit(k.gpa);
        k.blocks.clearRetainingCapacity();
    }

    /// A union of several row blocks: every block's rows and tokens uploaded once; exchanges wait for `fetchBlock`.
    fn keepBlocks(k: *Kv, r: *run.Runner, buf: UnionBuffers, tok: u64, kk: u32, blocks: *std.ArrayList(kv.split.Block)) !void {
        k.block_phys.clearRetainingCapacity();
        for (blocks.items) |b| {
            try k.block_phys.appendSlice(k.gpa, b.phys);
            if (k.x.unionLengths(b, block.Pool.row_bytes, buf.selection_agreed)) |l| try k.block_phys.appendSlice(k.gpa, l.lengths[0..k.world]);
            try cuda.DeviceBuffer.upload(.{ .d = r.d, .ptr = tok + 4 * @as(u64, b.a) * kk, .len = 4 * b.tokens.len }, 0, std.mem.sliceAsBytes(b.tokens));
        }
        const bytes = 4 * k.block_phys.items.len;
        if (k.phys == null or k.phys.?.len < bytes) {
            if (k.phys) |*p| p.free();
            k.phys = null;
            k.phys = try cuda.DeviceBuffer.alloc(r.d, @max(bytes, 256));
        }
        try cuda.DeviceBuffer.upload(k.phys.?, 0, std.mem.sliceAsBytes(k.block_phys.items));
        k.union_at = buf;
        std.mem.swap(std.ArrayList(kv.split.Block), &k.blocks, blocks);
    }

    /// Block j of the kept union: its rows from their owners into the receive buffer (on the compute stream).
    pub fn fetchBlock(k: *Kv, r: *run.Runner, j: usize) !void {
        var off: u64 = 0;
        for (k.blocks.items[0..j]) |b| off += b.phys.len + if (k.x.unionLengths(b, block.Pool.row_bytes, k.union_at.selection_agreed) != null) @as(u64, k.world) else 0;
        const b = k.blocks.items[j];
        const lengths = k.x.unionLengths(b, block.Pool.row_bytes, k.union_at.selection_agreed);
        try k.sendUnion(r, k.union_at, b, k.phys.?.ptr + 4 * off, lengths);
    }

    fn sendUnion(k: *Kv, r: *run.Runner, buf: UnionBuffers, b: kv.split.Block, phys: u64, lengths: ?kv.split.UnionLengths) !void {
        if (lengths != null) {
            try k.x.unionBlockCompact(buf.comp, block.Pool.row_bytes, phys, b, phys + 4 * b.phys.len, buf.send, buf.recv, r.stream.handle);
        } else {
            try k.x.unionBlock(buf.comp, block.Pool.row_bytes, phys, b.m, buf.send, buf.recv, r.stream.handle);
        }
        k.recordUnion(b.m, lengths);
    }

    fn recordUnion(k: *Kv, m: u32, lengths: ?kv.split.UnionLengths) void {
        const rows = @as(u64, m) * k.world;
        const padded = rows * block.Pool.row_bytes;
        const actual = if (lengths) |l| l.bytes else padded;
        k.stats.unions += 1;
        k.stats.union_rows_max = @max(k.stats.union_rows_max, rows);
        k.stats.bytes += actual;
        k.stats.union_padding_saved += padded - actual;
    }
};

/// kv/split.zig's device kernels over the engine's kvsplit ops (kernels_ops: the same argument layouts).
const Ops = struct {
    r: *run.Runner,

    fn kernels(o: *Ops) kv.split.Kernels {
        return .{ .ptr = o, .vtable = &.{ .dense = dense, .gather = gather, .pack = pack, .dedup = dedup, .history = history } };
    }

    fn self(ptr: *anyopaque) *Ops {
        return @ptrCast(@alignCast(ptr));
    }

    fn dense(ptr: *anyopaque, a: kv.split.DenseArgs, _: tp.collective.Stream) anyerror!void {
        const r = self(ptr).r;
        try r.kernels.others(r.stream).kvDense(.{ .sel = a.sel, .rows = a.rows, .k = a.k, .table = a.table, .pts = a.pts, .rslot = a.rslot, .psh = a.psh, .base = a.base, .row_bytes = a.row_bytes, .world = a.world, .send = a.send, .tok = a.tok });
    }

    fn gather(ptr: *anyopaque, base: u64, row_bytes: u32, phys: u64, n: u32, send: u64, _: tp.collective.Stream) anyerror!void {
        const r = self(ptr).r;
        try r.kernels.others(r.stream).kvGather(base, row_bytes, phys, n, send);
    }

    fn pack(ptr: *anyopaque, a: kv.split.PackArgs, _: tp.collective.Stream) anyerror!void {
        const r = self(ptr).r;
        try r.kernels.others(r.stream).kvPack(.{ .sel = a.sel, .rows = a.rows, .k = a.k, .table = a.table, .pts = a.pts, .rslot = a.rslot, .psh = a.psh, .rank = a.rank, .base = a.base, .row_bytes = a.row_bytes, .world = a.world, .send = a.send, .tok = a.tok, .lens = a.lens });
    }

    fn history(ptr: *anyopaque, a: kv.split.HistArgs, _: tp.collective.Stream) anyerror!void {
        const r = self(ptr).r;
        try r.kernels.others(r.stream).kvHistory(.{ .sel = a.sel, .rows = a.rows, .k = a.k, .table = a.table, .pages = a.pages, .psh = a.psh, .rank = a.rank, .world = a.world, .m = a.m, .row_bytes = a.row_bytes, .base = a.base, .send = a.send, .tok = a.tok });
    }

    fn dedup(ptr: *anyopaque, a: kv.split.DedupArgs, _: tp.collective.Stream) anyerror!void {
        const r = self(ptr).r;
        const p = a.p;
        try r.kernels.others(r.stream).kvDedup(.{
            .p = .{ .sel = p.sel, .rows = p.rows, .k = p.k, .table = p.table, .pts = p.pts, .rslot = p.rslot, .psh = p.psh, .rank = p.rank, .base = p.base, .row_bytes = p.row_bytes, .world = p.world, .send = p.send, .tok = p.tok, .lens = p.lens },
            .map = a.map,
            .first = a.first,
            .place = a.place,
            .bcnt = a.bcnt,
        });
    }
};
