//! Dory 2DSD-DFlash Metal speculative drafter facade, lifecycle, and round dispatch.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const core = @import("core");
const lanes = @import("lanes");
const ck = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const cfg = @import("config.zig");
const dc = @import("metal_dflash2_config.zig");
const model = @import("metal_model.zig");
const backend = @import("metal_backend.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const abs = @import("metal_dflash2_absorb.zig");
const blks = @import("metal_dflash2_blocks.zig");
const snap_mod = @import("metal_dflash2_snap.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Model = model.Model;
const df_names = dp.df_names;
const DfKernel = dp.DfKernel;
const fp4_names = dp.fp4_names;
const Nvfp4NaxPipes = dp.Nvfp4NaxPipes;
const Nvfp4M3Pipes = dp.Nvfp4M3Pipes;
const Lane = ds.Lane;
const Scratch = ds.Scratch;
const max_hold_batch = ds.max_hold_batch;
const holdBatchFor = ds.holdBatchFor;
const poBlocksFor = ds.poBlocksFor;
const keyBlocksFor = dp.keyBlocksFor;
const canBatchedFp8Head = dp.canBatchedFp8Head;
const canBatchedK5Head = dp.canBatchedK5Head;
const isNaxHeadEligible = dp.isNaxHeadEligible;
const drafterExl3HeadBytes = dp.drafterExl3HeadBytes;
const canNaxFp4 = dp.canNaxFp4;
const canM3Fp4 = dp.canM3Fp4;
const isHighCoreDevice = dp.isHighCoreDevice;
const failed = dp.failed;

pub const Config = dp.Config;
pub const max_block = dp.max_block;
pub const absorbRowsFor = dp.absorbRowsFor;

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *Model,
    config: Config,
    checkpoint: ck.Checkpoint,
    w: dc.Weights,
    pipes: [df_names.len]mtl.Pipeline,
    fp4: [fp4_names.len]mtl.Pipeline,
    nvfp4_nax: ?Nvfp4NaxPipes = null,
    nvfp4_m3: ?Nvfp4M3Pipes = null,
    high_core: bool = false,
    hold_batch: usize = 4,
    absorb_rows: usize = 512,
    ring: u32 = 0,
    key_blocks: usize = 0,
    po_blocks: usize = 0,
    lanes: std.AutoHashMapUnmanaged(*Stream, *Lane) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,
    target_be: ?*backend.Metal = null,
    cascade_enabled: bool = false,
    cascade_max_inner: u32 = 2,
    cascade_k: u32 = 7,
    cascade_depth: u32 = 0,
    cascade_max_streams: u32 = 2,
    cascade_min_depth: u32 = 10,
    cascade_reuse: bool = true,
    cascade_trim: bool = true,
    cascade_min_reuse: u32 = 8,
    cascade_min_reuse_long: u32 = 5,
    cascade_early_stop: u32 = 0,
    cascade_early_stop_long: u32 = 6,
    cascade_r2_max_p0: usize = 16384,
    cascade_step_ms: f64 = 0,
    stats_enabled: bool = false,
    stat_rounds: u64 = 0,
    stat_r1_calls: u64 = 0,
    stat_df_calls: u64 = 0,
    pending_absorb: ?mtl.CommandBuffer = null,
    stat_r1_acc: u64 = 0,
    stat_r1_full_exec: u64 = 0,
    stat_req_depth: u64 = 0,
    step_ms: f64 = 0,
    stream_cap: usize = dc.max_streams,
    s: Scratch,

    pub const Snap = ds.Snap;

    pub fn snapBytes(d: *const Drafter, at: u32) u64 {
        return snap_mod.snapBytes(d, at);
    }

    pub fn saveSnap(d: *Drafter, stream: *Stream, at: u32) !?Snap {
        return snap_mod.saveSnap(d, stream, at);
    }

    pub fn restoreSnap(d: *Drafter, stream: *Stream, snap: ?*const Snap, at: usize) !void {
        return snap_mod.restoreSnap(d, stream, snap, at);
    }

    pub fn resetLane(d: *Drafter, stream: *Stream) void {
        snap_mod.resetLane(d, stream);
    }

    pub fn absorbTap(d: *Drafter, stream: *Stream, feat: lanes.backend.Features, start: u64) !void {
        return snap_mod.absorbTap(d, stream, feat, start);
    }

    pub fn snapHook(d: *Drafter) backend.DrafterSnap {
        return snap_mod.snapHook(d);
    }

    pub fn streamCapForRam(ram_bytes: u64) usize {
        if (ram_bytes > 0 and ram_bytes < 24 * (@as(u64, 1) << 30)) return 8;
        return dc.max_streams;
    }

    pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const cfg.Config) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(bytes);
        return dc.parse(gpa, bytes, target);
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *Model, dir: []const u8, config: Config) !*Drafter {
        return initForCapacity(gpa, io, target, dir, config, dc.global_window);
    }

    pub fn initForCapacity(gpa: std.mem.Allocator, io: std.Io, target: *Model, dir: []const u8, config: Config, capacity: usize) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const ring = config.ringFor(capacity);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .config = config,
            .checkpoint = ck.Checkpoint.init(gpa),
            .w = undefined,
            .pipes = undefined,
            .fp4 = undefined,
            .nvfp4_nax = null,
            .ring = ring,
            .key_blocks = keyBlocksFor(ring),
            .s = undefined,
        };
        errdefer d.checkpoint.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        for (files) |path| try d.checkpoint.addFile(target.device, path, "");
        d.w = try dc.load(&d.checkpoint, &d.config);
        try d.initPipesAndScratch();
        return d;
    }

    /// Build a live Drafter from caller-owned GPU weight buffers (for synthetic microbenchmarks).
    pub fn fromWeights(gpa: std.mem.Allocator, target: *Model, config: Config, w: dc.Weights) !*Drafter {
        return fromWeightsForCapacity(gpa, target, config, w, dc.global_window);
    }

    pub fn fromWeightsForCapacity(gpa: std.mem.Allocator, target: *Model, config: Config, w: dc.Weights, capacity: usize) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const ring = config.ringFor(capacity);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .config = config,
            .checkpoint = ck.Checkpoint.init(gpa),
            .w = w,
            .pipes = undefined,
            .fp4 = undefined,
            .nvfp4_nax = null,
            .ring = ring,
            .key_blocks = keyBlocksFor(ring),
            .s = undefined,
        };
        errdefer d.checkpoint.deinit();
        try d.initPipesAndScratch();
        return d;
    }

    fn initPipesAndScratch(d: *Drafter) !void {
        const target = d.target;
        const gpa = d.gpa;
        const config = d.config;
        {
            const src = try model.dflash2Source(gpa, config.head_dim);
            defer gpa.free(src);
            const lib = try mtl.Library.fromSource(target.device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (d.pipes[0..made]) |p| p.deinit();
            for (df_names, 0..) |nm, i| {
                d.pipes[i] = try mtl.Pipeline.init(target.device, lib, nm, false);
                made += 1;
            }
        }
        errdefer for (d.pipes) |p| p.deinit();

        {
            const lib = try mtl.Library.fromSource(target.device, ks.ricursive_fp4, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (d.fp4[0..made]) |p| p.deinit();
            for (fp4_names, 0..) |nm, i| {
                d.fp4[i] = try mtl.Pipeline.init(target.device, lib, nm, false);
                made += 1;
            }
        }
        errdefer for (d.fp4) |p| p.deinit();

        d.high_core = isHighCoreDevice(target.device);
        const use_nax = target.device.tensorUnits();
        d.stream_cap = streamCapForRam(mtl.ResidencySet.totalRam() orelse 0);
        d.hold_batch = if (use_nax) d.stream_cap else holdBatchFor(target.device, d.high_core);
        d.absorb_rows = absorbRowsFor(target.device);
        d.po_blocks = if (use_nax) d.key_blocks else poBlocksFor(target.device, d.key_blocks, d.hold_batch);
        if (use_nax) {
            d.nvfp4_nax = try Nvfp4NaxPipes.load(gpa, target.device);
        } else {
            d.nvfp4_m3 = try Nvfp4M3Pipes.load(target.device);
        }
        errdefer if (d.nvfp4_m3) |*m3| m3.deinit();
        errdefer if (d.nvfp4_nax) |*nax| nax.deinit();

        const fused_head = !use_nax and (canBatchedFp8Head(target) or canBatchedK5Head(target));
        d.s = try Scratch.init(
            target.device,
            &d.config,
            d.hold_batch,
            d.absorb_rows,
            d.po_blocks,
            use_nax,
            fused_head,
            drafterExl3HeadBytes(target, &d.config, d.hold_batch),
        );
        errdefer d.s.deinit();
        try blks.warm(d);
    }

    pub fn settleAbsorb(d: *Drafter) !void {
        if (d.pending_absorb) |cb| {
            d.pending_absorb = null;
            defer cb.release();
            cb.wait();
            if (cb.failure()) |msg| return failed(msg);
        }
    }

    pub fn deinit(d: *Drafter) void {
        d.settleAbsorb() catch {};
        d.setResident(null);
        var it = d.lanes.valueIterator();
        while (it.next()) |l| d.dropLane(l.*);
        d.lanes.deinit(d.gpa);
        d.s.deinit();
        if (d.nvfp4_m3) |*m3| m3.deinit();
        if (d.nvfp4_nax) |*nax| nax.deinit();
        for (d.fp4) |p| p.deinit();
        for (d.pipes) |p| p.deinit();
        d.checkpoint.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        const use_nax = d.nvfp4_nax != null;
        const fused_head = !use_nax and (canBatchedFp8Head(d.target) or canBatchedK5Head(d.target));
        return d.checkpoint.residentBytes() + Scratch.bytes(
            &d.config,
            d.hold_batch,
            d.absorb_rows,
            d.po_blocks,
            use_nax,
            fused_head,
            drafterExl3HeadBytes(d.target, &d.config, d.hold_batch),
        );
    }

    pub fn laneBytes(c: *const Config) usize {
        return laneBytesFor(c, dc.global_window);
    }

    pub fn laneBytesFor(c: *const Config, capacity: usize) usize {
        return @as(usize, c.layers) * @as(usize, c.ringFor(capacity)) * c.kvDim() * 2 * 2;
    }

    pub fn setResident(d: *Drafter, hook: ?mtl.ResidencySet.Follow) void {
        if (d.follow) |f| {
            d.s.setResident(f, false);
            var it = d.lanes.valueIterator();
            while (it.next()) |l| d.laneResident(l.*, f, false);
        }
        d.follow = hook;
        if (hook) |f| {
            d.s.setResident(f, true);
            var it = d.lanes.valueIterator();
            while (it.next()) |l| d.laneResident(l.*, f, true);
        }
    }

    pub fn laneResident(d: *const Drafter, l: *const Lane, f: mtl.ResidencySet.Follow, on: bool) void {
        if (!l.made) return;
        for (0..d.config.layers) |i| for ([_]mtl.Buffer{ l.k[i], l.v[i] }) |x| {
            if (on) f.join(f.ctx, x) else f.leave(f.ctx, x);
        };
    }

    pub fn pipe(d: *const Drafter, k: DfKernel) mtl.Pipeline {
        return d.pipes[@backingInt(k)];
    }

    pub fn allFastFp4(d: *const Drafter) bool {
        if (d.nvfp4_nax != null) {
            if (!canNaxFp4(d.w.fc)) return false;
            for (0..d.config.layers) |i| {
                const L = &d.w.layers[i];
                if (!canNaxFp4(L.q) or !canNaxFp4(L.k) or !canNaxFp4(L.v) or !canNaxFp4(L.o) or !canNaxFp4(L.gate) or !canNaxFp4(L.up) or !canNaxFp4(L.down)) return false;
            }
            return true;
        }
        if (d.nvfp4_m3 != null) {
            if (!canM3Fp4(d.w.fc)) return false;
            for (0..d.config.layers) |i| {
                const L = &d.w.layers[i];
                if (!canM3Fp4(L.q) or !canM3Fp4(L.k) or !canM3Fp4(L.v) or !canM3Fp4(L.o) or !canM3Fp4(L.gate) or !canM3Fp4(L.up) or !canM3Fp4(L.down)) return false;
            }
            return true;
        }
        return false;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{
            .kind = "2DSD-DFlash",
            .ptr = d,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = abs.absorbFn,
                .hold = blks.holdFn,
                .draft_round = blks.draftRoundFn,
                .held = heldFn,
                .held_len = heldLenFn,
                .release = releaseFn,
            },
        };
    }

    pub fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        const d = cast(ptr);
        return d.config.taps[0..d.config.tap_count];
    }

    /// Attach the target Dory Metal backend to enable 2D 2DSD cascade verify (`DFlash2 -> r1=1 -> r2`).
    pub fn attachTarget(d: *Drafter, be_ptr: *backend.Metal) void {
        d.target_be = be_ptr;
        d.cascade_enabled = d.target.config.loops >= 2;
        const max_d: u32 = d.config.block - 1;
        d.cascade_max_inner = if (d.target.config.loops >= 3) 2 else 1;
        d.cascade_k = @min(@as(u32, 7), max_d);
        d.cascade_depth = max_d;
        const default_max_streams: u32 = if (d.target.config.loops >= 3) 4 else 2;
        d.cascade_max_streams = @min(default_max_streams, @as(u32, @intCast(d.hold_batch)));
        d.cascade_min_depth = @min(@as(u32, 4), max_d);
        d.cascade_reuse = true;
        d.cascade_trim = true;
        d.cascade_min_reuse = max_d;
        d.cascade_min_reuse_long = max_d;
        d.cascade_early_stop = 0;
        d.cascade_early_stop_long = 0;
        d.cascade_r2_max_p0 = 16384;
        d.stats_enabled = false;
        if (d.cascade_enabled) {
            std.log.info("dory 2DSD cascade enabled: r1=1 -> r2={d}, max_inner={d}, k={d}, depth={d}, max_streams={d}, min_depth={d}, reuse={}, trim={}, min_reuse={d}, r2_max_p0={d}", .{
                d.target.config.loops,
                d.cascade_max_inner,
                d.cascade_k,
                d.cascade_depth,
                d.cascade_max_streams,
                d.cascade_min_depth,
                d.cascade_reuse,
                d.cascade_trim,
                d.cascade_min_reuse,
                d.cascade_r2_max_p0,
            });
        }
    }

    const cascade_lone_prior = [_]f64{ 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90 };

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const depth = if (d.cascade_enabled and d.cascade_depth > 0) @min(d.cascade_depth, d.config.block - 1) else d.config.block - 1;
        return .{
            .depth = depth,
            .step_ms = if (d.cascade_enabled and d.cascade_step_ms > 0) d.cascade_step_ms else d.step_ms,
            .lone_prior = if (d.cascade_enabled) &cascade_lone_prior else &.{},
            .plain_guard = true,
            .fixed_block = true,
            .batched = true,
            .prefill_warm_last_row = true,
            .stream_bytes = @as(usize, d.config.layers) * @as(usize, d.ring) * d.config.kvDim() * 2 * 2,
        };
    }

    pub fn makeRing(d: *Drafter, l: *Lane) !void {
        if (l.made) return;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        const ring_bytes = @as(usize, d.ring) * d.config.kvDim() * 2;
        for (0..d.config.layers) |i| {
            l.k[i] = try d.target.device.buffer(@max(ring_bytes, 16), mtl.ResourceOptions.private);
            l.v[i] = d.target.device.buffer(@max(ring_bytes, 16), mtl.ResourceOptions.private) catch |err| {
                l.k[i].deinit();
                return err;
            };
            made += 1;
        }
        l.made = true;
        if (d.follow) |f| d.laneResident(l, f, true);
    }

    pub fn dropLane(d: *Drafter, l: *Lane) void {
        if (d.follow) |f| d.laneResident(l, f, false);
        if (l.made) for (0..d.config.layers) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        d.gpa.destroy(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes.get(s)) |existing| {
            if (existing.pre_opened) {
                existing.pre_opened = false;
                return;
            }
            return error.DraftStreamOpen;
        }
        const l = try d.gpa.create(Lane);
        errdefer d.gpa.destroy(l);
        l.* = .{ .k = undefined, .v = undefined };
        try d.lanes.put(d.gpa, s, l);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        d.settleAbsorb() catch {};
        if (d.lanes.fetchRemove(s)) |e| d.dropLane(e.value);
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |s, o| {
            const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    fn heldLenFn(ptr: *anyopaque, s: *Stream) u32 {
        const d = cast(ptr);
        const l = d.lanes.get(s) orelse return 0;
        return l.held_len;
    }

    pub fn retime(d: *Drafter) !void {
        try blks.warm(d);
    }
};
