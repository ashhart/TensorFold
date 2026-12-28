//! DeepSeek-V4.1's CUDA kernels (zig/kernels/cuda/deepseek_v41) as embedded fatbins, and their launches.

const std = @import("std");
const cuda = @import("cuda");
const options = @import("dsv41_kernel_options");

pub const exl3 = @import("cuda").qlinear.block.experts;
pub const dense = @import("cuda").qlinear.block.dense;
pub const kv_glue = @import("kernels_kv_glue.zig");
pub const replay = @import("kernels_replay.zig");
pub const ops = @import("kernels_ops.zig");
pub const release = @import("kernels_release.zig");
/// sampling.cu (its own module, loaded by the keyed sampler)
pub const sampling = @import("sampling_kernels.zig");

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

/// False in host-only builds (no nvcc, no prebuilt fatbins); every image is then empty.
pub const available = options.with_kernels;

/// The fatbins, by the names zig/build/cuda.zig gives them (dsv41_<file>).
pub const images = struct {
    pub const exl3_experts: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_exl3_experts").bytes else &.{};
    pub const x3ld: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3ld").bytes else &.{};
    pub const x3pf: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3pf").bytes else &.{};
    pub const x3gm: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3gm").bytes else &.{};
    pub const linear: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_linear").bytes else &.{};
    pub const x3seg: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3seg").bytes else &.{};
    pub const dense3: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_dense3").bytes else &.{};
    pub const attn: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_attn").bytes else &.{};
    pub const topk: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_topk").bytes else &.{};
    pub const mhc: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_mhc").bytes else &.{};
    pub const mhc_pf: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_mhc_pf").bytes else &.{};
    pub const router_gemv: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_router_gemv").bytes else &.{};
    pub const pfdense_k8: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pfdense_k8").bytes else &.{};
    pub const pfdense_k10: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pfdense_k10").bytes else &.{};
    pub const pfdense_k12: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pfdense_k12").bytes else &.{};
    pub const pfdense_k16: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pfdense_k16").bytes else &.{};
    pub const engram_gate: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_engram_gate").bytes else &.{};
    pub const l2pace: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_l2pace").bytes else &.{};
    pub const l2pf: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_l2pf").bytes else &.{};
    pub const x3gm_plan: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3gm_plan").bytes else &.{};
    pub const topk_keys: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_topk_keys").bytes else &.{};
    pub const pointwise: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pointwise").bytes else &.{};
    pub const kvsplit: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_kvsplit").bytes else &.{};
    pub const glue: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_glue").bytes else &.{};
    pub const x3gm3: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3gm3").bytes else &.{};
    pub const pfglue: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_pfglue").bytes else &.{};
    pub const kv_glue: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_kv_glue").bytes else &.{};
    pub const router_glue: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_router_glue").bytes else &.{};
    pub const x3ld_epi: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_x3ld_epi").bytes else &.{};
    pub const topk_b: []const u8 = if (available) &Blob("dsv41_fatbin_dsv41_topk_b").bytes else &.{};
};

/// lin2.cu (ours, TF_DSV41_LIN2): optional (zig/build/cuda.zig), an empty image when the build has none.
const Lin2Blob = struct {
    pub const bytes align(16) = @embedFile("dsv41_fatbin_dsv41_lin2").*;
};
pub const lin2_image: []const u8 = &Lin2Blob.bytes;

/// The release-format images (sm_121a only, zig/build/dsv41_units.zig `release`); empty when the build has none.
pub const release_images = struct {
    pub const proj: []const u8 = &Blob("dsv41_fatbin_dsv41_rel").bytes;
    pub const glue: []const u8 = &Blob("dsv41_fatbin_dsv41_rel_glue").bytes;
    pub const ex: []const u8 = &Blob("dsv41_fatbin_dsv41_rel_ex").bytes;
};

/// The release kernels' modules and functions, loaded beside the EXL3 set only for a release_fp8 checkpoint.
pub const Release = struct {
    mods: [3]cuda.Module,
    f: release.Functions,
    ex: release.ex.Functions,

    pub fn unload(r: *Release) void {
        for (&r.mods) |*m| m.unload();
    }
};

fn env(name: [:0]const u8) ?[]const u8 {
    return @import("sys").environment.Process.get(.{}, name);
}

pub const Kernels = struct {
    mods: [30]cuda.Module,
    kv_glue: kv_glue.Functions,
    exl3: exl3.Functions,
    dense: dense.Functions,
    ops: ops.Functions,
    sms: usize,
    rel: ?Release = null,
    tfq6_moe: ?*Tfq6Moe = null,

    pub const Tfq6Moe = struct {
        gpa: std.mem.Allocator,
        kernels: cuda.tfq6.Kernels,
        owned: []cuda.tfq6.OwnedMoeLayer,
        layers: []cuda.tfq6.MoeLayer,

        pub fn deinit(t: *Tfq6Moe) void {
            for (t.owned) |*l| l.deinit();
            t.gpa.free(t.owned);
            t.gpa.free(t.layers);
            t.kernels.unload();
            t.gpa.destroy(t);
        }
    };

    /// Loads every module and resolves every instance the launches can use.
    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (try ctx.capability() < 90) return error.DeepSeekRequiresSm90;
        if (!available) return error.BuiltWithoutKernels;
        const d = ctx.d;
        var k: Kernels = undefined;
        k.rel = null;
        k.tfq6_moe = null;
        const list = [_][]const u8{ images.exl3_experts, images.x3ld, images.x3pf, images.x3gm, images.linear, images.x3seg, images.dense3, images.attn, images.topk, images.mhc, images.mhc_pf, images.router_gemv, images.pfdense_k8, images.pfdense_k10, images.pfdense_k12, images.pfdense_k16, images.engram_gate, images.l2pace, images.l2pf, images.x3gm_plan, images.topk_keys, images.pointwise, images.kvsplit, images.glue, images.x3gm3, images.pfglue, images.router_glue, images.kv_glue, images.x3ld_epi, images.topk_b };
        comptime std.debug.assert(list.len == @typeInfo(@FieldType(Kernels, "mods")).array.len);
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        for (list, 0..) |img, i| {
            k.mods[i] = try cuda.Module.load(d, img);
            loaded += 1;
        }
        // the per-block shared memory opt-in (sm_120 / sm_121: 101,376 B): instances above it are refused one by one
        const optin: u32 = @intCast(try ctx.attribute(.max_shared_memory_per_block_optin));
        k.kv_glue = try kv_glue.Functions.resolve(k.mods[27]);
        k.exl3 = try exl3.Functions.resolve(k.mods[0], k.mods[1], k.mods[2], k.mods[3], k.mods[19], k.mods[24], k.mods[26], k.mods[28], optin);
        k.dense = try dense.Functions.resolve(k.mods[4], k.mods[5], k.mods[6]);
        const m = k.mods;
        k.ops = try ops.Functions.resolve(m[7], m[8], m[9], m[10], m[11], .{ m[12], m[13], m[14], m[15] }, m[16], m[17], m[18], m[20], m[21], m[22], m[23], m[25], m[29], optin);
        // Four starts gained 0.353% cold on TP2, but four-writer yield fell 3.48%. Keep both choices explicit.
        const settings = @import("sys").environment;
        if (!try settings.read(bool, "TF_DSV41_TOP_CACHE", false)) k.ops.top_cached = null;
        k.ops.stream_direct = try settings.read(bool, "TF_DSV41_STREAM_DIRECT", false);
        if (k.ops.stream_direct and k.ops.top_cached == null) return error.StreamDirectNeedsTopCache;
        if (try @import("sys").environment.read(bool, "TF_DS_NON_BOS_GUARD", false))
            k.ops.non_bos_guard = try @import("kernels_non_bos_guard.zig").Set.load(d, if (available) &Blob("dsv41_fatbin_dsv41_router_guard").bytes else &.{});
        errdefer if (k.ops.non_bos_guard) |*g| g.mod.unload();
        k.sms = @intCast(try ctx.attribute(.multiprocessor_count));
        try k.loadLin2(d, blk: {
            var lm = try dense.lin2ModeWk(env("TF_DSV41_LIN2"), env("TF_DSV41_LIN2_PF"), env("TF_DSV41_LIN2_WK"));
            lm.cluster = try dense.lin2Cluster(env("TF_DSV41_LIN2_CLUSTER"));
            break :blk lm;
        });
        return k;
    }

    /// TF_DSV41_LIN2: lin2.cu's module and instances (dense.Ops); refused when the build has no lin2 fatbin.
    pub fn loadLin2(k: *Kernels, d: *const cuda.Driver, mode: dense.Lin2Mode) !void {
        if (!mode.lanes and !mode.linear and !mode.cluster) return;
        if (lin2_image.len == 0) return error.Lin2KernelNotBuilt;
        var m = try cuda.Module.load(d, lin2_image);
        errdefer m.unload();
        k.dense.lin2 = try dense.Lin2.resolve(m, mode);
        std.log.scoped(.dsv41).info("lin2: 17-32-row {s} launches as two-tile variants (one pass over the weights){s}{s}", .{ if (mode.lanes and mode.linear) "dense3 and linear.cu" else if (mode.lanes) "dense3" else "linear.cu", if (mode.linear and !mode.pf) ", linear2 without the k-step prefetch" else "", if (mode.lanes and !mode.wk8) ", lanes2 at 4-warp CTAs only" else if (mode.lanes and !mode.wk4) ", lanes2 at 8-warp CTAs only" else "" });
        if (mode.cluster) std.log.scoped(.dsv41).info("lin2: dense3's split-K launches of up to 32 rows reduce their partials in a cluster's shared memory (TF_DSV41_LIN2_CLUSTER)", .{});
    }

    /// The release-format set on top of `load`'s: GB10's sm_121a block-scaled mma only, else a refusal by name.
    pub fn loadRelease(k: *Kernels, ctx: *const cuda.Context) !void {
        if (k.rel != null) return;
        if (try ctx.capability() != 121) return error.DeepSeekReleaseRequiresSm121;
        if (release_images.proj.len == 0 or release_images.glue.len == 0 or release_images.ex.len == 0) return error.ReleaseKernelsNotBuilt;
        var r: Release = undefined;
        r.mods[0] = try cuda.Module.load(ctx.d, release_images.proj);
        errdefer r.mods[0].unload();
        r.mods[1] = try cuda.Module.load(ctx.d, release_images.glue);
        errdefer r.mods[1].unload();
        r.mods[2] = try cuda.Module.load(ctx.d, release_images.ex);
        errdefer r.mods[2].unload();
        r.f = try release.Functions.resolve(r.mods[0], r.mods[1]);
        r.ex = try release.ex.Functions.resolve(r.mods[2]);
        k.rel = r;
    }

    /// Whether logits keep every fp32 bit (a release checkpoint, its kernels loaded): top-k takes 48-bit keys.
    pub fn wideLogits(k: *const Kernels) bool {
        return k.rel != null;
    }

    /// The release experts' launches on one stream (after `loadRelease`).
    pub fn releaseExOps(k: *const Kernels, s: cuda.Stream) release.ex.Ops {
        return .{ .f = &k.rel.?.ex, .s = s };
    }

    /// The release launches on one stream (after `loadRelease`).
    pub fn releaseOps(k: *const Kernels, s: cuda.Stream) release.Ops {
        return .{ .f = &k.rel.?.f, .s = s };
    }

    /// Every backbone layer's TFQ experts, whole (`cut.len == inter`) or this rank's width `cut` (a partition.Share).
    pub fn loadTfq6Moe(k: *Kernels, gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, pack_dir: []const u8, num_layers: u32, experts_count: u32, dims: u32, inter: u32, cut: anytype, topk: u32) !void {
        if (k.tfq6_moe != null) return;
        const t = try gpa.create(Tfq6Moe);
        errdefer gpa.destroy(t);
        t.gpa = gpa;
        t.kernels = try cuda.tfq6.Kernels.load(d);
        errdefer t.kernels.unload();
        try t.kernels.reserveMoe(4096 * @as(usize, topk) * (@as(usize, cut.len) + @as(usize, dims) / 2 + 256));
        try t.kernels.reserveMoeBatch(4096 * @as(usize, topk));
        t.owned = try gpa.alloc(cuda.tfq6.OwnedMoeLayer, num_layers);
        errdefer gpa.free(t.owned);
        t.layers = try gpa.alloc(cuda.tfq6.MoeLayer, num_layers);
        errdefer gpa.free(t.layers);
        var loaded: usize = 0;
        errdefer for (t.owned[0..loaded]) |*l| l.deinit();

        var pin = try cuda.HostBuffer.alloc(d, 64 << 20);
        defer pin.free();
        var slots: [4]ShardSlot = .{ .{}, .{}, .{}, .{} };
        defer for (&slots) |*sl| sl.deinit(gpa, io);

        var total_bytes: u64 = 0;
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        var base_li: usize = 0;
        while (base_li < num_layers) : (base_li += 4) {
            const batch = @min(@as(usize, 4), num_layers - base_li);
            var batch_paths: [4][]const u8 = undefined;
            for (0..batch) |bi| {
                if (slots[bi].path.len > 0) {
                    gpa.free(slots[bi].path);
                    slots[bi].path = &.{};
                }
                slots[bi].path = (try cuda.tfq6.findMoeShard(gpa, io, pack_dir, base_li + bi)) orelse return error.MissingTfq6MoeShard;
                batch_paths[bi] = slots[bi].path;
            }
            try readShardBatch(gpa, io, &slots, batch_paths[0..batch]);
            for (0..batch) |bi| {
                const li = base_li + bi;
                const bytes = slots[bi].buf[0..slots[bi].len];
                t.owned[li] = if (cut.len == inter)
                    try cuda.tfq6.uploadMoeBytesFullFast(gpa, d, pin.bytes, slots[bi].path, bytes, experts_count, dims, inter)
                else
                    try cuda.tfq6.moe_width.upload(gpa, d, slots[bi].path, bytes, experts_count, dims, inter, cut.lo, cut.len);
                t.layers[li] = t.owned[li].layer;
                total_bytes += t.owned[li].bytes;
                loaded += 1;
            }
            if ((loaded % 8) == 0 or loaded == num_layers) {
                const ems = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
                std.log.scoped(.dsv41).info("tfq moe: {d}/{d} layers ({d:.2} GiB) in {d:.0} ms", .{ loaded, num_layers, @as(f64, @floatFromInt(total_bytes)) / (1 << 30), ems });
            }
        }
        const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
        std.log.scoped(.dsv41).info("tfq moe: {d} layers uploaded, width {d}+{d} of {d} ({d:.2} GiB, a8={any}) in {d:.0} ms", .{ num_layers, cut.lo, cut.len, inter, @as(f64, @floatFromInt(total_bytes)) / (1 << 30), if (num_layers > 0) t.layers[0].prefers_a8 else false, ms });
        k.tfq6_moe = t;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.tfq6_moe) |t| t.deinit();
        if (k.rel) |*r| r.unload();
        if (k.dense.lin2) |*l| l.module.unload();
        if (k.ops.non_bos_guard) |*g| g.mod.unload();
        for (&k.mods) |*m| m.unload();
    }

    /// The routed-expert launches on one stream.
    pub fn experts(k: *const Kernels, s: cuda.Stream) exl3.Ops {
        return .{ .f = &k.exl3, .s = s, .sms = k.sms };
    }

    /// Attention, top-k, mHC, router, pfdense, Engram gate and L2 launches on one stream.
    pub fn others(k: *const Kernels, s: cuda.Stream) ops.Ops {
        return .{ .f = &k.ops, .s = s };
    }

    pub fn kvStore(k: *const Kernels, s: cuda.Stream) kv_glue.Ops {
        return .{ .f = &k.kv_glue, .stream = s };
    }

    /// The dense-linear launches on one stream.
    pub fn linears(k: *const Kernels, s: cuda.Stream) dense.Ops {
        return .{ .f = &k.dense, .s = s };
    }
};

pub const ShardSlot = struct {
    path: []u8 = &.{},
    buf: []u8 = &.{},
    len: usize = 0,
    file: ?std.Io.File = null,
    err: ?anyerror = null,

    pub fn deinit(self: *ShardSlot, gpa: std.mem.Allocator, io: std.Io) void {
        if (self.file) |f| {
            f.close(io);
            self.file = null;
        }
        if (self.buf.len > 0) {
            gpa.free(self.buf);
            self.buf = &.{};
        }
        if (self.path.len > 0) {
            gpa.free(self.path);
            self.path = &.{};
        }
        self.len = 0;
        self.err = null;
    }

    fn readOne(slot: *ShardSlot, f_in: std.Io.File, io_: std.Io) void {
        slot.err = null;
        var f = f_in;
        defer {
            if (comptime @import("builtin").os.tag == .linux) _ = std.os.linux.fadvise(f.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
            f.close(io_);
        }
        const got = f.readPositionalAll(io_, slot.buf[0..slot.len], 0) catch |e| {
            slot.err = e;
            return;
        };
        if (got != slot.len) {
            slot.err = error.ShortRead;
            return;
        }
    }
};

/// Opens and sizes all batch slots before spawning readers; joins every started thread on exit.
pub fn readShardBatch(gpa: std.mem.Allocator, io: std.Io, slots: []ShardSlot, paths: []const []const u8) !void {
    std.debug.assert(paths.len <= slots.len and paths.len <= 4);
    var threads: [4]?std.Thread = .{ null, null, null, null };
    defer {
        for (&threads) |*th| {
            if (th.*) |t| {
                t.join();
                th.* = null;
            }
        }
        for (slots[0..paths.len]) |*sl| {
            if (sl.file) |f| {
                f.close(io);
                sl.file = null;
            }
        }
    }
    for (paths, 0..) |p, bi| {
        if (slots[bi].file) |prev| {
            prev.close(io);
            slots[bi].file = null;
        }
        slots[bi].err = null;
        slots[bi].len = 0;
        var f = try std.Io.Dir.cwd().openFile(io, p, .{});
        errdefer f.close(io);
        const need = std.math.cast(usize, try f.length(io)) orelse return error.InvalidTfq6Shard;
        if (need > slots[bi].buf.len) {
            const next = try gpa.alloc(u8, need);
            if (slots[bi].buf.len > 0) gpa.free(slots[bi].buf);
            slots[bi].buf = next;
        }
        slots[bi].len = need;
        slots[bi].file = f;
    }
    for (0..paths.len) |bi| {
        const f = slots[bi].file.?;
        slots[bi].file = null;
        threads[bi] = std.Thread.spawn(.{}, ShardSlot.readOne, .{ &slots[bi], f, io }) catch null;
        if (threads[bi] == null) ShardSlot.readOne(&slots[bi], f, io);
    }
    for (0..paths.len) |bi| {
        if (threads[bi]) |th| {
            th.join();
            threads[bi] = null;
        }
    }
    for (0..paths.len) |bi| {
        if (slots[bi].err) |e| return e;
    }
}

test {
    std.testing.refAllDecls(kv_glue);
    std.testing.refAllDecls(kv_glue.Ops);
    std.testing.refAllDecls(exl3);
    std.testing.refAllDecls(exl3.Ops);
    std.testing.refAllDecls(exl3.Functions);
    std.testing.refAllDecls(dense);
    std.testing.refAllDecls(dense.Ops);
    std.testing.refAllDecls(dense.Functions);
    std.testing.refAllDecls(Kernels);
    std.testing.refAllDecls(replay);
    std.testing.refAllDecls(ops);
    std.testing.refAllDecls(ops.Ops);
    std.testing.refAllDecls(ops.Functions);
    std.testing.refAllDecls(release);
    std.testing.refAllDecls(release.Ops);
}

test {
    _ = ops;
    _ = replay;
    _ = dense;
    _ = exl3;
    _ = kv_glue;
    _ = release;
    _ = @import("release_split.zig");
    std.testing.refAllDecls(@import("kernels_replay_release.zig"));
    _ = @import("kernels_shapes.zig");
}

test "DeepSeek refuses pre-cluster GPUs before loading any image" {
    const abi = cuda.abi;
    const Fake = struct {
        var sm: u32 = 0;
        var loads: usize = 0;
        var failed: bool = false;
        fn attribute(out: *c_int, key: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            if (failed) return abi.error_not_ready;
            out.* = switch (key) {
                .compute_capability_major => @intCast(sm / 10),
                .compute_capability_minor => @intCast(sm % 10),
                else => unreachable,
            };
            return abi.success;
        }
        fn shared(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
            return abi.error_not_ready;
        }
        fn load(_: *abi.Module, _: ?*const anyopaque) callconv(.c) abi.Result {
            loads += 1;
            return abi.error_not_ready;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuModuleLoadData = Fake.load;
    driver.api.cuFuncSetAttribute = Fake.shared;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    Fake.loads = 0;
    Fake.failed = false;
    for ([_]u32{ 80, 86, 89 }) |sm| {
        Fake.sm = sm;
        try std.testing.expectError(error.DeepSeekRequiresSm90, Kernels.load(&ctx));
        try std.testing.expectEqual(@as(usize, 0), Fake.loads);
    }
    for ([_]u32{ 90, 100, 120, 121 }) |sm| {
        Fake.sm = sm;
        const before = Fake.loads;
        try std.testing.expectError(if (available) error.NotReady else error.BuiltWithoutKernels, Kernels.load(&ctx));
        try std.testing.expectEqual(before + @intFromBool(available), Fake.loads);
    }
    const group: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(1) };
    try std.testing.expectError(error.NotReady, group.allowDynamicShared(48 * 1024));
    Fake.failed = true;
    const before = Fake.loads;
    try std.testing.expectError(error.NotReady, Kernels.load(&ctx));
    try std.testing.expectEqual(before, Fake.loads);
}

test "DeepSeek release kernels refuse every GPU but sm_121 before loading an image" {
    const abi = cuda.abi;
    const Fake = struct {
        var sm: u32 = 0;
        var loads: usize = 0;
        fn attribute(out: *c_int, key: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = switch (key) {
                .compute_capability_major => @intCast(sm / 10),
                .compute_capability_minor => @intCast(sm % 10),
                else => unreachable,
            };
            return abi.success;
        }
        fn load(_: *abi.Module, _: ?*const anyopaque) callconv(.c) abi.Result {
            loads += 1;
            return abi.error_not_ready;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuDeviceGetAttribute = Fake.attribute;
    driver.api.cuModuleLoadData = Fake.load;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var k: Kernels = undefined;
    k.rel = null;
    Fake.loads = 0;
    for ([_]u32{ 90, 100, 110, 120 }) |sm| {
        Fake.sm = sm;
        try std.testing.expectError(error.DeepSeekReleaseRequiresSm121, k.loadRelease(&ctx));
        try std.testing.expectEqual(@as(usize, 0), Fake.loads);
    }
    Fake.sm = 121;
    const built = release_images.proj.len > 0 and release_images.glue.len > 0 and release_images.ex.len > 0;
    try std.testing.expectError(if (built) error.NotReady else error.ReleaseKernelsNotBuilt, k.loadRelease(&ctx));
    try std.testing.expectEqual(@intFromBool(built), Fake.loads);
    try std.testing.expect(k.rel == null);
}
