//! CUDA serving bridge for DeepSeek-V4.1 opt-in SSD routed-expert residency on unified-memory ATS GPUs.
const std = @import("std");
const quiet = @import("builtin").is_test;
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const ckpt_pack = @import("pack.zig");
const plan = @import("plan.zig");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const fwd = @import("forward.zig");
const embed_mmap = @import("embed_mmap.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const ssd_rt = @import("ssd_expert_runtime.zig");

const log = std.log.scoped(.dsv41);

pub const State = struct {
    runtime: ssd_rt.Runtime,
    ids_host: std.ArrayList(i32) = .empty,
    ucount_host: [1]i32 = .{0},

    pub fn hasLayer(self: *const State, checkpoint_layer: u32) bool {
        return self.runtime.hasLayer(checkpoint_layer);
    }

    pub fn layerIndices(self: *const State) []const u32 {
        return self.runtime.reader.loaded.layer_indices;
    }

    pub fn releaseAfterSync(self: *State) void {
        self.runtime.releasePinned() catch |err| {
            if (!quiet) log.warn("dsv41 ssd_experts: unpin after sync failed ({t})", .{err});
        };
    }

    /// Formats cumulative SSD expert cache stats for shutdown logs and device receipts.
    pub fn formatStats(stats: ssd_rt.CumulativeStats, buf: []u8) ![]const u8 {
        const read_mib = @as(f64, @floatFromInt(stats.bytes_read)) / (1024.0 * 1024.0);
        return std.fmt.bufPrint(
            buf,
            "ensures={d}, hits={d}, misses={d}, evictions={d}, read_mib={d:.1}",
            .{ stats.ensure_calls, stats.hits, stats.misses, stats.evictions, read_mib },
        );
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        if (!quiet) {
            var sb: [160]u8 = undefined;
            if (formatStats(self.runtime.stats, &sb)) |line| {
                log.info("dsv41 ssd_experts: stats ({s})", .{line});
            } else |_| {}
        }
        self.releaseAfterSync();
        self.ids_host.deinit(gpa);
        self.runtime.deinit();
        gpa.destroy(self);
    }
};

/// Resolves opt-in `TF_DSV41_SSD_EXPERTS_GIB`/`_DIR` at boot; returns `null` when disabled or unconfigured.
pub fn openFromEnv(
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    cfg: *const Config,
    pack: *const ckpt_pack.Pack,
    pl: *const plan.Plan,
    prepared_boot: bool,
) !?*State {
    const ssd_cfg = try ssd_pack.SsdConfig.fromEnv();
    if (!std.math.isFinite(ssd_cfg.gib) or ssd_cfg.gib < 0.0) return error.InvalidSsdBudget;
    if (ssd_cfg.gib == 0.0) return null;
    const dir = ssd_cfg.dir orelse {
        if (!quiet) log.warn(
            "dsv41 ssd_experts: TF_DSV41_SSD_EXPERTS_GIB={d:.2} set without TF_DSV41_SSD_EXPERTS_DIR; falling back to resident path",
            .{ssd_cfg.gib},
        );
        return null;
    };
    if (prepared_boot) {
        if (!quiet) log.err("dsv41 ssd_experts: cannot combine TF_DSV41_SSD_EXPERTS_GIB with TF_DSV41_PREPARED_ONLY", .{});
        return error.UnsupportedMode;
    }

    if (cfg.tfq6_moe) {
        if (!quiet) log.err("dsv41 ssd_experts: TFQ6 MoE checkpoints are unsupported with SSD routed-expert residency", .{});
        return error.UnsupportedFormat;
    }
    const sm = try ctx.capability();
    const ats = embed_mmap.supported(ctx);
    ssd_rt.admitDevice(sm, ats, cfg.format) catch |err| {
        if (!quiet) log.err(
            "dsv41 ssd_experts: refused ({t}) on sm_{d} ats={} format={t} (requires sm_121 ATS + EXL3 or MXFP4)",
            .{ err, sm, ats, cfg.format },
        );
        return err;
    };

    const raw_bytes = ssd_cfg.gib * (1024.0 * 1024.0 * 1024.0);
    if (!std.math.isFinite(raw_bytes) or raw_bytes >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) {
        return error.InvalidSsdBudget;
    }
    const budget_bytes: u64 = @intFromFloat(@floor(raw_bytes));
    const min_active_slots: u32 = @intCast(cfg.experts);

    var rt = try ssd_rt.Runtime.openPath(gpa, io, dir, pl.rank, pl.world, budget_bytes, min_active_slots, .{});
    errdefer rt.deinit();
    try rt.validateAgainstPlan(pl);
    try rt.verifyCheckpointAnchors(io, pack, pl);

    var ids_host: std.ArrayList(i32) = .empty;
    errdefer ids_host.deinit(gpa);
    const prealloc_ids: usize = @max(@as(usize, cfg.experts), 2048 * @as(usize, cfg.topk));
    try ids_host.ensureTotalCapacity(gpa, prealloc_ids);

    const st = try gpa.create(State);
    st.* = .{ .runtime = rt, .ids_host = ids_host };
    if (!quiet) log.info(
        "dsv41 ssd_experts: active (dir={s}, budget={d:.2} GiB, slots={d}, layers={d}, backend={t}, direct_io={})",
        .{ dir, ssd_cfg.gib, st.runtime.slotCount(), st.runtime.reader.layout().num_layers, st.runtime.reader.backend, st.runtime.reader.direct_io },
    );
    return st;
}

/// Transfers ownership of `ssd_state` onto `f` and enforces Slice 3 execution-mode gates.
pub fn attach(f: *fwd.Forward, ssd_state: *?*State) !void {
    const st = ssd_state.* orelse return;
    if (f.opts.pf_tbo) {
        if (!quiet) log.err("dsv41 ssd_experts: TF_DSV41_PF_TBO=1 is unsupported with SSD routed-expert residency", .{});
        return error.UnsupportedMode;
    }
    f.opts.ssd_layers = st.layerIndices();
    f.ssd_experts = st;
    ssd_state.* = null;
}

/// Stages a host pointer table through cuda.copy_source pinned custody before async H2D.
pub fn uploadPointerTable(d: *const cuda.Driver, stream: cuda.Stream, dst: u64, words: []const u64) !void {
    const bytes = std.mem.sliceAsBytes(words);
    if (bytes.len == 0) return;
    try cuda.copy_source.enqueue(d, dst, bytes, stream);
}

const CudaTableWriter = struct {
    r: *run.Runner,
    mxfp4: bool = false,

    pub fn uploadLayer(self: CudaTableWriter, checkpoint_layer: u32, tables: [3][]const u64) !void {
        var nb: [64]u8 = undefined;
        if (self.mxfp4) {
            const role = try std.fmt.bufPrint(&nb, "s.L{d}.rel.row_ptrs", .{checkpoint_layer});
            const dst = self.r.addressOf(role) orelse return error.PointerTableMissing;
            try uploadPointerTable(self.r.d, self.r.stream, dst, tables[0]);
            return;
        }
        const ex_roles = [_][]const u8{ "tp_g", "tp_u", "tp_d" };
        const gm_roles = [_][]const u8{ "tg", "tu", "td" };
        for (0..3) |p| {
            const ex_name = try std.fmt.bufPrint(&nb, "s.L{d}.ex.{s}", .{ checkpoint_layer, ex_roles[p] });
            const ex_dst = self.r.addressOf(ex_name) orelse return error.PointerTableMissing;
            try uploadPointerTable(self.r.d, self.r.stream, ex_dst, tables[p]);
            const gm_name = try std.fmt.bufPrint(&nb, "s.L{d}.gm.{s}", .{ checkpoint_layer, gm_roles[p] });
            if (self.r.addressOf(gm_name)) |gm_dst| {
                try uploadPointerTable(self.r.d, self.r.stream, gm_dst, tables[p]);
            }
        }
    }
};

/// Decode glue step `glue.ssd_ensure(layer, uids, ucount)`.
pub fn glueDecode(f: *fwd.Forward, r: *run.Runner, c: *const calls.Call) !void {
    const st = f.ssd_experts orelse return error.BadGlue;
    if (c.args.len < 3) return error.BadGlue;
    const L: u32 = @intCast(c.args[0].arg.i);
    if (!st.hasLayer(L)) return;

    const uids_t = c.args[1].arg.t;
    const ucount_t = c.args[2].arg.t;
    const max_ids: usize = @intCast(uids_t.shape[0]);

    try r.stream.synchronize();
    const ucount_addr = try r.tensorAddr(ucount_t);
    try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = ucount_addr, .len = 4 }, 0, std.mem.sliceAsBytes(&st.ucount_host));
    const raw_count = st.ucount_host[0];
    if (raw_count < 0) return error.BadGlue;
    const count: usize = @min(@as(usize, @intCast(raw_count)), max_ids);

    try st.ids_host.resize(f.gpa, count);
    if (count > 0) {
        const uids_addr = try r.tensorAddr(uids_t);
        try cuda.DeviceBuffer.download(
            .{ .d = r.d, .ptr = uids_addr, .len = count * 4 },
            0,
            std.mem.sliceAsBytes(st.ids_host.items[0..count]),
        );
    }
    _ = try st.runtime.ensureLayer(L, st.ids_host.items[0..count], CudaTableWriter{ .r = r, .mxfp4 = st.runtime.weightFormat() == .mxfp4 });
}

/// Release MXFP4 glue step `glue.ssd_ensure_release(layer, active, nactive)`.
pub fn glueRelease(f: *fwd.Forward, r: *run.Runner, c: *const calls.Call) !void {
    return glueDecode(f, r, c);
}

/// Prefill glue step `glue.ssd_ensure_prefill(layer, pk)`.
pub fn gluePrefill(f: *fwd.Forward, r: *run.Runner, c: *const calls.Call) !void {
    const st = f.ssd_experts orelse return error.BadGlue;
    if (c.args.len < 2) return error.BadGlue;
    const L: u32 = @intCast(c.args[0].arg.i);
    if (!st.hasLayer(L)) return;

    const pk = c.args[1].arg.t;
    const rows: usize = @intCast(pk.shape[0]);
    const cols: usize = @intCast(pk.shape[1]);
    const stride: usize = @intCast(pk.stride[0]);
    if (rows == 0 or cols == 0 or stride < cols) return error.BadGlue;

    try r.stream.synchronize();
    const total_words = if (rows == 1) cols else rows * stride;
    try st.ids_host.resize(f.gpa, total_words);
    const pk_addr = try r.tensorAddr(pk);
    try cuda.DeviceBuffer.download(
        .{ .d = r.d, .ptr = pk_addr, .len = total_words * 4 },
        0,
        std.mem.sliceAsBytes(st.ids_host.items[0..total_words]),
    );

    if (rows == 1 or stride == cols) {
        _ = try st.runtime.ensureLayer(L, st.ids_host.items[0..total_words], CudaTableWriter{ .r = r });
        return;
    }
    // Compact strided rows in place so only valid `[0..cols]` entries per row are inspected.
    var out_n: usize = 0;
    for (0..rows) |row| {
        const src = st.ids_host.items[row * stride ..][0..cols];
        for (src) |v| {
            st.ids_host.items[out_n] = v;
            out_n += 1;
        }
    }
    _ = try st.runtime.ensureLayer(L, st.ids_host.items[0..out_n], CudaTableWriter{ .r = r });
}

test "ssd_expert_cuda uploadPointerTable stages pointer tables through copy_source pinned custody" {
    const abi = cuda.abi;
    const Fake = struct {
        var pinned: [4096]u8 align(16) = undefined;
        var allocs: usize = 0;
        var frees: usize = 0;
        var htod_src: usize = 0;
        var landed: [24]u8 = @splat(0);
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            if (len > pinned.len) return abi.error_not_ready;
            allocs += 1;
            out.* = &pinned[0];
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            frees += 1;
            return abi.success;
        }
        fn htod(_: abi.DevicePtr, src: ?*const anyopaque, len: usize, _: abi.Stream) callconv(.c) abi.Result {
            htod_src = @intFromPtr(src.?);
            @memcpy(landed[0..@min(len, landed.len)], @as([*]const u8, @ptrCast(src.?))[0..@min(len, landed.len)]);
            return abi.success;
        }
        fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x70);
            return abi.success;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn evDone(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
    };
    Fake.allocs = 0;
    Fake.frees = 0;
    Fake.htod_src = 0;
    Fake.landed = @splat(0);
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.htod;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventQuery = Fake.evDone;
    d.api.cuEventSynchronize = Fake.evDone;
    d.api.cuEventDestroy_v2 = Fake.evDone;
    d.api.cuStreamSynchronize = Fake.sync;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x7500) };
    defer cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    const table = [_]u64{ 0x1000, 0x2000, 0x3000 };
    try uploadPointerTable(&d, stream, 0x9000, &table);
    try stream.synchronize();
    try std.testing.expectEqual(@intFromPtr(&Fake.pinned[0]), Fake.htod_src);
    try std.testing.expect(Fake.htod_src != @intFromPtr(&table[0]));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&table), &Fake.landed);
    try std.testing.expectEqual(@as(usize, 1), Fake.allocs);
    try std.testing.expectEqual(@as(usize, 1), Fake.frees);
}
