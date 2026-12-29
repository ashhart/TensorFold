//! Counting-fake host ownership tests for EXL3 NaxPipes.load/Pipes.init and FITQ 2.0 Store.loadLayer.
const std = @import("std");
const fake = @import("metal");
const fitq = @import("safetensors").fitq;
const fitq2 = fitq.v2;
const config = @import("config.zig");
const exl3 = @import("native_exl3.zig");
const fitq2_store = @import("native_fitq2.zig");

const StFile = std.meta.Elem(@TypeOf(@as(fitq2.Container, undefined).files));

fn expectClean() !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), fake.live_libs);
    try t.expectEqual(@as(usize, 0), fake.live_pipes);
    try t.expectEqual(@as(usize, 0), fake.live_bufs);
    try t.expectEqual(@as(usize, 0), fake.live_maps);
    try t.expectEqual(@as(usize, 0), fake.double_frees);
}

fn testConfig() config.Config {
    var c: config.Config = undefined;
    c.hidden = 128;
    c.moe_inter = 128;
    c.experts = 1;
    return c;
}

fn writeDummyShard(dir: std.Io.Dir, name: []const u8, total_bytes: usize) ![:0]u8 {
    const raw = try std.testing.allocator.alloc(u8, total_bytes);
    defer std.testing.allocator.free(raw);
    @memset(raw, 0);
    std.mem.writeInt(u64, raw[0..8], 2, .little);
    @memcpy(raw[8..10], "{}");
    try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = raw });
    return dir.realPathFileAlloc(std.testing.io, name, std.testing.allocator);
}

const SyntheticStore = struct {
    tmp: std.testing.TmpDir,
    files: [2]StFile,
    bufs: [2]?fake.Buffer = @splat(null),
    fallbacks: [2]?fake.MappedFile = @splat(null),
    records: [5]fitq.Record,

    fn init() !SyntheticStore {
        const gpa = std.testing.allocator;
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();

        const page = std.heap.pageSize();
        const p0 = try writeDummyShard(tmp.dir, "s0.safetensors", page);
        defer gpa.free(p0);
        const p1 = try writeDummyShard(tmp.dir, "s1.safetensors", @max(page * 2, 32768));
        defer gpa.free(p1);

        var f0 = try StFile.open(gpa, io, p0);
        errdefer f0.close(io);
        var f1 = try StFile.open(gpa, io, p1);
        errdefer f1.close(io);

        const m0 = f0.map.memory;
        const m1 = f1.map.memory;
        const w_bytes: usize = 5120; // fq2p5 [128, 128]
        const s_bytes: usize = 512; // 128 * f32
        const os_bytes: usize = 16; // 128 sign bits
        const unit_f32: f32 = @bitCast(@as(u32, 0x3E05617A));

        const mkPacked = struct {
            fn f(name: []const u8, sign_in: []const u8, base: usize, mem: []const u8) fitq.Record {
                return .{
                    .name = name,
                    .kind = .@"packed",
                    .layer = 0,
                    .role = "moe",
                    .rank = 2,
                    .shape = .{ 128, 128, 1, 1, 1 },
                    .code2 = .fq2p5,
                    .s_row_f32 = true,
                    .input_major = true,
                    .unit = @floatCast(unit_f32),
                    .rot_in = 128,
                    .rot_out = 128,
                    .sign_in = sign_in,
                    .parts = .{
                        .streams = mem[base .. base + w_bytes],
                        .s_row = mem[base + w_bytes .. base + w_bytes + s_bytes],
                        .out_signs = mem[base + w_bytes + s_bytes .. base + w_bytes + s_bytes + os_bytes],
                    },
                };
            }
        }.f;

        // Alphabetical order for fitq.Index binary search; signs live on shard 0, expert weights on shard 1.
        const stride = w_bytes + s_bytes + os_bytes;
        const records = [5]fitq.Record{
            .{
                .name = "L0.in.down.k128",
                .kind = .signs,
                .layer = 0,
                .role = "signs",
                .rank = 1,
                .shape = .{ 128, 1, 1, 1, 1 },
                .n = 128,
                .block = 128,
                .parts = .{ .bits = m0[64..80] },
            },
            .{
                .name = "L0.in.gu.k128",
                .kind = .signs,
                .layer = 0,
                .role = "signs",
                .rank = 1,
                .shape = .{ 128, 1, 1, 1, 1 },
                .n = 128,
                .block = 128,
                .parts = .{ .bits = m0[80..96] },
            },
            mkPacked("model.layers.0.mlp.experts.0.down_proj.weight", "L0.in.down.k128", 64, m1),
            mkPacked("model.layers.0.mlp.experts.0.gate_proj.weight", "L0.in.gu.k128", 64 + stride, m1),
            mkPacked("model.layers.0.mlp.experts.0.up_proj.weight", "L0.in.gu.k128", 64 + stride * 2, m1),
        };
        return .{ .tmp = tmp, .files = .{ f0, f1 }, .records = records };
    }

    fn store(self: *SyntheticStore) fitq2_store.Store {
        return .{
            .gpa = std.testing.allocator,
            .io = std.testing.io,
            .container = .{
                .gpa = std.testing.allocator,
                .files = &self.files,
                .head = .{
                    .text = "",
                    .root = undefined,
                    .meta = undefined,
                    .tensors = undefined,
                    .snapshot = null,
                    .partial = null,
                    .shards = &.{},
                    .records = &self.records,
                    .skipped = &.{},
                    .weights_sha256 = @splat(0),
                    .total_shard_bytes = self.files[0].map.memory.len + self.files[1].map.memory.len,
                },
            },
            .bufs = &self.bufs,
            .fallback_maps = &self.fallbacks,
        };
    }

    fn releaseBuffers(self: *SyntheticStore) void {
        for (&self.bufs) |*mb| if (mb.*) |b| {
            b.deinit();
            mb.* = null;
        };
        for (&self.fallbacks) |*mm| if (mm.*) |m| {
            m.deinit();
            mm.* = null;
        };
    }

    fn deinit(self: *SyntheticStore) void {
        self.releaseBuffers();
        for (&self.files) |*f| f.close(std.testing.io);
        self.tmp.cleanup();
    }
};

test "EXL3 NaxPipes.load releases all previously loaded pipelines on missing or narrow kernel" {
    const t = std.testing;
    fake.reset(false);
    const lib0 = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
    try t.expect(exl3.NaxPipes.load(.{}, lib0, true) == null);
    lib0.deinit();
    try expectClean();

    fake.reset(true);
    const lib1 = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
    try t.expect(exl3.NaxPipes.load(.{}, lib1, false) == null);
    lib1.deinit();
    try expectClean();

    for (0..20) |k| {
        fake.reset(true);
        const lib = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
        fake.fail_opt_at = k;
        try t.expect(exl3.NaxPipes.load(.{}, lib, true) == null);
        try t.expectEqual(@as(usize, 0), fake.live_pipes);
        try t.expectEqual(@as(usize, 0), fake.double_frees);
        lib.deinit();
        try expectClean();

        fake.reset(true);
        const lib_n = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
        fake.narrow_opt_at = k;
        fake.narrow_threads = if (k < 10 and (k % 5) < 3) 128 else 64;
        try t.expect(exl3.NaxPipes.load(.{}, lib_n, true) == null);
        try t.expectEqual(@as(usize, 0), fake.live_pipes);
        try t.expectEqual(@as(usize, 0), fake.double_frees);
        lib_n.deinit();
        try expectClean();
    }

    fake.reset(true);
    const lib_ok = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
    var nax = exl3.NaxPipes.load(.{}, lib_ok, true).?;
    try t.expectEqual(@as(usize, 20), fake.live_pipes);
    nax.deinit();
    lib_ok.deinit();
    try expectClean();
}

test "EXL3 Pipes.init cleans up partial pipelines on mandatory failure and handles narrow bucket" {
    const t = std.testing;
    for (0..6) |k| {
        fake.reset(true);
        const lib_ops = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
        fake.fail_pipe_at = k;
        try t.expectError(error.PipelineFailed, exl3.Pipes.init(.{}, lib_ops, true));
        lib_ops.deinit();
        try expectClean();
    }

    fake.reset(true);
    const lib_ops = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
    fake.fail_lib_at = 1;
    try t.expectError(error.LibraryFailed, exl3.Pipes.init(.{}, lib_ops, true));
    lib_ops.deinit();
    try expectClean();

    fake.reset(true);
    const lib_narrow = try fake.Library.fromSource(.{}, "", fake.CompileOptions.mlx());
    fake.narrow_pipe_at = 5; // bucket maxThreads < 256 disables NAX without leaking
    fake.narrow_threads = 128;
    var p = try exl3.Pipes.init(.{}, lib_narrow, true);
    try t.expect(p.nax == null);
    try t.expectEqual(@as(usize, 6), fake.live_pipes);
    p.deinit();
    lib_narrow.deinit();
    try expectClean();
}

test "FITQ2 Store.loadLayer never double-releases jobs_buf on shard map, buffer, or owned.append failure" {
    const t = std.testing;
    const c = testConfig();

    // 1. Shard 1 ensureMapped fails before jobs_buf is allocated (closes V3 double-release ordering).
    {
        fake.reset(true);
        var syn = try SyntheticStore.init();
        defer syn.deinit();
        var st = syn.store();
        var owned: std.ArrayList(fake.Buffer) = .empty;
        defer owned.deinit(t.allocator);
        fake.fail_nocopy_at = 1; // shard 0 signs succeed; shard 1 weights fail direct no-copy
        fake.fail_map_at = 0; // fallback MappedFile.open also fails
        try t.expectError(error.MappedFileFailed, st.loadLayer(&owned, t.allocator, .{}, &c, 0));
        try t.expectEqual(@as(usize, 0), fake.buf_calls);
        try t.expectEqual(@as(usize, 0), owned.items.len);
        syn.releaseBuffers();
        try expectClean();
    }

    // 2. jobs_buf device.buffer allocation fails after both shards map cleanly.
    {
        fake.reset(true);
        var syn = try SyntheticStore.init();
        defer syn.deinit();
        var st = syn.store();
        var owned: std.ArrayList(fake.Buffer) = .empty;
        defer owned.deinit(t.allocator);
        fake.fail_buf_at = 0;
        try t.expectError(error.MetalBufferFailed, st.loadLayer(&owned, t.allocator, .{}, &c, 0));
        try t.expectEqual(@as(usize, 0), owned.items.len);
        try t.expectEqual(@as(usize, 2), fake.live_bufs);
        syn.releaseBuffers();
        try expectClean();
    }

    // 3. owned.append fails with OOM after jobs_buf allocation: errdefer releases jb exactly once.
    {
        fake.reset(true);
        var syn = try SyntheticStore.init();
        defer syn.deinit();
        var st = syn.store();
        var owned: std.ArrayList(fake.Buffer) = .empty;
        defer owned.deinit(t.allocator);
        var fa = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
        try t.expectError(error.OutOfMemory, st.loadLayer(&owned, fa.allocator(), .{}, &c, 0));
        try t.expectEqual(@as(usize, 1), fake.buf_calls);
        try t.expectEqual(@as(usize, 0), owned.items.len);
        try t.expectEqual(@as(usize, 2), fake.live_bufs); // only the 2 store-owned shard mappings remain
        try t.expectEqual(@as(usize, 0), fake.double_frees);
        syn.releaseBuffers();
        try expectClean();
    }

    // 4. Full success: jobs_buf transfers to owned, shards stay owned by store, teardown frees all once.
    {
        fake.reset(true);
        var syn = try SyntheticStore.init();
        defer syn.deinit();
        var st = syn.store();
        var owned: std.ArrayList(fake.Buffer) = .empty;
        defer owned.deinit(t.allocator);
        const layer = try st.loadLayer(&owned, t.allocator, .{}, &c, 0);
        try t.expectEqual(@as(u8, 1), layer.slab_count);
        try t.expect(layer.guPureC7() and layer.dnPureC7());
        try t.expectEqual(@as(usize, 1), owned.items.len);
        try t.expectEqual(@as(usize, 3), fake.live_bufs);
        for (owned.items) |b| b.deinit();
        syn.releaseBuffers();
        try expectClean();
    }
}
