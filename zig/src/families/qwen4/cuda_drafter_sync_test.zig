//! Regressions for coalesced Qwen4 CUDA drafter syncs (DFlash2 topkBatch/attend/lattices and MTP experts).
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const op = @import("qwen27_dflash").operators;
const dcfg = @import("qwen27_dflash").config;
const batch_ops = @import("dflash2_ops_batch.zig");
const support = @import("engine_test.zig");
const mtp_fx = @import("mtp_drafter_test.zig");

const MockCuda = struct {
    pub const Driver = struct {};
    pub const Module = void;
    pub const Function = u8;
    pub const Stream = struct {
        d: *const Driver,
        handle: u8 = 0,
        pub fn synchronize(_: @This()) !void {
            syncs += 1;
        }
    };
    pub const Context = struct {
        d: *const Driver,
        pub fn makeCurrent(_: @This()) !void {}
    };
    pub const norms = struct {
        pub const Norms = void;
    };
    pub const block_attention = struct {
        pub const BlockAttention = struct {
            pub fn run(_: @This(), _: Stream, _: u64, _: u64, _: u64, table: u64, lens: u64, _: u64, _: anytype) !void {
                last_table_ptr = table;
                last_lens_ptr = lens;
                attn_runs += 1;
            }
        };
    };

    var live: usize = 0;
    var syncs: usize = 0;
    var downloads: usize = 0;
    var uploads: usize = 0;
    var launches: usize = 0;
    var topk_launches: usize = 0;
    var attn_runs: usize = 0;
    var last_table_ptr: u64 = 0;
    var last_lens_ptr: u64 = 0;
    var inject_bad_id: ?u32 = null;
    var inject_nan: bool = false;

    fn reset() void {
        syncs = 0;
        downloads = 0;
        uploads = 0;
        launches = 0;
        topk_launches = 0;
        attn_runs = 0;
        last_table_ptr = 0;
        last_lens_ptr = 0;
        inject_bad_id = null;
        inject_nan = false;
    }

    pub const DeviceBuffer = struct {
        d: *const Driver,
        ptr: u64,
        len: usize,
        mem: ?[]align(16) u8 = null,

        fn bytes(b: @This()) []u8 {
            if (b.mem) |mem| return mem;
            return @as([*]u8, @ptrFromInt(b.ptr))[0..b.len];
        }
        pub fn alloc(d: *const Driver, n: usize) !@This() {
            const data = try a.alignedAlloc(u8, .@"16", n);
            @memset(data, 0);
            live += 1;
            return .{ .d = d, .ptr = @intFromPtr(data.ptr), .len = n, .mem = data };
        }
        pub fn free(b: *@This()) void {
            if (b.mem) |mem| a.free(mem);
            live -= 1;
        }
        pub fn at(b: @This(), offset: usize) !u64 {
            if (offset > b.len) return error.Invalid;
            return b.ptr + offset;
        }
        pub fn uploadAsync(b: @This(), offset: usize, data: []const u8, _: u8) !void {
            uploads += 1;
            @memcpy(b.bytes()[offset..][0..data.len], data);
        }
        pub fn download(b: @This(), offset: usize, out: []u8) !void {
            downloads += 1;
            @memcpy(out, b.bytes()[offset..][0..out.len]);
        }
    };

    pub const Args = struct {
        ptrs: [4]u64 = @splat(0),
        n_ptrs: usize = 0,
        rows: u32 = 0,
        vocab: u32 = 0,
        k: u32 = 0,

        pub fn add(self: *@This(), v: anytype) void {
            const V = @TypeOf(v);
            if (V == u64) {
                if (self.n_ptrs < self.ptrs.len) {
                    self.ptrs[self.n_ptrs] = v;
                    self.n_ptrs += 1;
                }
            } else if (@typeInfo(V) == .@"struct" and @hasField(V, "vocab") and @hasField(V, "k")) {
                self.rows = v.rows;
                self.vocab = v.vocab;
                self.k = v.k;
            }
        }
    };

    pub const launch = struct {
        const Dim = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
        const Config = struct { grid: Dim, block: Dim, shared: u32 = 0 };

        pub fn launch(f: Function, _: Config, _: Stream, args: *Args) !void {
            launches += 1;
            if (f == 7) {
                topk_launches += 1;
                const pairs = @as(usize, args.rows) * args.k;
                const vals = @as([*]f32, @ptrFromInt(args.ptrs[1]))[0..pairs];
                const ids = @as([*]u32, @ptrFromInt(args.ptrs[2]))[0..pairs];
                const tag: u32 = @truncate(args.ptrs[0] >> 4);
                for (0..pairs) |i| {
                    vals[i] = if (inject_nan and i == 0) std.math.nan(f32) else @as(f32, @floatFromInt(tag + i)) * 0.25;
                    ids[i] = if (inject_bad_id) |bad| (if (i == 0) bad else @intCast((tag + i) % args.vocab)) else @intCast((tag + i) % args.vocab);
                }
            }
        }
    };
};

const K = @import("cuda_dflash2_kernels.zig").Kernels(MockCuda);
const B = @import("cuda_storage.zig").Backend(MockCuda);
const Scratch = @import("arena.zig").Arena(B);
const T = Scratch.Tensor;

fn fakeTensor(d: *const MockCuda.Driver, ptr: u64, rows: usize, width: usize) T {
    return .{ .buffer = .{ .d = d, .ptr = ptr, .len = rows * width * 2 }, .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}

test "Qwen4 DFlash2 CUDA topkBatch: coalesces single, paired, and chunked reads and fails closed" {
    MockCuda.reset();
    var drv: MockCuda.Driver = .{};
    const ctx: MockCuda.Context = .{ .d = &drv };
    var be: B = .{ .driver = &drv, .stream = .{ .d = &drv }, .context = &ctx };
    var k: K = .{ .a = a, .b = &be, .draft = {}, .topk_module = {}, .rows_module = {}, .conv_fn = 1, .rope_fn = 2, .heads_fn = 3, .topk_fn = 7, .rows_fn = 8, .norms = {}, .attention = .{}, .small = try be.allocate(4096) };
    defer be.release(k.small);

    // Single stream: 1 sync + 1 download (was 2).
    var ids1: [7 * 16]u32 = undefined;
    var vals1: [7 * 16]f32 = undefined;
    try k.topk(fakeTensor(&drv, 0x1000, 7, 1024), 16, &ids1, &vals1);
    try t.expectEqual(@as(usize, 1), MockCuda.topk_launches);
    try t.expectEqual(@as(usize, 1), MockCuda.syncs);
    try t.expectEqual(@as(usize, 1), MockCuda.downloads);
    try t.expectEqual(@as(u32, 0x100 % 1024), ids1[0]);
    try t.expectEqual(@as(f32, @as(f32, @floatFromInt(0x100)) * 0.25), vals1[0]);

    // Two paired streams (2 * 7 * 16 = 224 <= 256): 2 launches queued before 1 sync + 1 download (was 4).
    MockCuda.reset();
    var ids2a: [112]u32 = undefined;
    var ids2b: [112]u32 = undefined;
    var vals2a: [112]f32 = undefined;
    var vals2b: [112]f32 = undefined;
    const logits2 = [_]T{ fakeTensor(&drv, 0x2000, 7, 1024), fakeTensor(&drv, 0x3000, 7, 1024) };
    try k.topkBatch(&logits2, 16, &.{ &ids2a, &ids2b }, &.{ &vals2a, &vals2b });
    try t.expectEqual(@as(usize, 2), MockCuda.topk_launches);
    try t.expectEqual(@as(usize, 1), MockCuda.syncs);
    try t.expectEqual(@as(usize, 1), MockCuda.downloads);
    try t.expectEqual(@as(u32, (0x200 + 111) % 1024), ids2a[111]);
    try t.expectEqual(@as(u32, (0x300 + 111) % 1024), ids2b[111]);
    try t.expectEqual(@as(f32, @as(f32, @floatFromInt(0x300 + 5)) * 0.25), vals2b[5]);

    // Four streams (448 pairs -> 2 chunks of 224): 4 launches, 2 syncs + 2 downloads (was 8).
    MockCuda.reset();
    var ids4: [4][112]u32 = undefined;
    var vals4: [4][112]f32 = undefined;
    const logits4 = [_]T{ fakeTensor(&drv, 0x1000, 7, 512), fakeTensor(&drv, 0x2000, 7, 512), fakeTensor(&drv, 0x3000, 7, 512), fakeTensor(&drv, 0x4000, 7, 512) };
    try k.topkBatch(&logits4, 16, &.{ &ids4[0], &ids4[1], &ids4[2], &ids4[3] }, &.{ &vals4[0], &vals4[1], &vals4[2], &vals4[3] });
    try t.expectEqual(@as(usize, 4), MockCuda.topk_launches);
    try t.expectEqual(@as(usize, 2), MockCuda.syncs);
    try t.expectEqual(@as(usize, 2), MockCuda.downloads);
    try t.expectEqual(@as(u32, (0x400 + 3) % 512), ids4[3][3]);

    // Fail closed on bad shape before launching any kernel.
    MockCuda.reset();
    try t.expectError(error.DraftOperatorShape, k.topkBatch(&logits2, 16, &.{&ids2a}, &.{ &vals2a, &vals2b }));
    try t.expectError(error.DraftOperatorShape, k.topkBatch(&.{}, 16, &.{}, &.{}));
    try t.expectError(error.DraftOperatorShape, k.topkBatch(&logits2, 0, &.{ &ids2a, &ids2b }, &.{ &vals2a, &vals2b }));
    try t.expectError(error.DraftOperatorShape, k.topkBatch(&logits2, 17, &.{ &ids2a, &ids2b }, &.{ &vals2a, &vals2b }));
    try t.expectEqual(@as(usize, 0), MockCuda.topk_launches);
    try t.expectEqual(@as(usize, 0), MockCuda.downloads);

    // Fail closed on out-of-range id and non-finite value.
    MockCuda.inject_bad_id = 1024;
    try t.expectError(error.DraftLatticeFinite, k.topk(fakeTensor(&drv, 0x1000, 7, 1024), 16, &ids1, &vals1));
    MockCuda.inject_bad_id = null;
    MockCuda.inject_nan = true;
    try t.expectError(error.DraftLatticeFinite, k.topk(fakeTensor(&drv, 0x1000, 7, 1024), 16, &ids1, &vals1));
    MockCuda.inject_nan = false;
    try t.expectEqual(@as(usize, 1), MockCuda.live);
}

test "Qwen4 DFlash2 CUDA attend: coalesces table and lens upload into one write" {
    MockCuda.reset();
    var drv: MockCuda.Driver = .{};
    const ctx: MockCuda.Context = .{ .d = &drv };
    var be: B = .{ .driver = &drv, .stream = .{ .d = &drv }, .context = &ctx };
    var k: K = .{ .a = a, .b = &be, .draft = {}, .topk_module = {}, .rows_module = {}, .conv_fn = 1, .rope_fn = 2, .heads_fn = 3, .topk_fn = 7, .rows_fn = 8, .norms = {}, .attention = .{}, .small = try be.allocate(4096) };
    defer be.release(k.small);
    var scratch = try Scratch.open(&be, 1 << 20, std.math.maxInt(u64));
    defer scratch.close() catch {};
    const kv_buf = try be.allocate(1 << 18);
    defer be.release(kv_buf);
    const q = fakeTensor(&drv, kv_buf.ptr, 8, 2 * 128);
    const y = fakeTensor(&drv, kv_buf.ptr + 65536, 8, 2 * 128);
    try k.attend(.{ .q = q, .k = q, .v = q, .keys = kv_buf, .values = kv_buf, .cap = 32, .begin = 2, .end = 7, .heads = 2, .kv_heads = 2, .dim = 128, .window = 16, .causal = false, .scale = 0.125 }, &scratch, y);
    try t.expectEqual(@as(usize, 1), MockCuda.uploads);
    try t.expectEqual(@as(usize, 1), MockCuda.attn_runs);
    try t.expectEqual(k.small.ptr + 512, MockCuda.last_table_ptr);
    try t.expectEqual(k.small.ptr + 528, MockCuda.last_lens_ptr);
    const got_len = std.mem.bytesToValue(i32, k.small.bytes()[528..532]);
    try t.expectEqual(@as(i32, 5), got_len);
}

test "Qwen4 DFlash2 batched lattices: coalesces hidden readback to one backend read with identical digest" {
    const StubBackend = struct {
        reads: usize = 0,
        pub fn read(self: *@This(), buf: []u8, off: usize, out: []u8) !void {
            self.reads += 1;
            @memcpy(out, buf[off..][0..out.len]);
        }
    };
    const StubTensor = struct {
        buffer: []u8,
        offset: usize,
        rows: usize,
        width: usize,
        pub fn subRows(self: @This(), start: usize, count: usize) !@This() {
            return .{ .buffer = self.buffer, .offset = self.offset + start * self.width * 2, .rows = count, .width = self.width };
        }
    };
    const StubK = struct {
        batch_calls: usize = 0,
        pub fn topkBatch(self: *@This(), list: []const StubTensor, kk: u32, ids_list: []const []u32, vals_list: []const []f32) !void {
            self.batch_calls += 1;
            for (list, ids_list, vals_list, 0..) |l, ids, vals, si| {
                for (0..l.rows * kk) |i| {
                    ids[i] = @intCast((si * 37 + i) % l.width);
                    vals[i] = @as(f32, @floatFromInt(si * 100 + i)) * 0.5;
                }
            }
        }
    };
    const StubOps = struct {
        pub const T = StubTensor;
        a: std.mem.Allocator,
        e: struct { backend: *StubBackend },
        k: *StubK,
        batch_caches: [8]u64 = @splat(0),
        logits: StubTensor,
        hidden: StubTensor,
        digest: u64 = 0,
        pub fn get(self: *@This(), v: op.View) !StubTensor {
            return if (v.handle == 1) self.logits else self.hidden;
        }
        pub fn submit(_: *@This()) !void {}
    };

    const block: u32 = 4;
    const rank: u32 = 4;
    const topk_k: u32 = 2;
    const vocab: u32 = 64;
    var hidden_words: [2 * block * rank]u16 = undefined;
    for (&hidden_words, 0..) |*w, i| w.* = @bitCast(@as(u16, 0x3c00 + @as(u16, @intCast(i))));
    var dummy_logits: [2 * block * vocab]u16 = @splat(0);
    var cfg_d: dcfg.Config = undefined;
    cfg_d.topk = topk_k;
    cfg_d.rank = rank;

    var be_batch: StubBackend = .{};
    var k_batch: StubK = .{};
    var ops_batch: StubOps = .{
        .a = a,
        .e = .{ .backend = &be_batch },
        .k = &k_batch,
        .logits = .{ .buffer = std.mem.sliceAsBytes(&dummy_logits), .offset = 0, .rows = 2 * block, .width = vocab },
        .hidden = .{ .buffer = std.mem.sliceAsBytes(&hidden_words), .offset = 0, .rows = 2 * block, .width = rank },
    };
    const head_v: op.Head = .{ .logits = .{ .handle = 1, .rows = 2 * block, .width = vocab, .stride = vocab, .dtype = .bf16 } };
    const proj_v: op.View = .{ .handle = 2, .rows = 2 * block, .width = rank, .stride = rank, .dtype = .bf16 };
    var out_batch: [2]op.Lattice = undefined;
    try batch_ops.lattices(&ops_batch, false, std.math.maxInt(u64), head_v, proj_v, cfg_d, block, &out_batch);
    defer for (&out_batch) |*l| l.deinit();
    try t.expectEqual(@as(usize, 1), k_batch.batch_calls);
    try t.expectEqual(@as(usize, 1), be_batch.reads);

    // Bit-exact match against two independent single-stream lattice calls.
    var want_digest: u64 = 0;
    for (0..2) |idx| {
        const expected = hidden_words[(idx * block + 1) * rank ..][0 .. (block - 1) * rank];
        for (out_batch[idx].projected, expected) |got, raw_w| {
            try t.expectEqual(@as(f32, @bitCast(@as(u32, raw_w) << 16)), got);
        }
        var h: std.hash.Wyhash = .init(want_digest);
        for ([_][]const u8{ std.mem.sliceAsBytes(out_batch[idx].candidates), std.mem.sliceAsBytes(out_batch[idx].unary), std.mem.sliceAsBytes(expected) }) |bytes| h.update(bytes);
        want_digest = h.final();
    }
    try t.expectEqual(want_digest, ops_batch.digest);
}

test "Qwen4 MTP experts: coalesced readback uses 2 host reads and 0 extra copies instead of 11" {
    var pack = try mtp_fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try mtp_fx.E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: mtp_fx.D = .{};
    var adapter = try mtp_fx.A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try mtp_fx.M.load(a, e, &adapter, 4, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    const lane = &head.lanes[0];
    try lane.state.reset();
    b.reads = 0;
    b.copies = 0;
    try head.pass(lane, .last, &.{5}, 0, false);
    const skip_reads = b.reads;
    const skip_copies = b.copies;
    b.reads = 0;
    b.copies = 0;
    try head.pass(lane, .last, &.{5}, 0, true);
    try t.expectEqual(@as(usize, 2), b.reads - skip_reads);
    try t.expectEqual(@as(usize, 1), b.copies - skip_copies);
}

test "Qwen4 DFlash2 CUDA cuBLASLt: admission charge, invalid-env cleanup, refusal caching, fallback, and uncertain error propagation" {
    const sys_env = @import("sys").env;
    const dk = @import("cuda_dflash2_kernels.zig");
    try t.expectEqual(dk.device_bytes, dk.deviceBytesFor(false));
    try t.expectEqual(dk.device_bytes + dk.lt_workspace_bytes, dk.deviceBytesFor(true));

    const FakeLt = struct {
        pub const Driver = MockCuda.Driver;
        pub const Stream = MockCuda.Stream;
        pub const Context = MockCuda.Context;
        pub const DeviceBuffer = MockCuda.DeviceBuffer;
        pub const Function = MockCuda.Function;
        pub const Args = MockCuda.Args;
        pub const launch = MockCuda.launch;
        pub const Module = struct {
            pub fn load(_: *const Driver, _: []const u8) !@This() {
                return .{};
            }
            pub fn unload(_: *@This()) void {}
            pub fn function(_: @This(), _: [:0]const u8) !Function {
                return 8;
            }
        };
        pub const norms = struct {
            pub const Norms = struct {
                pub fn load(_: *const Driver) !@This() {
                    return .{};
                }
                pub fn unload(_: *@This()) void {}
            };
        };
        pub const block_attention = struct {
            pub const BlockAttention = struct {
                pub fn load(_: *const Driver) !@This() {
                    return .{};
                }
                pub fn unload(_: *@This()) void {}
            };
        };
        var init_calls: usize = 0;
        var run_calls: usize = 0;
        var deinit_calls: usize = 0;
        var init_err: ?anyerror = null;
        var run_err: ?anyerror = null;
        pub const cublaslt = struct {
            pub const Library = struct {
                pub fn open() !@This() {
                    return .{};
                }
                pub fn close(_: *@This()) void {}
            };
            pub const Linear = struct {
                pub fn init(_: *const Library, _: u64, _: u64, _: u64, _: anytype, _: usize) !@This() {
                    init_calls += 1;
                    if (init_err) |e| return e;
                    return .{};
                }
                pub fn deinit(_: *@This()) void {
                    deinit_calls += 1;
                }
                pub fn run(_: *const @This(), _: u64, _: u64, _: u64, _: u64, _: usize, _: anytype) !void {
                    run_calls += 1;
                    if (run_err) |e| return e;
                }
            };
        };
    };

    const KLt = dk.Kernels(FakeLt);
    const BLt = @import("cuda_storage.zig").Backend(FakeLt);
    const SLt = @import("arena.zig").Arena(BLt);
    const Weight = struct {
        weight: BLt.Buffer,
        params: struct { format: enum { bf16 }, n: u32, k: u32 },
    };

    // Invalid env fails before allocating `small` or loading modules.
    MockCuda.reset();
    MockCuda.live = 0;
    try t.expectEqual(@as(c_int, 0), sys_env.setenv("TF_QWEN4_DFLASH_CUBLAS", "maybe", 1));
    defer _ = sys_env.unsetenv("TF_QWEN4_DFLASH_CUBLAS");
    var drv: FakeLt.Driver = .{};
    const ctx: FakeLt.Context = .{ .d = &drv };
    var be: BLt = .{ .driver = &drv, .stream = .{ .d = &drv }, .context = &ctx };
    try t.expectError(error.InvalidEnvironment, KLt.load(a, &be, .{ .draft = "", .topk = "", .rows = "" }));
    try t.expectEqual(@as(usize, 0), MockCuda.live);
    try t.expectEqual(@as(c_int, 0), sys_env.unsetenv("TF_QWEN4_DFLASH_CUBLAS"));

    // Default off does not allocate the 32 MiB workspace.
    var k_off = try KLt.load(a, &be, .{ .draft = "", .topk = "", .rows = "" });
    defer k_off.deinit();
    try t.expect(!k_off.lt_on);
    try t.expectEqual(@as(usize, 1), MockCuda.live);

    // Enabled: exercise init refusal caching, pre-submit fallback + tombstone, and uncertain error propagation.
    try t.expectEqual(@as(c_int, 0), sys_env.setenv("TF_QWEN4_DFLASH_CUBLAS", "1", 1));
    try t.expectEqual(dk.device_bytes + dk.lt_workspace_bytes, dk.deviceBytes());
    var k = try KLt.load(a, &be, .{ .draft = "", .topk = "", .rows = "" });
    defer k.deinit();
    try t.expect(k.lt_on);
    var scratch = try SLt.open(&be, 1 << 20, std.math.maxInt(u64));
    defer scratch.close() catch {};
    const x_buf = try be.allocate(8 * 128 * 2);
    defer be.release(x_buf);
    const w_buf = try be.allocate(64 * 128 * 2);
    defer be.release(w_buf);
    const w: Weight = .{ .weight = w_buf, .params = .{ .format = .bf16, .n = 64, .k = 128 } };
    const x: SLt.Tensor = .{ .buffer = x_buf, .offset = 0, .rows = 8, .width = 128, .kind = .bf16 };

    // 1. Init refusal is cached so repeated calls go straight to staged row-dot.
    MockCuda.reset();
    FakeLt.init_err = error.NoAlgorithm;
    _ = try k.project(w, x, &scratch);
    _ = try k.project(w, x, &scratch);
    try t.expectEqual(@as(usize, 1), FakeLt.init_calls);
    try t.expectEqual(@as(usize, 0), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 2), MockCuda.launches);

    // 2. Runtime pre-submit refusal disables + deinits cached plan, falls back to staged, and stays disabled.
    const w2_buf = try be.allocate(32 * 128 * 2);
    defer be.release(w2_buf);
    const w2: Weight = .{ .weight = w2_buf, .params = .{ .format = .bf16, .n = 32, .k = 128 } };
    MockCuda.reset();
    FakeLt.init_calls = 0;
    FakeLt.run_calls = 0;
    FakeLt.deinit_calls = 0;
    FakeLt.init_err = null;
    FakeLt.run_err = null;
    _ = try k.project(w2, x, &scratch);
    try t.expectEqual(@as(usize, 1), FakeLt.init_calls);
    try t.expectEqual(@as(usize, 1), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 0), MockCuda.launches);
    FakeLt.run_err = error.NoAlgorithm;
    _ = try k.project(w2, x, &scratch);
    try t.expectEqual(@as(usize, 2), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 1), FakeLt.deinit_calls);
    try t.expectEqual(@as(usize, 1), MockCuda.launches);
    _ = try k.project(w2, x, &scratch);
    try t.expectEqual(@as(usize, 1), FakeLt.init_calls);
    try t.expectEqual(@as(usize, 2), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 2), MockCuda.launches);

    // 3. Uncertain CUDA completion error propagates without emitting staged row-dot on top.
    const w3_buf = try be.allocate(16 * 128 * 2);
    defer be.release(w3_buf);
    const w3: Weight = .{ .weight = w3_buf, .params = .{ .format = .bf16, .n = 16, .k = 128 } };
    MockCuda.reset();
    FakeLt.run_err = error.CublasFailed;
    try t.expectError(error.CublasFailed, k.project(w3, x, &scratch));
    try t.expectEqual(@as(usize, 0), MockCuda.launches);

    // 4. Unexpected init failure propagates without becoming a stable refusal tombstone.
    const w4_buf = try be.allocate(8 * 128 * 2);
    defer be.release(w4_buf);
    const w4: Weight = .{ .weight = w4_buf, .params = .{ .format = .bf16, .n = 8, .k = 128 } };
    MockCuda.reset();
    FakeLt.init_calls = 0;
    FakeLt.run_calls = 0;
    FakeLt.init_err = error.CublasFailed;
    FakeLt.run_err = null;
    try t.expectError(error.CublasFailed, k.project(w4, x, &scratch));
    try t.expectEqual(@as(usize, 1), FakeLt.init_calls);
    try t.expectEqual(@as(usize, 0), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 0), MockCuda.launches);
    FakeLt.init_err = null;
    _ = try k.project(w4, x, &scratch);
    try t.expectEqual(@as(usize, 2), FakeLt.init_calls);
    try t.expectEqual(@as(usize, 1), FakeLt.run_calls);
    try t.expectEqual(@as(usize, 0), MockCuda.launches);
}
