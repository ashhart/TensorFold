//! Host regression tests for CUDA ModelOpt NVFP4 wide prefill, last-only state, 128-row slicing, and FACT gating.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const prompt_rows = @import("prompt_rows.zig");
const cuda_gdn = @import("cuda_gdn.zig");
const cuda_ple = @import("cuda_ple.zig");
const cuda_gpu = @import("cuda_gpu.zig");
const cuda_sf = @import("cuda_safetensors_experts.zig");
const quant = @import("quant.zig");
const wo = @import("core").weight_only;

pub const LaunchRec = struct {
    func: usize,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    block_y: u32,
    block_z: u32,
    stream: usize,
    shared: u32,
    projection: ?wo.Params,
    projection_after: ?[2]usize,
    u64_args: [16]u64 = @splat(0),
    u64_count: usize = 0,
    i32_args: [16]c_int = @splat(0),
    i32_count: usize = 0,
};

const CopyRec = struct {
    to_off: usize,
    from_off: usize,
    len: usize,
};

pub const MockC = struct {
    pub const Driver = struct {
        launches: [32]LaunchRec = undefined,
        launch_count: usize = 0,
        fail_launch: ?usize = null,
        copies: [32]CopyRec = undefined,
        copy_count: usize = 0,
        api: Api = .{},
        const Api = struct {
            pub fn cuMemcpyDtoDAsync_v2(_: @This(), dst: u64, src: u64, n: usize, stream_ptr: usize) c_int {
                const d: *Driver = @ptrFromInt(stream_ptr);
                if (d.copy_count < d.copies.len) {
                    d.copies[d.copy_count] = .{ .to_off = @intCast(dst), .from_off = @intCast(src), .len = n };
                }
                d.copy_count += 1;
                return 0;
            }
            pub fn cuMemcpy2DAsync_v2(_: @This(), _: *const abi.Memcpy2D, stream_ptr: usize) c_int {
                const d: *Driver = @ptrFromInt(stream_ptr);
                d.copy_count += 1;
                return 0;
            }
        };
        pub fn check(_: *const @This(), _: c_int, _: []const u8) !void {}
    };
    pub const abi = struct {
        pub const Memcpy2D = struct { src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, height: usize };
    };
    pub const Context = struct {
        d: *const Driver,
        pub fn makeCurrent(_: *const @This()) !void {}
        pub fn healthy(_: *const @This()) bool {
            return true;
        }
    };
    pub const Stream = struct {
        d: *const Driver,
        handle: usize = 1,
        pub fn synchronize(_: @This()) !void {}
    };
    pub const Event = struct {
        pub fn init(_: *const Driver, _: bool) !@This() {
            return .{};
        }
        pub fn deinit(_: *@This()) void {}
        pub fn record(_: *@This(), _: Stream) !void {}
        pub fn synchronize(_: *@This()) !void {}
        pub fn elapsedMs(_: @This(), _: @This()) !f32 {
            return 0;
        }
    };
    pub const DeviceBuffer = struct {
        d: *const Driver,
        ptr: u64,
        len: usize,
        borrowed: bool = false,
        pub fn at(b: @This(), offset: usize) !u64 {
            if (offset > b.len) return error.OutOfBounds;
            return b.ptr + offset;
        }
        pub fn free(_: *@This()) void {}
    };
    pub const HostBuffer = struct {
        bytes: []u8,
        pub fn free(_: *@This()) void {}
        pub fn device(_: @This()) !u64 {
            return 0;
        }
    };
    pub const Function = struct {
        d: *const Driver,
        id: usize,
        pub fn attribute(_: @This(), _: anytype) !c_int {
            return 1024;
        }
    };
    pub const Module = struct {
        d: *const Driver,
        pub fn load(d: *const Driver, _: []const u8) !@This() {
            return .{ .d = d };
        }
        pub fn function(m: @This(), name: [:0]const u8) !Function {
            var h: usize = 0;
            for (name) |ch| h = h *% 31 +% ch;
            return .{ .d = m.d, .id = h };
        }
        pub fn unload(_: *@This()) void {}
    };
    pub const Config = struct {
        grid: struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 },
        block: struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 },
        shared: u32 = 0,
    };
    pub const Args = struct {
        u64s: [16]u64 = @splat(0),
        nu: usize = 0,
        i32s: [16]c_int = @splat(0),
        ni: usize = 0,
        projection: ?wo.Params = null,
        projection_after: ?[2]usize = null,
        pub fn add(s: *@This(), v: anytype) void {
            const T = @TypeOf(v);
            if (T == u64) {
                if (s.nu < s.u64s.len) {
                    s.u64s[s.nu] = v;
                    s.nu += 1;
                }
            } else if (T == c_longlong) {
                if (s.nu < s.u64s.len) {
                    s.u64s[s.nu] = @bitCast(v);
                    s.nu += 1;
                }
            } else if (T == c_int) {
                if (s.ni < s.i32s.len) {
                    s.i32s[s.ni] = v;
                    s.ni += 1;
                }
            } else if (T == wo.Params) {
                s.projection = v;
                s.projection_after = .{ s.nu, s.ni };
            }
        }
    };
    pub const launch = struct {
        pub fn launch(f: Function, c: Config, s: Stream, args: *Args) !void {
            const d: *Driver = @constCast(s.d);
            d.launches[d.launch_count] = .{
                .func = f.id,
                .grid_x = c.grid.x,
                .grid_y = c.grid.y,
                .grid_z = c.grid.z,
                .block_x = c.block.x,
                .block_y = c.block.y,
                .block_z = c.block.z,
                .stream = s.handle,
                .shared = c.shared,
                .projection = args.projection,
                .projection_after = args.projection_after,
                .u64_args = args.u64s,
                .u64_count = args.nu,
                .i32_args = args.i32s,
                .i32_count = args.ni,
            };
            d.launch_count += 1;
            if (d.fail_launch == d.launch_count - 1) return error.MockProjectionLaunch;
        }
    };
};

pub fn qwen4MoeConfig(c: *cfg.Config) void {
    c.layers = 40;
    c.hidden = 2048;
    c.streams = 4;
    c.lowrank = 256;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_dim = 128;
    c.index_ratio = 4;
    c.index_budget = 2048;
    c.rotary = 64;
    c.key_heads = 16;
    c.value_heads = 32;
    c.key_dim = 128;
    c.value_dim = 128;
    c.conv = 4;
    c.vocab = 248320;
    c.context = 131072;
    c.ple_count = 1;
    c.ple = @splat(false);
    c.ple[1] = true;
    c.ple_dim = 2048;
    c.ple_conv = 4;
    c.ngram = 3;
    c.ngram_parts = 128;
    c.quant.mode = .modelopt;
    for (0..c.layers) |i| c.kinds[i] = if (i % 4 == 3) .indexed_attention else .linear_attention;
}

test "Qwen4 CUDA wide prefill: ModelOpt NVFP4 candidate gating and 32 GiB admission ladder" {
    const Mode = @TypeOf((quant.Config{}).mode);
    try t.expect(prompt_rows.cudaWidePrefill(256, Mode.modelopt, false));
    try t.expect(!prompt_rows.cudaWidePrefill(0, Mode.modelopt, false));
    try t.expect(!prompt_rows.cudaWidePrefill(256, Mode.modelopt, true));
    try t.expect(!prompt_rows.cudaWidePrefill(256, Mode.exl3, false));
    try t.expect(!prompt_rows.cudaWidePrefill(256, Mode.bf16, false));
    try t.expect(!prompt_rows.cudaWidePrefill(256, Mode.fp8_block, false));
    const ladder = prompt_rows.cuda_wide_windows;
    try t.expectEqual(@as(usize, 0), ladder[ladder.len - 1]);
    for (1..ladder.len) |i| try t.expect(ladder[i - 1] > ladder[i]);

    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    qwen4MoeConfig(&c);
    const exp_bytes = try cuda_sf.deviceBytes(.nvfp4, &c, 2048, 1024);
    const weights = exp_bytes + (5500 << 20);
    const baseline = try admission.Plan.make(&c, .cuda, weights, .{
        .capacity = 36864,
        .window = admission.serving_window,
        .prefill_window = 0,
        .streams = 4,
        .budget = std.math.maxInt(u64),
    }, &p);
    const plan_128 = try admission.Plan.make(&c, .cuda, weights, .{
        .capacity = 36864,
        .window = admission.serving_window,
        .prefill_window = 128,
        .streams = 4,
        .budget = std.math.maxInt(u64),
    }, &p);
    const plan_256 = try admission.Plan.make(&c, .cuda, weights, .{
        .capacity = 36864,
        .window = admission.serving_window,
        .prefill_window = 256,
        .streams = 4,
        .budget = std.math.maxInt(u64),
    }, &p);
    try t.expect(plan_128.device > baseline.device);
    try t.expect(plan_256.device > plan_128.device);

    const Cases = struct {
        fn pick(cfg_ptr: *const cfg.Config, w: u64, budget: u64, prob: *cfg.Problem) !struct { pw: usize, rows: usize } {
            for (prompt_rows.cuda_wide_windows) |pw| {
                const plan = admission.Plan.make(cfg_ptr, .cuda, w, .{
                    .capacity = 36864,
                    .window = admission.serving_window,
                    .prefill_window = pw,
                    .streams = 4,
                    .budget = budget,
                }, prob) catch |err| {
                    if (err == error.Qwen4PathDoesNotFit) continue;
                    return err;
                };
                return .{ .pw = pw, .rows = plan.rows };
            }
            return error.Qwen4PathDoesNotFit;
        }
    };
    // Bounded head scratch admits 2048 rows with 1 GiB above the four-stream baseline.
    const headroom = try Cases.pick(&c, weights, baseline.device + (1 << 30), &p);
    try t.expectEqual(@as(usize, 2048), headroom.pw);
    try t.expectEqual(@as(usize, 2048), headroom.rows);
    try t.expectEqual(@as(usize, 2048), (try Cases.pick(&c, weights, baseline.device + (@as(u64, 4) << 30), &p)).pw);
    // One byte below each larger threshold steps down without reducing the four serving streams.
    try t.expectEqual(@as(usize, 128), (try Cases.pick(&c, weights, plan_256.device - 1, &p)).pw);
    try t.expectEqual(@as(usize, 128), (try Cases.pick(&c, weights, plan_128.device, &p)).pw);
    try t.expectEqual(@as(usize, 64), (try Cases.pick(&c, weights, plan_128.device - 1, &p)).pw);
    const floor = try Cases.pick(&c, weights, baseline.device, &p);
    try t.expectEqual(@as(usize, 64), floor.pw);
    try t.expectEqual(@as(usize, 64), floor.rows);
    // All smaller windows need the same 64-row verification batch, so one byte below its floor refuses.
    try t.expectError(error.Qwen4PathDoesNotFit, Cases.pick(&c, weights, baseline.device - 1, &p));
}

test "Qwen4 CUDA wide prefill: GDN last_only uses stride 0 and matches final conv tail byte-for-byte" {
    var drv: MockC.Driver = .{};
    const stream: MockC.Stream = .{ .d = &drv };
    var kernels = try cuda_gdn.Kernels(MockC).load(&drv, &.{});
    const p: cuda_gdn.Params = .{ .rows = 512, .keys = 1, .values = 2, .eps = 1e-6, .row_stride = 0 };
    const s = try cuda_gdn.sizes(p);
    const needs = [_]usize{ s.projection, s.conv_state, s.conv_weight, s.state, s.scalar, s.scalar, s.norm, s.output, s.sums, s.state };
    var ranges: [10]wo.Range = undefined;
    for (&ranges, needs, 0..) |*r, n, i| r.* = .{ .address = 0x10000000 * (i + 1), .len = n };

    try t.expectError(error.Qwen4GdnBuffer, cuda_gdn.validateMode(p, ranges, false));
    try cuda_gdn.validateMode(p, ranges, true);
    try kernels.encodeLastOnly(stream, p, ranges, true);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    const rec = drv.launches[0];
    try t.expectEqual(@as(u32, 2), rec.grid_x);
    try t.expectEqual(@as(u32, 1024), rec.block_x);
    try t.expectEqual(@as(u64, 0), rec.u64_args[rec.u64_count - 1]);

    // Compare saveConvMode(last_only = true) against saveConv's final row across short and wide passes.
    const CopyBackend = struct {
        calls: usize = 0,
        pub fn copy(b: *@This(), dst: []u8, d: usize, src: []u8, src_off: usize, n: usize) !void {
            b.calls += 1;
            @memcpy(dst[d..][0..n], src[src_off..][0..n]);
        }
    };
    const View = struct { buffer: []u8, offset: usize = 0, len: usize };
    var prng = std.Random.DefaultPrng.init(0x8040);
    for ([_]usize{ 1, 2, 3, 16, 130, 512 }) |rows| {
        const rp: cuda_gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6, .row_stride = 131088 };
        const z = try cuda_gdn.sizes(rp);
        const proj = try a.alloc(u8, z.projection);
        defer a.free(proj);
        const prior = try a.alloc(u8, z.conv_state);
        defer a.free(prior);
        const full_dst = try a.alloc(u8, try cuda_gdn.extent(rp, z.conv_state));
        defer a.free(full_dst);
        const last_dst = try a.alloc(u8, z.conv_state);
        defer a.free(last_dst);
        prng.random().bytes(proj);
        prng.random().bytes(prior);
        var b_full: CopyBackend = .{};
        try cuda_gdn.saveConvMode(&b_full, rp, View{ .buffer = full_dst, .len = full_dst.len }, View{ .buffer = proj, .len = proj.len }, View{ .buffer = prior, .len = prior.len }, false);
        var b_last: CopyBackend = .{};
        try cuda_gdn.saveConvMode(&b_last, rp, View{ .buffer = last_dst, .len = last_dst.len }, View{ .buffer = proj, .len = proj.len }, View{ .buffer = prior, .len = prior.len }, true);
        try t.expectEqual(@as(usize, 3), b_last.calls);
        try t.expectEqualSlices(u8, full_dst[(rows - 1) * rp.row_stride ..][0..z.conv_state], last_dst);
    }
}

test "Qwen4 CUDA wide prefill: PLE last_only admits past 128 rows and copies only the final tail" {
    var p_err: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p_err);
    defer c.deinit();
    qwen4MoeConfig(&c);
    var drv: MockC.Driver = .{};
    const stream: MockC.Stream = .{ .d = &drv };
    const kernels = try cuda_ple.Kernels(MockC).load(&drv, &.{}, &c);

    const PleBackend = struct {
        stream: MockC.Stream,
        copies: [16]CopyRec = undefined,
        copy_count: usize = 0,
        pub fn copy(b: *@This(), _: MockC.DeviceBuffer, to_off: usize, _: MockC.DeviceBuffer, from_off: usize, len: usize) !void {
            b.copies[b.copy_count] = .{ .to_off = to_off, .from_off = from_off, .len = len };
            b.copy_count += 1;
        }
    };

    const wide = c.wide();
    const tail_rows = (c.ple_conv - 1) * c.ngram;
    const tail = tail_rows * wide * 2;
    const rows: usize = 260;
    const needs = [_]usize{ rows * (wide + c.hidden) * 2, rows * wide * 2, wide * 4, wide * 4, wide * 4, rows * wide * 2, rows * wide * 2, rows * c.streams * 4, wide * c.ple_conv * 4, tail, tail + rows * wide * 2, tail };
    var bufs: [12]MockC.DeviceBuffer = undefined;
    var views: [12]cuda_ple.Kernels(MockC).View = undefined;
    for (&bufs, &views, needs, 0..) |*buf, *v, n, i| {
        buf.* = .{ .d = &drv, .ptr = 0x10000000 * (i + 1), .len = n };
        v.* = .{ .buffer = buf, .offset = 0, .len = n };
    }
    var be: PleBackend = .{ .stream = stream };
    try t.expectError(error.Qwen4PleGeometry, kernels.encodeLastOnly(&be, 129, views, 0, false));
    try kernels.encodeLastOnly(&be, rows, views, 0, true);
    try t.expectEqual(@as(usize, 2), drv.launch_count);
    try t.expectEqual(@as(u32, rows), drv.launches[0].grid_x);
    try t.expectEqual(@as(u32, rows), drv.launches[1].grid_x);
    try t.expectEqual(@as(usize, 3), be.copy_count);
    try t.expectEqual(CopyRec{ .to_off = 0, .from_off = rows * wide * 2, .len = tail }, be.copies[2]);
}

test "Qwen4 CUDA wide prefill: GPU slices HC/pointwise ops past 128 rows and launches fn_copy_cols" {
    const Gpu = cuda_gpu.Gpu(MockC);
    const Tensor = @import("arena.zig").Arena(Gpu.Storage).Tensor;
    var p_err: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p_err);
    defer c.deinit();
    qwen4MoeConfig(&c);
    c.hidden = 256;
    c.streams = 4;

    var drv: MockC.Driver = .{};
    const ctx: MockC.Context = .{ .d = &drv };
    var storage: Gpu.Storage = .{ .driver = &drv, .context = &ctx, .stream = .{ .d = &drv, .handle = @intFromPtr(&drv) } };
    var g: Gpu = .{
        .backend = &storage,
        .c = &c,
        .rounding = .hf,
        .hc = try @import("cuda_hc.zig").Kernels(MockC).load(&drv, &.{}, .{ .hidden = c.hidden, .streams = c.streams }),
        .activation = try @import("core").hc_activation_cuda_adapter(@import("core").hc_activation, MockC).Kernels.load(&drv, &.{}, false),
        .pointwise = try @import("core").hc_pointwise_cuda_adapter(@import("core").hc_pointwise, MockC).Kernels.load(&drv, &.{}, false),
        .copy_cols = .{ .d = &drv, .id = 0x5555 },
    };

    const rows: usize = 260;
    const wide = c.wide();
    const x: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x10000000, .len = rows * wide * 2 }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const sums: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x20000000, .len = rows * (wide / 32) * 4 }, .offset = 0, .rows = rows, .width = wide / 256, .kind = .f32 };
    const y: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x30000000, .len = rows * wide * 2 }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const up: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x40000000, .len = rows * wide * 2 }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const mix_sums: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x20000000, .len = rows * (c.hidden / 32) * 4 }, .offset = 0, .rows = rows, .width = c.hidden / 32, .kind = .f32 };
    const mixed: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x50000000, .len = rows * c.hidden * 2 }, .offset = 0, .rows = rows, .width = c.hidden, .kind = .bf16 };
    const inj: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x60000000, .len = rows * c.streams * 2 }, .offset = 0, .rows = rows, .width = c.streams, .kind = .bf16 };
    const norm_w = @import("model.zig").Model(Gpu.Storage).Norm{ .buffer = .{ .d = &drv, .ptr = 0x70000000, .len = wide * 4 }, .centered = false, .prepared = true };

    try g.hcNorm(norm_w, x, sums, y, 1e-6);
    try t.expectEqual(@as(usize, 6), drv.launch_count);
    try t.expectEqual(@as(u32, 128), drv.launches[0].grid_x);
    try t.expectEqual(@as(u32, 128), drv.launches[2].grid_x);
    try t.expectEqual(@as(u32, 4), drv.launches[4].grid_x);
    try t.expectEqual(@as(u64, 0x10000000 + 256 * wide * 2), drv.launches[4].u64_args[0]);

    // Wide rows > 128 take single-launch HcOpt paths when trace is off and preconditions hold.
    drv.launch_count = 0;
    try g.hcActivation(x, y, c.streams, false);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(u32, @intCast((rows * wide + 255) / 256)), drv.launches[0].grid_x);
    try t.expectEqual(@as(c_int, @intCast(rows)), drv.launches[0].i32_args[0]);

    drv.launch_count = 0;
    try g.hcMix(up, x, mixed, mix_sums);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(u32, @intCast(rows)), drv.launches[0].grid_x);

    drv.launch_count = 0;
    try g.writeback(x, mixed, inj, y);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(c_int, @intCast(rows)), drv.launches[0].i32_args[0]);

    // Vectorized pointwise launches when hc_pw_vec is loaded and pointers are 16-byte aligned; unaligned falls back.
    g.hc_opt.hc_pw_vec = .{ .d = &drv, .id = 0x6666 };
    drv.launch_count = 0;
    try g.writeback(x, mixed, inj, y);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(usize, 0x6666), drv.launches[0].func);
    try t.expectEqual(@as(u32, @intCast(((c.hidden >> 3) + 255) / 256)), drv.launches[0].grid_x);
    try t.expectEqual(@as(u32, @intCast(rows * c.streams)), drv.launches[0].grid_y);
    var x_unaligned = x;
    x_unaligned.buffer.ptr += 2;
    drv.launch_count = 0;
    try g.writeback(x_unaligned, mixed, inj, y);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expect(drv.launches[0].func != 0x6666);

    // Wide SwiGLU takes 1 launch when dense_bound is true and falls back to 128-row slicing when false.
    g.hc.?.dense_bound = true;
    drv.launch_count = 0;
    try g.swiglu(x, up, y);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(u32, @intCast(rows)), drv.launches[0].grid_x);
    g.hc.?.dense_bound = false;
    drv.launch_count = 0;
    try g.swiglu(x, up, y);
    try t.expectEqual(@as(usize, 3), drv.launch_count);
    try t.expectEqual(@as(u32, 4), drv.launches[2].grid_x);

    // rows <= 128 stays on the standard 128-row path rather than HcOpt wide vectorized launch.
    drv.launch_count = 0;
    try g.writeback(try x.subRows(0, 128), try mixed.subRows(0, 128), try inj.subRows(0, 128), try y.subRows(0, 128));
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expect(drv.launches[0].func != 0x6666);

    // Enabling node trace forces all four wide HC/pointwise ops back to 128-row slicing.
    const trace_sink: @import("node_trace.zig").Sink(Gpu.Storage) = undefined;
    g.trace = trace_sink;
    g.hc.?.dense_bound = true;
    drv.launch_count = 0;
    try g.hcActivation(x, y, c.streams, false);
    try t.expectEqual(@as(usize, 3), drv.launch_count);
    try t.expectEqual(@as(c_int, 128), drv.launches[0].i32_args[0]);
    try t.expectEqual(@as(c_int, 4), drv.launches[2].i32_args[0]);
    drv.launch_count = 0;
    try g.hcMix(up, x, mixed, mix_sums);
    try t.expectEqual(@as(usize, 3), drv.launch_count);
    try t.expectEqual(@as(u32, 4), drv.launches[2].grid_x);
    drv.launch_count = 0;
    try g.writeback(x, mixed, inj, y);
    try t.expectEqual(@as(usize, 3), drv.launch_count);
    try t.expectEqual(@as(c_int, 4), drv.launches[2].i32_args[0]);
    drv.launch_count = 0;
    try g.swiglu(x, up, y);
    try t.expectEqual(@as(usize, 3), drv.launch_count);
    try t.expectEqual(@as(u32, 4), drv.launches[2].grid_x);
    g.trace = null;
    g.hc_opt.hc_pw_vec = null;

    drv.launch_count = 0;
    const packed_out: Tensor = .{ .buffer = .{ .d = &drv, .ptr = 0x80000000, .len = rows * 512 * 2 }, .offset = 0, .rows = rows, .width = 512, .kind = .bf16 };
    try g.copyCols(packed_out, 128, mixed);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    try t.expectEqual(@as(usize, 0x5555), drv.launches[0].func);
    try t.expectEqual(@as(u32, 1), drv.launches[0].grid_x);
    try t.expectEqual(@as(u32, rows), drv.launches[0].grid_y);
    try t.expectEqual(@as(u64, 0x50000000), drv.launches[0].u64_args[0]);
    try t.expectEqual(@as(u64, 256), drv.launches[0].u64_args[1]);
    try t.expectEqual(@as(u64, 0x80000000 + 128 * 2), drv.launches[0].u64_args[2]);
    try t.expectEqual(@as(u64, 512), drv.launches[0].u64_args[3]);
    try t.expectEqual(@as(c_int, 256), drv.launches[0].i32_args[0]);

    // copyPacked must validate rows, column bounds, kind, and spans before using copyCols.
    drv.launch_count = 0;
    drv.copy_count = 0;
    try g.copyPacked(packed_out, 128, mixed);
    try t.expectEqual(@as(usize, 1), drv.launch_count);
    drv.launch_count = 0;
    try t.expectError(error.Qwen4ProjectionShape, g.copyPacked(try packed_out.subRows(0, 3), 128, mixed));
    try t.expectError(error.Qwen4ProjectionShape, g.copyPacked(packed_out, 257, mixed));
    var f32_in = mixed;
    f32_in.kind = .f32;
    try t.expectError(error.Qwen4ProjectionShape, g.copyPacked(packed_out, 128, f32_in));
    var short_in = mixed;
    short_in.buffer.len -= 2;
    try t.expectError(error.Qwen4StateRange, g.copyPacked(packed_out, 128, short_in));
    var short_out = packed_out;
    short_out.buffer.len -= 2;
    try t.expectError(error.Qwen4StateRange, g.copyPacked(short_out, 128, mixed));
    try t.expectEqual(@as(usize, 0), drv.launch_count);
    try t.expectEqual(@as(usize, 0), drv.copy_count);

    g.copy_cols = null;
    drv.launch_count = 0;
    drv.copy_count = 0;
    const small_in = try mixed.subRows(0, 3);
    const small_out = try packed_out.subRows(0, 3);
    try g.copyCols(small_out, 128, small_in);
    try t.expectEqual(@as(usize, 0), drv.launch_count);
    try t.expectEqual(@as(usize, 3), drv.copy_count);
    try t.expectEqual(CopyRec{ .to_off = 0x80000000 + (2 * 512 + 128) * 2, .from_off = 0x50000000 + 2 * 256 * 2, .len = 256 * 2 }, drv.copies[2]);
}

test "Qwen4 CUDA wide prefill: NVFP4 FACT gate-up gating and wide router plan bounds" {
    try t.expect(!cuda_sf.useFactUp(true, false, 16));
    try t.expect(!cuda_sf.useFactUp(true, false, 128));
    try t.expect(!cuda_sf.useFactUp(true, false, 512));
    try t.expect(!cuda_sf.useFactUp(true, true, 16));
    try t.expect(!cuda_sf.useFactUp(true, true, 64));
    try t.expect(cuda_sf.useFactUp(true, true, 128));
    try t.expect(cuda_sf.useFactUp(true, true, 2048));
    try t.expect(!cuda_sf.useFactUp(false, true, 512));

    for ([_]usize{ 128, 256, 512, 1024, 2048 }) |rows| {
        const pl = try cuda_sf.planLayout(rows, 256, 1024);
        const pairs = rows * 8;
        try t.expectEqual(pairs > 1024, pl.wide);
        const items16 = @min(pairs, 256) + pairs / cuda_sf.tile;
        const items64 = @min(pairs, 256) + pairs / cuda_sf.prompt_tile;
        try t.expect(items64 <= items16);
        try t.expect(pl.counts - pl.items >= items16 * 12);
    }
}

test {
    _ = @import("cuda_gdn_qkv_dispatch_test.zig");
}
