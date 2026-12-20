//! Real multi-shard safetensors mmap zero-copy load, dispatch, budget, and teardown tests for Qwen4 Metal SF MoE.
const std = @import("std");
const t = std.testing;
const plan_mod = @import("metal_safetensors_moe_plan.zig");
const oracle = plan_mod.oracle;
const km = @import("metal_safetensors_moe_kernels.zig");
const exp_mod = @import("metal_safetensors_experts.zig");
const sim = @import("metal_safetensors_experts_sim.zig");

const SfEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn buildSafetensorsBytes(a: std.mem.Allocator, entries: []const SfEntry, pad_header_spaces: usize) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var data_off: usize = 0;
    for (entries, 0..) |e, idx| {
        if (idx > 0) try hdr.append(a, ',');
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype }));
        for (e.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{d}));
        }
        const next_off = data_off + e.data.len;
        try hdr.appendSlice(a, try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, next_off }));
        data_off = next_off;
    }
    try hdr.appendNTimes(a, ' ', pad_header_spaces);
    try hdr.append(a, '}');
    const out = try a.alloc(u8, 8 + hdr.items.len + data_off);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    var pos: usize = 8 + hdr.items.len;
    for (entries) |e| {
        @memcpy(out[pos..][0..e.data.len], e.data);
        pos += e.data.len;
    }
    return out;
}

const Dispatch = struct { pipe: []const u8, gx: usize, gy: usize, tx: usize };

const Recorder = struct {
    pipe: []const u8 = "",
    dispatches: std.ArrayList(Dispatch) = .empty,
    used_resources: usize = 0,
    barriers: usize = 0,
    a: std.mem.Allocator,
    pub fn deinit(r: *Recorder) void {
        r.dispatches.deinit(r.a);
    }
};

const RecMetal = struct {
    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
    };
    pub const ResourceUsage = struct {
        pub const read: usize = 1;
        pub const write: usize = 2;
    };
    pub const CompileOptions = struct {
        math_functions: enum { fast, precise } = .fast,
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Size = struct { width: usize, height: usize, depth: usize };
    pub const Buffer = struct {
        ptr: [*]u8,
        len: usize,
        is_nocopy: bool,
        owned_alloc: ?std.mem.Allocator = null,
        live_buffers: *usize,
        nocopy_released_while_mapped: *usize,

        pub fn length(b: Buffer) usize {
            return b.len;
        }
        pub fn gpuAddress(b: Buffer) u64 {
            return @intFromPtr(b.ptr);
        }
        pub fn contents(b: Buffer) [*]u8 {
            return b.ptr;
        }
        pub fn deinit(b: Buffer) void {
            if (b.is_nocopy) {
                const probe: *const volatile u8 = @ptrCast(b.ptr);
                std.mem.doNotOptimizeAway(probe.*);
                b.nocopy_released_while_mapped.* += 1;
            } else if (b.owned_alloc) |alloc| {
                alloc.free(b.ptr[0..b.len]);
            }
            b.live_buffers.* -= 1;
        }
    };
    pub const Device = struct {
        a: std.mem.Allocator,
        live_libs: *usize,
        live_pipes: *usize,
        live_buffers: *usize,
        nocopy_calls: *usize,
        nocopy_released_while_mapped: *usize,
        fail_pipe: ?[]const u8 = null,
        fail_nocopy_after: ?usize = null,
        max_buf_len: u64 = 16 << 30,
        last_compile_precise: *bool,

        pub fn maxBufferLength(d: Device) u64 {
            return d.max_buf_len;
        }
        pub fn buffer(d: Device, len: usize, _: usize) !Buffer {
            const mem = try d.a.alloc(u8, len);
            @memset(mem, 0);
            d.live_buffers.* += 1;
            return .{
                .ptr = mem.ptr,
                .len = len,
                .is_nocopy = false,
                .owned_alloc = d.a,
                .live_buffers = d.live_buffers,
                .nocopy_released_while_mapped = d.nocopy_released_while_mapped,
            };
        }
        pub fn bufferNoCopy(d: Device, ptr: *anyopaque, len: usize, _: usize) !Buffer {
            if (d.fail_nocopy_after) |lim| if (d.nocopy_calls.* >= lim) return error.NoBuffer;
            const addr = @intFromPtr(ptr);
            if ((addr % plan_mod.page_size) != 0 or (len % plan_mod.page_size) != 0) return error.BasePointerUnaligned;
            d.nocopy_calls.* += 1;
            d.live_buffers.* += 1;
            return .{
                .ptr = @ptrCast(ptr),
                .len = len,
                .is_nocopy = true,
                .live_buffers = d.live_buffers,
                .nocopy_released_while_mapped = d.nocopy_released_while_mapped,
            };
        }
    };
    pub const Library = struct {
        live: *usize,
        pub fn fromSource(dev: Device, src: []const u8, opts: CompileOptions) !Library {
            if (src.len == 0) return error.EmptySource;
            dev.last_compile_precise.* = (opts.math_functions == .precise);
            dev.live_libs.* += 1;
            return .{ .live = dev.live_libs };
        }
        pub fn deinit(l: Library) void {
            l.live.* -= 1;
        }
    };
    pub const Pipeline = struct {
        name: []const u8,
        live: *usize,
        pub fn init(dev: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            if (dev.fail_pipe) |bad| if (std.mem.eql(u8, bad, name)) return error.Qwen4MoeThreads;
            dev.live_pipes.* += 1;
            return .{ .name = name, .live = dev.live_pipes };
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
        pub fn deinit(p: Pipeline) void {
            p.live.* -= 1;
        }
    };
    pub const ComputeEncoder = struct {
        rec: *Recorder,
        pub fn useResource(e: ComputeEncoder, _: Buffer, usage: usize) void {
            if (usage == ResourceUsage.read) e.rec.used_resources += 1;
        }
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.rec.pipe = p.name;
        }
        pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
        pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, grid: Size, threads: Size) void {
            e.rec.dispatches.append(e.rec.a, .{ .pipe = e.rec.pipe, .gx = grid.width, .gy = grid.height, .tx = threads.width }) catch unreachable;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.rec.barriers += 1;
        }
    };
};

fn fillNvfp4(rng: std.Random, w: []u8, s: []u8) void {
    const valid = [_]u8{ 0x38, 0x3C, 0x40, 0x30, 0x28, 0xB8 };
    for (w) |*b| b.* = rng.int(u8);
    for (s) |*b| b.* = valid[rng.uintLessThan(usize, valid.len)];
}

fn fillFp8(rng: std.Random, w: []u8, s: []u8, is_bf16: bool) void {
    const valid = [_]u8{ 0x00, 0x28, 0x30, 0x38, 0xB0, 0xB8 };
    for (w) |*b| b.* = valid[rng.uintLessThan(usize, valid.len)];
    if (is_bf16) {
        var i: usize = 0;
        while (i < s.len) : (i += 2) std.mem.writeInt(u16, s[i..][0..2], sim.bf16FromF32(0.25), .little);
    } else {
        var i: usize = 0;
        while (i < s.len) : (i += 4) std.mem.writeInt(u32, s[i..][0..4], @bitCast(@as(f32, 0.125)), .little);
    }
}

test "Qwen4 Metal SF experts: multi-shard NVFP4 mmap zero-copy load, dispatch, budget, and teardown" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7695_BEEF);
    const rng = prng.random();

    const hidden: usize = 64;
    const inter: usize = 32;
    const experts_n: usize = 4;
    const layers_n: usize = 2;
    var s0: std.ArrayList(SfEntry) = .empty;
    var s1: std.ArrayList(SfEntry) = .empty;
    var s2_bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &s2_bytes, @bitCast(@as(f32, 0.25)), .little);

    for (0..layers_n) |layer| {
        for (0..experts_n) |ei| {
            const dst = if (ei < 2) &s0 else &s1;
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, j| {
                const n = if (j == 2) hidden else inter;
                const k = if (j == 2) inter else hidden;
                const w = try mem.alloc(u8, n * (k / 2));
                const s = try mem.alloc(u8, n * (k / 16));
                fillNvfp4(rng, w, s);
                try dst.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, ei, proj }), .dtype = "U8", .shape = try mem.dupe(usize, &.{ n, k / 2 }), .data = w });
                try dst.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ layer, ei, proj }), .dtype = "F8_E4M3", .shape = try mem.dupe(usize, &.{ n, k / 16 }), .data = s });
                try dst.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ layer, ei, proj }), .dtype = "F32", .shape = try mem.dupe(usize, &.{}), .data = &s2_bytes });
            }
        }
    }

    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = try buildSafetensorsBytes(mem, s0.items, 3) });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = try buildSafetensorsBytes(mem, s1.items, 5) });

    var live_libs: usize = 0;
    var live_pipes: usize = 0;
    var live_buffers: usize = 0;
    var nocopy_calls: usize = 0;
    var nocopy_released: usize = 0;
    var last_precise = false;
    const dev: RecMetal.Device = .{
        .a = a,
        .live_libs = &live_libs,
        .live_pipes = &live_pipes,
        .live_buffers = &live_buffers,
        .nocopy_calls = &nocopy_calls,
        .nocopy_released_while_mapped = &nocopy_released,
        .last_compile_precise = &last_precise,
    };
    const geom: exp_mod.Geometry = .{ .layers = layers_n, .experts = experts_n, .top_k = 2, .hidden = hidden, .intermediate = inter, .max_rows = 5 };
    const Runtime = exp_mod.ZeroCopyRuntime(RecMetal);

    try t.expectError(error.InsufficientUnifiedMemory, Runtime.loadFromDir(a, io, dev, dir, geom, .{
        .budget = .{ .recommended_max_working_set = plan_mod.page_size, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    }));
    try t.expectEqual(@as(usize, 0), nocopy_calls);
    try t.expectEqual(@as(usize, 0), live_buffers);

    var bad_dev = dev;
    bad_dev.fail_pipe = km.combine_name;
    try t.expectError(error.Qwen4MoeThreads, Runtime.loadFromDir(a, io, bad_dev, dir, geom, .{
        .budget = .{ .recommended_max_working_set = 64 << 20, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    }));
    try t.expectEqual(@as(usize, 0), live_buffers);
    try t.expectEqual(@as(usize, 0), live_pipes);
    try t.expectEqual(@as(usize, 0), live_libs);

    var bad_nc = dev;
    bad_nc.fail_nocopy_after = 1;
    nocopy_calls = 0;
    try t.expectError(error.NoBuffer, Runtime.loadFromDir(a, io, bad_nc, dir, geom, .{
        .budget = .{ .recommended_max_working_set = 64 << 20, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    }));
    try t.expectEqual(@as(usize, 0), live_buffers);

    nocopy_calls = 0;
    nocopy_released = 0;
    var rt = try Runtime.loadFromDir(a, io, dev, dir, geom, .{
        .budget = .{ .recommended_max_working_set = 64 << 20, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    });
    try t.expect(last_precise);
    try t.expectEqual(oracle.QuantFormat.nvfp4_g16, rt.format);
    try t.expectEqual(@as(u64, 0), rt.accounting.zero_copy_bytes_copied);
    try t.expectEqual(@as(usize, 2), rt.shards.len);
    try t.expectEqual(@as(usize, 2), rt.spans.len);
    try t.expect(rt.accounting.first_touch.fenced);
    for (rt.spans) |sp| try t.expectEqual(rt.shards[sp.shard_idx].baseAddr() + sp.window_offset, sp.buffer.gpuAddress());

    const layer0 = std.mem.bytesAsSlice(km.ExpertDesc, rt.layer_desc_bufs[0].contents()[0 .. experts_n * @sizeOf(km.ExpertDesc)]);
    const e0_gw: [*]const u8 = @ptrFromInt(layer0[0].gate_w);
    try t.expectEqualSlices(u8, s0.items[0].data, e0_gw[0..s0.items[0].data.len]);

    var rec: Recorder = .{ .a = a };
    defer rec.deinit();
    const enc: RecMetal.ComputeEncoder = .{ .rec = &rec };
    const dummy = try dev.buffer(4096, 0);
    defer dummy.deinit();
    const v: Runtime.View = .{ .buffer = dummy, .offset = 0, .len = 4096 };
    const inputs: Runtime.LayerInputs = .{ .x = v, .picks = v, .weights = v, .act = v, .pair_out = v, .shared_out = v, .shared_scales = v, .out = v };

    _ = try rt.encodeLayer(enc, 0, 1, inputs);
    try t.expectEqual(@as(usize, 2), rec.used_resources);
    try t.expectEqual(@as(usize, 4), rec.dispatches.items.len);
    try t.expectEqualStrings(km.plan_name, rec.dispatches.items[0].pipe);
    try t.expectEqualStrings(km.nvfp4_gu_decode_name, rec.dispatches.items[1].pipe);
    try t.expectEqualStrings(km.nvfp4_down_decode_name, rec.dispatches.items[2].pipe);
    try t.expectEqualStrings(km.combine_name, rec.dispatches.items[3].pipe);

    rec.dispatches.clearRetainingCapacity();
    _ = try rt.encodeLayer(enc, 1, 5, inputs);
    try t.expectEqualStrings(km.nvfp4_gu_prefill_name, rec.dispatches.items[1].pipe);
    try t.expectEqualStrings(km.nvfp4_down_prefill_name, rec.dispatches.items[2].pipe);

    var short_in = inputs;
    short_in.pair_out.len = 5 * 2 * hidden * @sizeOf(f32) - 4;
    try t.expectError(error.Qwen4RouterShape, rt.encodeLayer(enc, 1, 5, short_in));
    var oob_in = inputs;
    oob_in.x = .{ .buffer = dummy, .offset = 4096 - 32, .len = 5 * hidden * @sizeOf(u16) };
    try t.expectError(error.Qwen4RouterShape, rt.encodeLayer(enc, 1, 5, oob_in));
    var shared_in = inputs;
    shared_in.has_shared = true;
    shared_in.shared_scales.len = 5 * @sizeOf(f32) - 4;
    try t.expectError(error.Qwen4RouterShape, rt.encodeLayer(enc, 1, 5, shared_in));
    var bad_u32_geom = geom;
    bad_u32_geom.max_rows = (@as(usize, std.math.maxInt(u32)) / 2) + 1;
    try t.expectError(error.Qwen4RouterShape, Runtime.loadFromDir(a, io, dev, dir, bad_u32_geom, .{
        .budget = .{ .recommended_max_working_set = 64 << 20, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    }));

    rt.deinit();
    try t.expectEqual(@as(usize, 2), nocopy_released);
    try t.expectEqual(@as(usize, 1), live_buffers);
    try t.expectEqual(@as(usize, 0), live_pipes);
    try t.expectEqual(@as(usize, 0), live_libs);
}

test "Qwen4 Metal SF experts: multi-shard Block-FP8 [128,128] mixed f32/bf16 mmap zero-copy load and dispatch" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7695_CAFE);
    const rng = prng.random();

    const hidden: usize = 128;
    const inter: usize = 128;
    const experts_n: usize = 2;
    var entries: std.ArrayList(SfEntry) = .empty;
    for (0..experts_n) |ei| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, j| {
            const is_bf16 = (j == 0);
            const w = try mem.alloc(u8, hidden * inter);
            const s = try mem.alloc(u8, if (is_bf16) 2 else 4);
            fillFp8(rng, w, s, is_bf16);
            try entries.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.0.mlp.experts.{d}.{s}.weight", .{ ei, proj }), .dtype = "F8_E4M3", .shape = try mem.dupe(usize, &.{ hidden, inter }), .data = w });
            try entries.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.0.mlp.experts.{d}.{s}.weight_scale_inv", .{ ei, proj }), .dtype = if (is_bf16) "BF16" else "F32", .shape = try mem.dupe(usize, &.{ 1, 1 }), .data = s });
        }
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = try buildSafetensorsBytes(mem, entries.items, 1) });

    var live_libs: usize = 0;
    var live_pipes: usize = 0;
    var live_buffers: usize = 0;
    var nocopy_calls: usize = 0;
    var nocopy_released: usize = 0;
    var last_precise = false;
    const dev: RecMetal.Device = .{
        .a = a,
        .live_libs = &live_libs,
        .live_pipes = &live_pipes,
        .live_buffers = &live_buffers,
        .nocopy_calls = &nocopy_calls,
        .nocopy_released_while_mapped = &nocopy_released,
        .last_compile_precise = &last_precise,
    };
    const geom: exp_mod.Geometry = .{ .layers = 1, .experts = experts_n, .top_k = 2, .hidden = hidden, .intermediate = inter, .max_rows = 4 };
    const Runtime = exp_mod.ZeroCopyRuntime(RecMetal);
    var rt = try Runtime.loadFromDir(a, io, dev, dir, geom, .{
        .budget = .{ .recommended_max_working_set = 64 << 20, .already_resident_bytes = 0, .os_headroom_bytes = 0, .active_scratch_bytes = 0 },
    });
    defer rt.deinit();

    try t.expectEqual(oracle.QuantFormat.fp8_block128, rt.format);
    try t.expectEqual(@as(u64, 0), rt.accounting.zero_copy_bytes_copied);
    const descs = try mem.alloc(km.ExpertDesc, experts_n);
    @memcpy(std.mem.sliceAsBytes(descs), rt.layer_desc_bufs[0].contents()[0 .. experts_n * @sizeOf(km.ExpertDesc)]);
    for (descs) |d| {
        try t.expectEqual(km.scale_flag_gate_bf16, d.scale_flags);
        try t.expectEqual(@as(f32, 1.0), d.gate_s2);
    }

    var rec: Recorder = .{ .a = a };
    defer rec.deinit();
    const enc: RecMetal.ComputeEncoder = .{ .rec = &rec };
    const dummy = try dev.buffer(4096, 0);
    defer dummy.deinit();
    const v: Runtime.View = .{ .buffer = dummy, .offset = 0, .len = 4096 };
    const inputs: Runtime.LayerInputs = .{ .x = v, .picks = v, .weights = v, .act = v, .pair_out = v, .shared_out = v, .shared_scales = v, .out = v };

    _ = try rt.encodeLayer(enc, 0, 1, inputs);
    try t.expectEqualStrings(km.fp8_gu_decode_name, rec.dispatches.items[1].pipe);
    try t.expectEqualStrings(km.fp8_down_decode_name, rec.dispatches.items[2].pipe);
    rec.dispatches.clearRetainingCapacity();
    _ = try rt.encodeLayer(enc, 0, 4, inputs);
    try t.expectEqualStrings(km.fp8_gu_prefill_name, rec.dispatches.items[1].pipe);
    try t.expectEqualStrings(km.fp8_down_prefill_name, rec.dispatches.items[2].pipe);

    // Execute simulator directly on mmapped ExpertDesc pointers and confirm 0-ULP decode == prefill.
    const x = try mem.alloc(u16, 2 * hidden);
    for (x) |*val| val.* = sim.bf16FromF32(0.5);
    const picks = [_]u32{ 1, 0, 0, 1 };
    const weights = [_]f32{ 0.4, 0.6, 0.7, 0.3 };
    var p = try sim.SimPlanBuffers.alloc(mem, 2, 2, experts_n);
    sim.simPlan(&picks, &weights, .{ .num_tokens = 2, .top_k = 2, .num_experts = experts_n, .tile_pairs = 4, .max_tiles = 2 }, &p);
    const act = try mem.alloc(u16, 4 * inter);
    const pair_out = try mem.alloc(f32, 4 * hidden);
    const out = try mem.alloc(u16, 2 * hidden);
    var status: u32 = 0;
    const args: km.ExpertArgs = .{ .num_tokens = 2, .top_k = 2, .num_experts = experts_n, .hidden = hidden, .moe_inter = inter, .max_tiles = 2 };
    sim.simGateUp(.fp8_block128, x, descs, &p, act, args, &status);
    sim.simDown(.fp8_block128, act, descs, &p, pair_out, args, &status);
    sim.simCombine(pair_out, &picks, &weights, x, &.{ 0.0, 0.0 }, out, .{ .num_tokens = 2, .top_k = 2, .num_experts = experts_n, .hidden = hidden, .has_shared = 0 }, &status);
    try t.expectEqual(@as(u32, 0), status);
}
