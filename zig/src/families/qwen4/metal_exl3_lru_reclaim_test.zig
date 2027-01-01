//! Failure-path reclamation host tests for Qwen4 Metal EXL3 LRU teardown and partial init.
const std = @import("std");
const builtin = @import("builtin");
const cfg = @import("config.zig");
const st = @import("core").safetensors;
const ckpt = @import("core").checkpoint;
const lru_mod = @import("metal_exl3_lru.zig");
const nax_mod = @import("metal_exl3_nax.zig");
const Reader = @import("reader.zig").Reader;

extern "c" fn mincore(addr: *const anyopaque, len: usize, vec: [*]u8) c_int;

fn isMapped(ptr: [*]const u8) bool {
    if (comptime !builtin.os.tag.isDarwin() and builtin.os.tag != .linux) return false;
    var vec: [1]u8 = .{0};
    return mincore(ptr, std.heap.pageSize(), &vec) == 0 and (vec[0] & 1) != 0;
}

const ReclaimFault = struct {
    var drain_err: ?anyerror = null;
    var ensure_idle_err: ?anyerror = null;
    var purge_err: ?anyerror = null;
    var fail_alloc_at: ?usize = null;
    var alloc_count: usize = 0;
    var purge_calls: usize = 0;
    var released_chunks: usize = 0;
    var last_chunk_ptrs: [4]?[*]u8 = @splat(null);
    var recorded_ptrs: usize = 0;

    fn reset() void {
        drain_err = null;
        ensure_idle_err = null;
        purge_err = null;
        fail_alloc_at = null;
        alloc_count = 0;
        purge_calls = 0;
        released_chunks = 0;
        last_chunk_ptrs = @splat(null);
        recorded_ptrs = 0;
    }
};

const ReclaimMetal = struct {
    pub const objc = struct {
        pub const Pool = struct {
            pub fn push() Pool {
                return .{};
            }
            pub fn pop(_: Pool) void {}
        };
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub fn deinit(_: Library) void {}
    };
    pub const Pipeline = struct {
        pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
            return .{};
        }
        pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
            return .{};
        }
        pub fn deinit(_: Pipeline) void {}
        pub fn maxThreads(_: Pipeline) usize {
            return 256;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
    };
    pub const ResourceUsage = struct {
        pub const read: u32 = 1;
    };
    pub const ComputeEncoder = struct {
        pub fn useResource(_: @This(), _: Buffer, _: u32) void {}
    };
    pub const metal4 = struct {
        pub const enabled = true;
        pub fn ensureIdle() !void {
            if (ReclaimFault.ensure_idle_err) |err| return err;
        }
        pub fn purgeDropped() !void {
            ReclaimFault.purge_calls += 1;
            if (ReclaimFault.purge_err) |err| return err;
        }
    };
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
        pub const private: u32 = 1;
        pub const untracked: u32 = 2;
    };
    pub const Buffer = struct {
        ptr: [*]u8,
        len: usize,
        owned: bool = false,
        is_chunk: bool = false,
        alloc: ?std.mem.Allocator = null,
        pub fn contents(b: @This()) [*]u8 {
            return b.ptr;
        }
        pub fn length(b: @This()) usize {
            return b.len;
        }
        pub fn gpuAddress(b: @This()) u64 {
            return @intFromPtr(b.ptr);
        }
        pub fn deinit(b: @This()) void {
            if (b.owned) if (b.alloc) |a| a.free(b.ptr[0..b.len]);
        }
    };
    pub const Device = struct {
        a: std.mem.Allocator,
        pub fn tensorUnits(_: @This()) bool {
            return false;
        }
        pub fn buffer(d: @This(), len: usize, _: u32) !Buffer {
            const mem = try d.a.alloc(u8, len);
            return .{ .ptr = mem.ptr, .len = mem.len, .owned = true, .alloc = d.a };
        }
        pub fn bufferNoCopy(_: @This(), ptr: [*]u8, len: usize, _: u32) !Buffer {
            const idx = ReclaimFault.alloc_count;
            ReclaimFault.alloc_count += 1;
            if (ReclaimFault.fail_alloc_at) |at| if (idx == at) return error.OutOfMemory;
            ptr[0] = 0x5A;
            if (ReclaimFault.recorded_ptrs < ReclaimFault.last_chunk_ptrs.len) {
                ReclaimFault.last_chunk_ptrs[ReclaimFault.recorded_ptrs] = ptr;
                ReclaimFault.recorded_ptrs += 1;
            }
            return .{ .ptr = ptr, .len = len, .owned = false, .is_chunk = true };
        }
    };
    pub const Backend = struct {
        device: Device,
        pub fn upload(b: *@This(), bytes: []const u8) !Buffer {
            const mem = try b.device.a.dupe(u8, bytes);
            return .{ .ptr = mem.ptr, .len = mem.len, .owned = true, .alloc = b.device.a };
        }
        pub fn release(_: *@This(), buf: Buffer) void {
            if (buf.is_chunk) ReclaimFault.released_chunks += 1;
            buf.deinit();
        }
        pub fn drain(_: *@This()) !void {
            if (ReclaimFault.drain_err) |err| return err;
        }
    };
    pub const Gpu = struct { backend: *Backend, c: *const cfg.Config };
};

const synth_config_json =
    \\{
    \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
    \\  "model_type": "qwen4_moe",
    \\  "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "out_scales": true},
    \\  "text_config": {
    \\    "model_type": "qwen4_moe_text",
    \\    "hidden_size": 256, "num_hidden_layers": 2, "vocab_size": 64, "max_position_embeddings": 256,
    \\    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    \\    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
    \\    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    \\    "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
    \\    "shared_expert_intermediate_size": 512, "hc_count": 4, "hc_lowrank": 64, "rms_norm_eps": 1e-6,
    \\    "output_gate_type": "sigmoid", "layer_types": ["linear_attention", "full_attention"],
    \\    "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 256, "indexer_compress_ratio": 4,
    \\    "tie_word_embeddings": false
    \\  }
    \\}
;

fn buildShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    var ar_state = std.heap.ArenaAllocator.init(a);
    defer ar_state.deinit();
    const ar = ar_state.allocator();
    var hdr: std.ArrayList(u8) = .empty;
    var payload: std.ArrayList(u8) = .empty;
    try hdr.append(ar, '{');
    var first = true;
    const add = struct {
        fn call(al: std.mem.Allocator, h: *std.ArrayList(u8), pay: *std.ArrayList(u8), f: *bool, name: []const u8, dt: []const u8, sh: []const usize, data: []const u8) !void {
            const begin = pay.items.len;
            try pay.appendSlice(al, data);
            if (!f.*) try h.append(al, ',');
            f.* = false;
            try h.print(al, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dt });
            for (sh, 0..) |d, di| try h.print(al, "{s}{d}", .{ if (di > 0) "," else "", d });
            try h.print(al, "],\"data_offsets\":[{d},{d}]}}", .{ begin, begin + data.len });
        }
    }.call;

    const tile_i16: usize = 40;
    const tile_b: usize = 80;
    var marker: [4]u8 = .{ 1, 0, 0, 0 };
    for (0..2) |l| for (0..256) |e| {
        for ([_]struct { []const u8, usize, usize }{
            .{ "gate_proj", 256, 32 },
            .{ "up_proj", 256, 32 },
            .{ "down_proj", 32, 256 },
        }) |sp| {
            const kt = sp[1] / 16;
            const nt = sp[2] / 16;
            const tb = try ar.alloc(u8, kt * nt * tile_b);
            @memset(tb, 0x11);
            const su = try ar.alloc(u8, sp[1] * 2);
            @memset(su, 0x22);
            const sv = try ar.alloc(u8, sp[2] * 2);
            @memset(sv, 0x33);
            const stem = try std.fmt.allocPrint(ar, "model.language_model.layers.{d}.mlp.experts.{d}.{s}", .{ l, e, sp[0] });
            try add(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.trellis", .{stem}), "I16", &.{ kt, nt, tile_i16 }, tb);
            try add(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.suh", .{stem}), "F16", &.{sp[1]}, su);
            try add(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.svh", .{stem}), "F16", &.{sp[2]}, sv);
            try add(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.mul1", .{stem}), "I32", &.{1}, &marker);
        }
    };
    try hdr.append(ar, '}');
    var file = try ar.alloc(u8, 8 + hdr.items.len + payload.items.len);
    std.mem.writeInt(u64, file[0..8], hdr.items.len, .little);
    @memcpy(file[8..][0..hdr.items.len], hdr.items);
    @memcpy(file[8 + hdr.items.len ..], payload.items);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
}

fn openReader(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Reader {
    const model = try ckpt.Checkpoint.openModelLazy(a, io, dir);
    var header: st.Header = .empty;
    for (model.files.items) |file| {
        var it = file.names.iterator();
        while (it.next()) |e| try header.put(a, e.key_ptr.*, e.value_ptr.*);
    }
    return .{ .a = a, .checkpoint = model, .header = header, .namespace = .conditional, .stats = .{}, .lazy = true };
}

test "Qwen4 EXL3 LRU reclamation: failed teardown, partial init, and Experts.deinit retain and later unmap mappings" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const t = std.testing;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try buildShard(a, io, tmp.dir);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var reader = try openReader(a, io, dir);
    defer reader.close();

    var prob: cfg.Problem = .{};
    var c = try cfg.parse(a, synth_config_json, &prob);
    defer c.deinit();
    var c_lru = c;
    c_lru.intermediate = 32;
    const layout = try lru_mod.measureLayout(&reader, &c_lru, &prob);
    const two_chunk_budget = lru_mod.target_chunk_bytes + layout.max_expert_bytes;

    const Lru = lru_mod.Cache(ReclaimMetal);
    const Exp = nax_mod.Experts(ReclaimMetal);
    const LayerState = struct { slab: ?ReclaimMetal.Buffer, gate: ReclaimMetal.Buffer, up: ReclaimMetal.Buffer, down: ReclaimMetal.Buffer, nax_cb: u8 };
    var backend: ReclaimMetal.Backend = .{ .device = .{ .a = a } };
    var gpu: ReclaimMetal.Gpu = .{ .backend = &backend, .c = &c_lru };

    ReclaimFault.reset();
    defer {
        ReclaimFault.reset();
        Lru.reclaimDeferred(&backend) catch {};
    }

    // 1. deinit drain timeout defers live buffers + maps, then releases and unmaps on retry.
    {
        var layers: std.ArrayList(LayerState) = .empty;
        defer {
            for (layers.items) |l| {
                l.gate.deinit();
                l.up.deinit();
                l.down.deinit();
            }
            layers.deinit(a);
        }
        try layers.ensureTotalCapacity(a, c.layers);
        var cache = try Lru.init(a, &reader, &gpu, layout, two_chunk_budget, &layers, &prob);
        const p0 = cache.chunk_maps[0].?.ptr;
        const p1 = cache.chunk_maps[1].?.ptr;
        try t.expect(isMapped(p0) and isMapped(p1));

        ReclaimFault.drain_err = error.MetalCommandTimeout;
        cache.deinit(a, &backend);
        try t.expectEqual(@as(usize, 0), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 2, .maps = 2 }, Lru.deferredStats());
        try t.expect(isMapped(p0) and isMapped(p1));

        try t.expectError(error.MetalCommandTimeout, Lru.reclaimDeferred(&backend));
        try t.expectEqual(@as(usize, 0), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 2, .maps = 2 }, Lru.deferredStats());

        ReclaimFault.drain_err = null;
        ReclaimFault.purge_err = error.MetalCommandIncomplete;
        try t.expectError(error.MetalCommandIncomplete, Lru.reclaimDeferred(&backend));
        try t.expectEqual(@as(usize, 2), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 0, .maps = 2 }, Lru.deferredStats());
        try t.expect(isMapped(p0) and isMapped(p1));

        ReclaimFault.purge_err = null;
        try Lru.reclaimDeferred(&backend);
        try t.expectEqual(@as(usize, 2), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{}, Lru.deferredStats());
        try t.expect(!isMapped(p0) and !isMapped(p1));
    }

    // 2. deinit purge-incomplete releases buffers once, defers maps, then unmaps on retry.
    ReclaimFault.reset();
    {
        var layers: std.ArrayList(LayerState) = .empty;
        defer {
            for (layers.items) |l| {
                l.gate.deinit();
                l.up.deinit();
                l.down.deinit();
            }
            layers.deinit(a);
        }
        try layers.ensureTotalCapacity(a, c.layers);
        var cache = try Lru.init(a, &reader, &gpu, layout, two_chunk_budget, &layers, &prob);
        const p0 = cache.chunk_maps[0].?.ptr;
        const p1 = cache.chunk_maps[1].?.ptr;

        ReclaimFault.purge_err = error.MetalCommandIncomplete;
        cache.deinit(a, &backend);
        try t.expectEqual(@as(usize, 2), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 0, .maps = 2 }, Lru.deferredStats());
        try t.expect(isMapped(p0) and isMapped(p1));

        ReclaimFault.purge_err = null;
        try Lru.reclaimDeferred(&backend);
        try t.expectEqual(@as(usize, 2), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{}, Lru.deferredStats());
        try t.expect(!isMapped(p0) and !isMapped(p1));
    }

    // 3. Partial init failure with incomplete purge defers chunk 0's map and reclaims it on retry.
    ReclaimFault.reset();
    {
        var layers: std.ArrayList(LayerState) = .empty;
        defer layers.deinit(a);
        try layers.ensureTotalCapacity(a, c.layers);
        ReclaimFault.fail_alloc_at = 1;
        ReclaimFault.purge_err = error.MetalCommandIncomplete;
        try t.expectError(error.OutOfMemory, Lru.init(a, &reader, &gpu, layout, two_chunk_budget, &layers, &prob));
        const p0 = ReclaimFault.last_chunk_ptrs[0].?;
        try t.expectEqual(@as(usize, 1), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 0, .maps = 1 }, Lru.deferredStats());
        try t.expect(isMapped(p0));

        ReclaimFault.purge_err = null;
        try Lru.reclaimDeferred(&backend);
        try t.expectEqual(@as(usize, 1), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{}, Lru.deferredStats());
        try t.expect(!isMapped(p0));

        // Repeat partial init failure and verify the next Lru.init reclaims the deferred owner automatically.
        ReclaimFault.reset();
        ReclaimFault.fail_alloc_at = 1;
        ReclaimFault.purge_err = error.MetalCommandIncomplete;
        try t.expectError(error.OutOfMemory, Lru.init(a, &reader, &gpu, layout, two_chunk_budget, &layers, &prob));
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 0, .maps = 1 }, Lru.deferredStats());
        ReclaimFault.fail_alloc_at = null;
        ReclaimFault.purge_err = null;
        var cache = try Lru.init(a, &reader, &gpu, layout, two_chunk_budget, &layers, &prob);
        try t.expectEqual(lru_mod.DeferredStats{}, Lru.deferredStats());
        cache.deinit(a, &backend);
        for (layers.items) |l| {
            l.gate.deinit();
            l.up.deinit();
            l.down.deinit();
        }
    }

    // 4. Experts.deinit clears s.lru after drain timeout without orphaning live chunk buffers or mappings.
    ReclaimFault.reset();
    {
        var ex = try Exp.loadBudgeted(a, &reader, &gpu, 16, 1, &prob);
        try t.expect(ex.isStreaming());
        try t.expectEqual(@as(usize, 1), ex.lru.?.chunks.len);
        const p0 = ex.lru.?.chunk_maps[0].?.ptr;
        try t.expect(isMapped(p0));

        ReclaimFault.drain_err = error.MetalCommandTimeout;
        ex.deinit(&backend);
        try t.expect(ex.lru == null);
        try t.expectEqual(@as(usize, 0), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{ .owners = 1, .buffers = 1, .maps = 1 }, Exp.deferredStats());
        try t.expect(isMapped(p0));

        ReclaimFault.drain_err = null;
        try Exp.reclaimDeferred(&backend);
        try t.expectEqual(@as(usize, 1), ReclaimFault.released_chunks);
        try t.expectEqual(lru_mod.DeferredStats{}, Exp.deferredStats());
        try t.expect(!isMapped(p0));
    }
}

test "Qwen4 EXL3 LRU reclamation: suspend and resume drain first, and leave a resident or absent cache alone" {
    const ops = @import("metal_gpu_pool.zig");
    const Backend = struct {
        device: u8 = 7,
        drains: usize = 0,
        pub fn drain(b: *@This()) !void {
            b.drains += 1;
        }
    };
    const Cache = struct {
        streaming: bool,
        suspended: bool = false,
        pub fn isStreaming(c: *const @This()) bool {
            return c.streaming;
        }
        pub fn suspendCache(c: *@This(), b: *Backend) !void {
            try std.testing.expectEqual(1, b.drains);
            c.suspended = true;
        }
        pub fn resumeCache(c: *@This(), device: u8, b: *Backend) !void {
            try std.testing.expectEqual(b.device, device);
            try std.testing.expectEqual(2, b.drains);
            c.suspended = false;
        }
    };
    for ([_]?bool{ null, false, true }) |streaming| {
        var b: Backend = .{};
        var g: struct { exl3: ?Cache, backend: *Backend } = .{ .exl3 = if (streaming) |s| .{ .streaming = s } else null, .backend = &b };
        try ops.suspendExl3Lru(&g);
        if (g.exl3) |cache| try std.testing.expectEqual(streaming.?, cache.suspended);
        try ops.resumeExl3Lru(&g);
        if (g.exl3) |cache| try std.testing.expect(!cache.suspended);
        try std.testing.expectEqual(@as(usize, if (streaming orelse false) 2 else 0), b.drains);
    }
    var none: struct { exl3: ?void = {} } = .{};
    try ops.suspendExl3Lru(&none);
    try ops.resumeExl3Lru(&none);
}
