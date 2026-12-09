//! Host unit tests for Qwen4 Metal EXL3 streaming LRU cache: locate, pair_repack, eviction, and suspend/resume.
const std = @import("std");
const cfg = @import("config.zig");
const st = @import("core").safetensors;
const ckpt = @import("core").checkpoint;
const lru_mod = @import("metal_exl3_lru.zig");
const Reader = @import("reader.zig").Reader;
const admission = @import("native_admission.zig");

const MockMetal = struct {
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
        pub const private: u32 = 1;
        pub const untracked: u32 = 2;
    };
    pub const Buffer = struct {
        ptr: [*]u8,
        len: usize,
        owned: bool = false,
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
        pub fn bufferNoCopy(_: @This(), ptr: [*]u8, len: usize, _: u32) !Buffer {
            return .{ .ptr = ptr, .len = len, .owned = false };
        }
    };
    pub const Backend = struct {
        device: Device,
        pub fn upload(b: *@This(), bytes: []const u8) !Buffer {
            const mem = try b.device.a.dupe(u8, bytes);
            return .{ .ptr = mem.ptr, .len = mem.len, .owned = true, .alloc = b.device.a };
        }
        pub fn release(_: *@This(), buf: Buffer) void {
            buf.deinit();
        }
    };
    pub const Gpu = struct {
        backend: *Backend,
        c: *const cfg.Config,
    };
};

fn buildSynthExl3Shard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, layers: usize, experts: usize, hidden: usize, inter: usize) !void {
    var ar_state = std.heap.ArenaAllocator.init(a);
    defer ar_state.deinit();
    const ar = ar_state.allocator();
    var hdr: std.ArrayList(u8) = .empty;
    var payload: std.ArrayList(u8) = .empty;
    try hdr.append(ar, '{');
    var first = true;
    const addTensor = struct {
        fn call(al: std.mem.Allocator, h: *std.ArrayList(u8), pay: *std.ArrayList(u8), is_first: *bool, name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8) !void {
            const begin = pay.items.len;
            try pay.appendSlice(al, data);
            if (!is_first.*) try h.append(al, ',');
            is_first.* = false;
            try h.print(al, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtype });
            for (shape, 0..) |d, di| try h.print(al, "{s}{d}", .{ if (di > 0) "," else "", d });
            try h.print(al, "],\"data_offsets\":[{d},{d}]}}", .{ begin, begin + data.len });
        }
    }.call;

    const halves: usize = 5;
    const tile_i16 = halves * 8;
    const tile_b = tile_i16 * 2;
    for (0..layers) |l| for (0..experts) |e| {
        const specs = [_]struct { []const u8, usize, usize }{
            .{ "gate_proj", hidden, inter },
            .{ "up_proj", hidden, inter },
            .{ "down_proj", inter, hidden },
        };
        for (specs, 0..) |sp, pi| {
            const k = sp[1];
            const n = sp[2];
            const kt = k / 16;
            const nt = n / 16;
            const t_bytes = try ar.alloc(u8, kt * nt * tile_b);
            for (t_bytes, 0..) |*b, bi| b.* = @truncate((l * 131 + e * 37 + pi * 17 + bi * 7 + 3) & 255);
            const su_bytes = try ar.alloc(u8, k * 2);
            for (su_bytes, 0..) |*b, bi| b.* = @truncate((l * 19 + e * 11 + bi) & 255);
            const sv_bytes = try ar.alloc(u8, n * 2);
            for (sv_bytes, 0..) |*b, bi| b.* = @truncate((l * 23 + e * 13 + bi) & 255);
            const stem = try std.fmt.allocPrint(ar, "model.language_model.layers.{d}.mlp.experts.{d}.{s}", .{ l, e, sp[0] });
            try addTensor(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.trellis", .{stem}), "I16", &.{ kt, nt, tile_i16 }, t_bytes);
            try addTensor(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.suh", .{stem}), "F16", &.{k}, su_bytes);
            try addTensor(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.svh", .{stem}), "F16", &.{n}, sv_bytes);
            var marker: [4]u8 = .{ 1, 0, 0, 0 };
            try addTensor(ar, &hdr, &payload, &first, try std.fmt.allocPrint(ar, "{s}.mul1", .{stem}), "I32", &.{1}, &marker);
        }
    };
    try hdr.append(ar, '}');
    var file = try ar.alloc(u8, 8 + hdr.items.len + payload.items.len);
    std.mem.writeInt(u64, file[0..8], hdr.items.len, .little);
    @memcpy(file[8..][0..hdr.items.len], hdr.items);
    @memcpy(file[8 + hdr.items.len ..], payload.items);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
}

test "Qwen4 Metal EXL3 LRU: locate parity, pair_repack bit-equality, eviction, suspend/resume and resolveCacheBytes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const layers: usize = 2;
    const experts: usize = 256;
    const hidden: usize = 256;
    const inter: usize = 32;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try buildSynthExl3Shard(a, io, tmp.dir, layers, experts, hidden, inter);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // 1. Verify checkpoint.locate() matches readAt() byte for byte and errors on absent tensors.
    const model = try ckpt.Checkpoint.openModelLazy(a, io, dir);
    var header: st.Header = .empty;
    for (model.files.items) |file| {
        var it = file.names.iterator();
        while (it.next()) |e| try header.put(a, e.key_ptr.*, e.value_ptr.*);
    }
    var reader: Reader = .{
        .a = a,
        .checkpoint = model,
        .header = header,
        .namespace = .conditional,
        .stats = .{},
        .lazy = true,
    };
    defer reader.close();

    const probe_name = "model.language_model.layers.0.mlp.experts.2.gate_proj.trellis";
    const loc = try reader.locate(probe_name);
    const via_loc = try a.alloc(u8, loc.len);
    defer a.free(via_loc);
    try loc.readInto(0, via_loc);
    const via_read = try a.alloc(u8, loc.len);
    defer a.free(via_read);
    try reader.checkpoint.readAt(probe_name, 0, via_read);
    try std.testing.expectEqualSlices(u8, via_read, via_loc);
    try std.testing.expect(reader.checkpoint.files.items[0].locate("model.language_model.layers.99.missing") == null);

    // 2. Build a synthetic Qwen4 EXL3 config matching routed geometry.
    const config_json =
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
    var prob: cfg.Problem = .{};
    var c = try cfg.parse(a, config_json, &prob);
    defer c.deinit();

    // 3. Verify resolveCacheBytes pass-through and auto-size clamp.
    var opts: admission.Options = .{ .capacity = 128, .streams = 1, .budget = 2 * (1 << 30), .expert_cache_bytes = 512 << 20 };
    try std.testing.expectEqual(@as(u64, 512 << 20), try lru_mod.resolveCacheBytes(&c, .metal, 128 << 20, opts, .{}, &prob));
    opts.expert_cache_bytes = std.math.maxInt(u64);
    const auto_b = try lru_mod.resolveCacheBytes(&c, .metal, 128 << 20, opts, .{}, &prob);
    try std.testing.expect(auto_b >= (256 << 20) and auto_b < opts.budget);

    var c_lru = c;
    c_lru.intermediate = inter;

    const LayerState = struct { slab: ?MockMetal.Buffer, gate: MockMetal.Buffer, up: MockMetal.Buffer, down: MockMetal.Buffer, nax_cb: u8 };
    const Lru = lru_mod.Cache(MockMetal);
    var backend: MockMetal.Backend = .{ .device = .{ .a = a } };
    var gpu: MockMetal.Gpu = .{ .backend = &backend, .c = &c_lru };
    var layer_list: std.ArrayList(LayerState) = .empty;
    defer {
        for (layer_list.items) |l| {
            l.gate.deinit();
            l.up.deinit();
            l.down.deinit();
        }
        layer_list.deinit(a);
    }
    try layer_list.ensureTotalCapacity(a, c_lru.layers);
    const layout = try lru_mod.measureLayout(&reader, &c_lru, &prob);

    // Request a small budget so the pool holds exactly 256 slots (1 full layer, forcing eviction on layer 1).
    var cache = try Lru.init(a, &reader, &gpu, layout, 1, &layer_list, &prob);
    defer cache.deinit(a, &backend);
    try std.testing.expectEqual(@as(usize, experts), cache.slots.len);
    try std.testing.expectEqual(@as(u8, 4), layer_list.items[0].nax_cb);

    var picks_data = [_]i32{ 2, 0 };
    const picks_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&picks_data), .len = @sizeOf(@TypeOf(picks_data)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, 2), cache.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);

    // Verify exact byte-for-byte parity between LRU's copyPairTile(160) output and direct np-outer pair_repack.
    const dg0: [*]const lru_mod.ExpertDesc = @ptrCast(@alignCast(layer_list.items[0].gate.contents()));
    try std.testing.expectEqual(@as(u32, 1), dg0[2].reserved);
    const got_repack: [*]const u8 = @ptrFromInt(dg0[2].trellis);
    const want_repack = try a.alloc(u8, via_read.len);
    defer a.free(want_repack);
    const kt = hidden / 16;
    const nt = inter / 16;
    const tile_b: usize = 80;
    const pair_b: usize = tile_b * 2;
    const src_ks = nt * tile_b;
    const dst_ns = kt * pair_b;
    for (0..nt / 2) |np| for (0..kt) |k_i| {
        @memcpy(want_repack[np * dst_ns + k_i * pair_b ..][0..pair_b], via_read[k_i * src_ks + np * pair_b ..][0..pair_b]);
    };
    try std.testing.expectEqualSlices(u8, want_repack, got_repack[0..via_read.len]);

    // Second call with the same picks must hit both slots with 0 new misses.
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, 2), cache.misses);
    try std.testing.expectEqual(@as(u64, 2), cache.hits);

    // Fill the remaining 254 slots with the rest of layer 0 so expert 2 becomes the LRU tail, then touch layer 1.
    var rest_l0: [experts - 2]i32 = undefined;
    rest_l0[0] = 1;
    for (3..experts) |ei| rest_l0[ei - 2] = @intCast(ei);
    const rest_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&rest_l0), .len = @sizeOf(@TypeOf(rest_l0)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, rest_buf, 0, rest_l0.len, experts);
    try std.testing.expectEqual(@as(u64, experts), cache.misses);
    try std.testing.expectEqual(@as(u64, experts), cache.used_count);

    var picks_l1 = [_]i32{ 0, 1 };
    const pb_l1: MockMetal.Buffer = .{ .ptr = @ptrCast(&picks_l1), .len = @sizeOf(@TypeOf(picks_l1)) };
    try cache.ensureActive(1, layer_list.items[1].gate, layer_list.items[1].up, layer_list.items[1].down, pb_l1, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, experts + 2), cache.misses);
    // Layer 0 experts 2 and 0 were least recently used and must have been evicted.
    try std.testing.expectEqual(@as(i32, -1), cache.entries[2].slot);
    try std.testing.expectEqual(@as(i32, -1), cache.entries[0].slot);

    // Suspend chunks (purge), then resume and verify clean reload with identical bytes.
    cache.suspendChunks(&backend);
    try std.testing.expect(cache.suspended);
    try cache.resumeChunks(gpu.backend.device, &backend);
    try std.testing.expect(!cache.suspended);
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, experts + 4), cache.misses);
    const reloaded: [*]const u8 = @ptrFromInt(dg0[2].trellis);
    try std.testing.expectEqualSlices(u8, want_repack, reloaded[0..via_read.len]);
}
