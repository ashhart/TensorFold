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

fn openSynthReader(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Reader {
    const model = try ckpt.Checkpoint.openModelLazy(a, io, dir);
    var header: st.Header = .empty;
    for (model.files.items) |file| {
        var it = file.names.iterator();
        while (it.next()) |e| try header.put(a, e.key_ptr.*, e.value_ptr.*);
    }
    return .{ .a = a, .checkpoint = model, .header = header, .namespace = .conditional, .stats = .{}, .lazy = true };
}

fn expectRepackParity(a: std.mem.Allocator, reader: *Reader, name: []const u8, desc: lru_mod.ExpertDesc, hidden: usize, inter: usize) !void {
    try std.testing.expectEqual(@as(u32, 1), desc.reserved);
    const loc = try reader.locate(name);
    const raw = try a.alloc(u8, loc.len);
    defer a.free(raw);
    try reader.checkpoint.readAt(name, 0, raw);
    const want = try a.alloc(u8, raw.len);
    defer a.free(want);
    const kt = hidden / 16;
    const nt = inter / 16;
    const pair_b: usize = 160;
    const src_ks = nt * 80;
    const dst_ns = kt * pair_b;
    for (0..nt / 2) |np| for (0..kt) |k_i| {
        @memcpy(want[np * dst_ns + k_i * pair_b ..][0..pair_b], raw[k_i * src_ks + np * pair_b ..][0..pair_b]);
    };
    const got: [*]const u8 = @ptrFromInt(desc.trellis);
    try std.testing.expectEqualSlices(u8, want, got[0..raw.len]);
}

test "Qwen4 EXL3 LRU: locate parity, pair_repack, hits, eviction, multi-layer reuse, pin rollback and bounds" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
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

    // 1. Verify checkpoint.locate() matches readAt() byte for byte and returns null on absent tensors.
    var reader = try openSynthReader(a, io, dir);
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
    var prob: cfg.Problem = .{};
    var c = try cfg.parse(a, synth_config_json, &prob);
    defer c.deinit();

    // 3. Verify resolveCacheBytes pass-through/auto-size and bytesBudgeted resident vs budgeted sizing.
    var opts: admission.Options = .{ .capacity = 128, .streams = 1, .budget = 2 * (1 << 30), .expert_cache_bytes = 512 << 20 };
    try std.testing.expectEqual(@as(u64, 512 << 20), try lru_mod.resolveCacheBytes(&c, .metal, 128 << 20, opts, .{}, &prob));
    opts.expert_cache_bytes = std.math.maxInt(u64);
    const auto_b = try lru_mod.resolveCacheBytes(&c, .metal, 128 << 20, opts, .{}, &prob);
    try std.testing.expect(auto_b >= (256 << 20) and auto_b < opts.budget);

    var c_lru = c;
    c_lru.intermediate = inter;
    const layout = try lru_mod.measureLayout(&reader, &c_lru, &prob);
    const resident_b = try lru_mod.bytesBudgeted(&reader, &c_lru, 4096, 0, &prob);
    const budgeted_b = try lru_mod.bytesBudgeted(&reader, &c_lru, 4096, 1, &prob);
    try std.testing.expect(budgeted_b < resident_b);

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

    // 4. Request a small budget so the pool holds exactly 256 slots (1 layer, forcing eviction on layer 1).
    var cache = try Lru.init(a, &reader, &gpu, layout, 1, &layer_list, &prob);
    defer cache.deinit(a, &backend);
    try std.testing.expectEqual(@as(usize, experts), cache.slots.len);
    try std.testing.expectEqual(@as(u8, 4), layer_list.items[0].nax_cb);

    var picks_data = [_]i32{ 2, 0, 2, -1, 999 };
    const picks_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&picks_data), .len = @sizeOf(@TypeOf(picks_data)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, picks_data.len, experts);
    try std.testing.expectEqual(@as(u64, 2), cache.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);
    for (cache.slots) |slot| try std.testing.expect(!slot.pinned);

    // 5. Verify exact byte-for-byte parity between LRU's copyPairTile(160) output and direct pair_repack.
    const dg0: [*]const lru_mod.ExpertDesc = @ptrCast(@alignCast(layer_list.items[0].gate.contents()));
    try expectRepackParity(a, &reader, probe_name, dg0[2], hidden, inter);

    // 6. Second call with the same picks must hit both slots with 0 new misses.
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, 2), cache.misses);
    try std.testing.expectEqual(@as(u64, 2), cache.hits);

    // 7. Fill remaining 254 slots so layer 0 experts 2 and 0 are the LRU tail, then touch expert 2 to promote it.
    var rest_l0: [experts - 2]i32 = undefined;
    rest_l0[0] = 1;
    for (3..experts) |ei| rest_l0[ei - 2] = @intCast(ei);
    const rest_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&rest_l0), .len = @sizeOf(@TypeOf(rest_l0)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, rest_buf, 0, rest_l0.len, experts);
    try std.testing.expectEqual(@as(u64, experts), cache.misses);
    try std.testing.expectEqual(@as(u64, experts), cache.used_count);

    var touch_e2 = [_]i32{2};
    const touch_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&touch_e2), .len = @sizeOf(@TypeOf(touch_e2)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, touch_buf, 0, 1, experts);
    try std.testing.expectEqual(@as(u64, 3), cache.hits);

    // 8. Layer 1 misses evict layer 0's true LRU victims (experts 0 and 1), keeping promoted expert 2 resident.
    const slot_l0_e0 = cache.entries[0].slot;
    var picks_l1 = [_]i32{ 0, 1 };
    const pb_l1: MockMetal.Buffer = .{ .ptr = @ptrCast(&picks_l1), .len = @sizeOf(@TypeOf(picks_l1)) };
    try cache.ensureActive(1, layer_list.items[1].gate, layer_list.items[1].up, layer_list.items[1].down, pb_l1, 0, 2, experts);
    try std.testing.expectEqual(@as(u64, experts + 2), cache.misses);
    try std.testing.expectEqual(@as(i32, -1), cache.entries[0].slot);
    try std.testing.expectEqual(@as(i32, -1), cache.entries[1].slot);
    try std.testing.expect(cache.entries[2].slot >= 0);
    // Multi-layer slot reuse: layer 1 expert 0 reused the evicted slot and loaded layer 1's own repacked bytes.
    try std.testing.expectEqual(slot_l0_e0, cache.entries[experts + 0].slot);
    const dg1: [*]const lru_mod.ExpertDesc = @ptrCast(@alignCast(layer_list.items[1].gate.contents()));
    try expectRepackParity(a, &reader, "model.language_model.layers.1.mlp.experts.0.gate_proj.trellis", dg1[0], hidden, inter);

    // 9. Fail-closed bounds refusals: bad layer, out-of-bounds/unaligned picks, and short descriptor buffer.
    try std.testing.expectError(error.Qwen4RouterShape, cache.ensureActive(layers, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 1, experts));
    try std.testing.expectError(error.Qwen4RouterShape, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 2, 1, experts));
    try std.testing.expectError(error.Qwen4RouterShape, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, picks_data.len + 1, experts));
    const tiny_desc: MockMetal.Buffer = .{ .ptr = layer_list.items[0].gate.contents(), .len = @sizeOf(lru_mod.ExpertDesc) };
    try std.testing.expectError(error.Qwen4RouterShape, cache.ensureActive(0, tiny_desc, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 1, experts));

    // 10. OOM/all-pinned refusal rolls back partial miss claims and clears temporary pins cleanly.
    const free_sid: usize = @intCast(cache.slots[@intCast(cache.tail)].owner);
    for (cache.slots) |*slot| slot.pinned = true;
    cache.slots[@intCast(cache.tail)].pinned = false;
    var oom_picks = [_]i32{ 2, 0, 1 };
    const oom_buf: MockMetal.Buffer = .{ .ptr = @ptrCast(&oom_picks), .len = @sizeOf(@TypeOf(oom_picks)) };
    try std.testing.expectError(error.Qwen4MemoryBudget, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, oom_buf, 0, oom_picks.len, experts));
    try std.testing.expectEqual(@as(i32, -1), cache.entries[0].slot);
    try std.testing.expectEqual(@as(i32, -1), cache.entries[1].slot);
    try std.testing.expect(!cache.slots[@intCast(cache.entries[2].slot)].pinned);
    try std.testing.expectEqual(@as(i32, -1), cache.entries[free_sid].slot);
    var occupied: u64 = 0;
    for (cache.slots) |*slot| {
        slot.pinned = false;
        if (slot.owner >= 0) occupied += 1;
    }
    try std.testing.expectEqual(occupied, cache.used_count);

    // 11. Suspend chunks refuses ensureActive, then resume reloads with identical bytes.
    try cache.suspendChunks(&backend);
    try std.testing.expect(cache.suspended);
    try std.testing.expect(!cache.hasLiveChunks());
    try std.testing.expect(!cache.hasLiveMaps());
    try std.testing.expectError(error.Qwen4MemoryBudget, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts));
    try cache.resumeChunks(gpu.backend.device, &backend);
    try std.testing.expect(!cache.suspended);
    try std.testing.expect(cache.hasLiveChunks());
    try std.testing.expect(cache.hasLiveMaps());
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    try expectRepackParity(a, &reader, probe_name, dg0[2], hidden, inter);
}

test "Qwen4 EXL3 admission: unified planPool and metal_exl3 work buffer satisfy admitted >= actual at every boundary" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const layers: usize = 2;
    const experts: usize = 256;
    const hidden: usize = 256;
    const inter: usize = 32;

    // Exact review reproducer: pool=2,417,856 / slot=9,408 rounds chunk to 16 KiB (2,424,832, +6,976 B).
    const repro = try lru_mod.planPool(256, 9408, 2_417_856);
    try std.testing.expectEqual(@as(usize, 257), repro.total_slots);
    try std.testing.expectEqual(@as(usize, 1), repro.num_chunks);
    try std.testing.expectEqual(@as(usize, 2_424_832), repro.chunk_alloc_bytes);
    try std.testing.expectEqual(@as(usize, 2_424_832), repro.total_bytes);
    const repro_desc = try lru_mod.descriptorBytes(2, 256);
    try std.testing.expectEqual(@as(usize, 2_539_520), repro.total_bytes + repro_desc + 4096);

    // Multi-chunk boundary: 1 slot past 32 MiB chunk rounds up to 2 full page-aligned chunks.
    const multi = try lru_mod.planPool(256, 9408, lru_mod.target_chunk_bytes + 9408);
    try std.testing.expectEqual(@as(usize, 2), multi.num_chunks);
    try std.testing.expectEqual(multi.num_chunks * multi.chunk_alloc_bytes, multi.total_bytes);
    try std.testing.expect(multi.total_bytes >= multi.total_slots * multi.slot_bytes);
    try std.testing.expectError(error.Qwen4RouterShape, lru_mod.planPool(0, 9408, 1));
    try std.testing.expectError(error.Qwen4RouterShape, lru_mod.planPool(256, 0, 1));
    try std.testing.expectError(error.Overflow, lru_mod.alignUpChecked(std.math.maxInt(usize), lru_mod.page_bytes));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try buildSynthExl3Shard(a, io, tmp.dir, layers, experts, hidden, inter);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var reader = try openSynthReader(a, io, dir);
    defer reader.close();

    var prob: cfg.Problem = .{};
    var c = try cfg.parse(a, synth_config_json, &prob);
    defer c.deinit();
    var c_lru = c;
    c_lru.intermediate = inter;

    const layout = try lru_mod.measureLayout(&reader, &c_lru, &prob);
    const min_pool = experts * layout.max_expert_bytes;
    const scratch_b: usize = 4096;
    const budgets = [_]u64{
        0,
        1,
        min_pool,
        min_pool + layout.max_expert_bytes,
        layout.weight_bytes - 1,
        layout.weight_bytes,
        layout.weight_bytes + 1,
    };

    const LayerState = struct { slab: ?MockMetal.Buffer, gate: MockMetal.Buffer, up: MockMetal.Buffer, down: MockMetal.Buffer, nax_cb: u8 };
    const Lru = lru_mod.Cache(MockMetal);
    for (budgets) |budget| {
        const admitted = try lru_mod.bytesBudgeted(&reader, &c_lru, scratch_b, budget, &prob);
        if (lru_mod.usesStreaming(layout.weight_bytes, budget)) {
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
            var cache = try Lru.init(a, &reader, &gpu, layout, budget, &layer_list, &prob);
            defer cache.deinit(a, &backend);
            var actual: usize = scratch_b;
            for (cache.chunks) |cb| actual += cb.?.length();
            for (layer_list.items) |l| actual += l.gate.length() + l.up.length() + l.down.length();
            try std.testing.expect(admitted >= actual);
            try std.testing.expectEqual(@as(u64, cache.total_bytes), @as(u64, actual - scratch_b - (layer_list.items.len * 3 * experts * @sizeOf(lru_mod.ExpertDesc))));
        } else {
            const actual_resident = layout.weight_bytes + (layers * 3 * experts * @sizeOf(lru_mod.ExpertDesc)) + scratch_b;
            try std.testing.expect(admitted >= actual_resident);
        }
    }

    // Verify outer metal_exl3.Weights.bytesBudgeted includes the work buffer on top of nax bytesBudgeted.
    const MockEx = struct {
        pub const Pipelines = struct {};
        pub const ExpertDescriptor = extern struct { pad: [8]u64 = @splat(0) };
        pub const View = struct { buffer: MockMetal.Buffer, offset: usize };
        pub fn scratchBytes(k: usize, n: usize, r: usize) !usize {
            return try std.math.mul(usize, try std.math.mul(usize, r, @max(k, n)), 4);
        }
    };
    const Exl3Weights = @import("metal_exl3.zig").Weights(MockMetal, MockEx);
    const nax_mod = @import("metal_exl3_nax.zig");
    const rows: usize = 16;
    const expected_work = try Exl3Weights.workBytes(&c_lru, rows);
    const outer_stream = try Exl3Weights.bytesBudgeted(&reader, &c_lru, rows, min_pool + layout.max_expert_bytes);
    const inner_stream = try nax_mod.bytesBudgeted(&reader, &c_lru, rows, min_pool + layout.max_expert_bytes, &prob);
    try std.testing.expect(expected_work > 0);
    try std.testing.expectEqual(expected_work + inner_stream, outer_stream);
    const outer_res = try Exl3Weights.bytesBudgeted(&reader, &c_lru, rows, 0);
    const inner_res = try nax_mod.bytes(&reader, &c_lru, rows, &prob);
    try std.testing.expect(outer_res >= expected_work + inner_res);
}

test "Qwen4 EXL3 LRU suspend/resume enforces idle drain, preserves maps on failed purge, and rolls back failed resume" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const layers: usize = 2;
    const experts: usize = 256;
    const hidden: usize = 256;
    const inter: usize = 32;

    const FaultState = struct {
        var drain_err: ?anyerror = null;
        var ensure_idle_err: ?anyerror = null;
        var purge_err: ?anyerror = null;
        var fail_alloc_at: ?usize = null;
        var alloc_count: usize = 0;
        var drain_calls: usize = 0;
        var ensure_idle_calls: usize = 0;
        var purge_calls: usize = 0;
        var released_count: usize = 0;

        fn reset() void {
            drain_err = null;
            ensure_idle_err = null;
            purge_err = null;
            fail_alloc_at = null;
            alloc_count = 0;
            drain_calls = 0;
            ensure_idle_calls = 0;
            purge_calls = 0;
            released_count = 0;
        }
    };
    FaultState.reset();
    defer FaultState.reset();

    const FaultMetal = struct {
        pub const metal4 = struct {
            pub const enabled = true;
            pub fn ensureIdle() !void {
                FaultState.ensure_idle_calls += 1;
                if (FaultState.ensure_idle_err) |err| return err;
            }
            pub fn purgeDropped() !void {
                FaultState.purge_calls += 1;
                if (FaultState.purge_err) |err| return err;
            }
        };
        pub const ResourceOptions = MockMetal.ResourceOptions;
        pub const Buffer = MockMetal.Buffer;
        pub const Device = struct {
            a: std.mem.Allocator,
            pub fn bufferNoCopy(_: @This(), ptr: [*]u8, len: usize, _: u32) !Buffer {
                const idx = FaultState.alloc_count;
                FaultState.alloc_count += 1;
                if (FaultState.fail_alloc_at) |at| if (idx == at) return error.OutOfMemory;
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
                FaultState.released_count += 1;
                buf.deinit();
            }
            pub fn drain(_: *@This()) !void {
                FaultState.drain_calls += 1;
                if (FaultState.drain_err) |err| return err;
            }
        };
        pub const Gpu = struct { backend: *Backend, c: *const cfg.Config };
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try buildSynthExl3Shard(a, io, tmp.dir, layers, experts, hidden, inter);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var reader = try openSynthReader(a, io, dir);
    defer reader.close();

    var prob: cfg.Problem = .{};
    var c = try cfg.parse(a, synth_config_json, &prob);
    defer c.deinit();
    var c_lru = c;
    c_lru.intermediate = inter;
    const layout = try lru_mod.measureLayout(&reader, &c_lru, &prob);

    const LayerState = struct { slab: ?FaultMetal.Buffer, gate: FaultMetal.Buffer, up: FaultMetal.Buffer, down: FaultMetal.Buffer, nax_cb: u8 };
    const Lru = lru_mod.Cache(FaultMetal);
    var backend: FaultMetal.Backend = .{ .device = .{ .a = a } };
    var gpu: FaultMetal.Gpu = .{ .backend = &backend, .c = &c_lru };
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

    // Request a 2-chunk pool (just past 32 MiB) so we can test partial failure on chunk 1 during resume.
    var cache = try Lru.init(a, &reader, &gpu, layout, lru_mod.target_chunk_bytes + layout.max_expert_bytes, &layer_list, &prob);
    defer cache.deinit(a, &backend);
    try std.testing.expectEqual(@as(usize, 2), cache.chunks.len);

    var picks_data = [_]i32{ 2, 0 };
    const picks_buf: FaultMetal.Buffer = .{ .ptr = @ptrCast(&picks_data), .len = @sizeOf(@TypeOf(picks_data)) };
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);

    // A. Unsent work on command session refuses suspend and preserves all buffers/maps.
    FaultState.drain_err = error.MetalCommandUnsubmitted;
    try std.testing.expectError(error.MetalCommandUnsubmitted, cache.suspendChunks(&backend));
    try std.testing.expect(!cache.suspended);
    try std.testing.expect(cache.hasLiveChunks());
    try std.testing.expect(cache.hasLiveMaps());
    try std.testing.expectEqual(@as(usize, 0), FaultState.released_count);
    FaultState.drain_err = null;

    // B. Metal 4 timeout before release refuses suspend and preserves all buffers/maps.
    FaultState.ensure_idle_err = error.MetalCommandTimeout;
    try std.testing.expectError(error.MetalCommandTimeout, cache.suspendChunks(&backend));
    try std.testing.expect(!cache.suspended);
    try std.testing.expect(cache.hasLiveChunks());
    try std.testing.expect(cache.hasLiveMaps());
    try std.testing.expectEqual(@as(usize, 0), FaultState.released_count);
    FaultState.ensure_idle_err = null;

    // C. Purge failure after release marks suspended, refuses ensureActive, and keeps maps mapped (no UAF).
    FaultState.purge_err = error.MetalCommandIncomplete;
    try std.testing.expectError(error.MetalCommandIncomplete, cache.suspendChunks(&backend));
    try std.testing.expect(cache.suspended);
    try std.testing.expect(!cache.hasLiveChunks());
    try std.testing.expect(cache.hasLiveMaps());
    try std.testing.expectEqual(@as(usize, 2), FaultState.released_count);
    try std.testing.expectError(error.Qwen4MemoryBudget, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts));
    // Resume while purge is still unproved refuses without overwriting retained maps.
    try std.testing.expectError(error.MetalCommandIncomplete, cache.resumeChunks(gpu.backend.device, &backend));
    try std.testing.expect(cache.suspended);
    try std.testing.expect(cache.hasLiveMaps());

    // Once GPU finishes, retry suspendChunks purges and unmaps without double-releasing buffers.
    FaultState.purge_err = null;
    try cache.suspendChunks(&backend);
    try std.testing.expect(cache.suspended);
    try std.testing.expect(!cache.hasLiveChunks());
    try std.testing.expect(!cache.hasLiveMaps());
    try std.testing.expectEqual(@as(usize, 2), FaultState.released_count);

    // D. Failed resume partway through (chunk 0 succeeds, chunk 1 fails) rolls back chunk 0 cleanly.
    FaultState.alloc_count = 0;
    FaultState.fail_alloc_at = 1;
    try std.testing.expectError(error.OutOfMemory, cache.resumeChunks(gpu.backend.device, &backend));
    try std.testing.expect(cache.suspended);
    try std.testing.expect(!cache.hasLiveChunks());
    try std.testing.expect(!cache.hasLiveMaps());
    try std.testing.expectEqual(@as(usize, 3), FaultState.released_count);
    try std.testing.expectError(error.Qwen4MemoryBudget, cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts));

    // E. Retry resume succeeds cleanly and reloads exact repacked expert weights.
    FaultState.fail_alloc_at = null;
    try cache.resumeChunks(gpu.backend.device, &backend);
    try std.testing.expect(!cache.suspended);
    try std.testing.expect(cache.hasLiveChunks());
    try std.testing.expect(cache.hasLiveMaps());
    try cache.ensureActive(0, layer_list.items[0].gate, layer_list.items[0].up, layer_list.items[0].down, picks_buf, 0, 2, experts);
    const dg0: [*]const lru_mod.ExpertDesc = @ptrCast(@alignCast(layer_list.items[0].gate.contents()));
    try expectRepackParity(a, &reader, "model.language_model.layers.0.mlp.experts.2.gate_proj.trellis", dg0[2], hidden, inter);
}
