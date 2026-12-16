//! Host runtime tests for HC-Cascade v4.0 discovery, 1.00x KV/GDN state, phase-gating, and Stock bit-exactness.
const std = @import("std");
const cfg = @import("config.zig");
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_adp = @import("hc_cascade_adapter.zig");
const cascade_w = @import("hc_cascade_weights.zig");
const engine_mod = @import("engine.zig");
const lanes_mod = @import("lanes_adapter.zig");
const native_host = @import("native_host.zig");
const reader_fixture = @import("reader_fixture.zig");
const support = @import("engine_test.zig");
const lanes_fixture = @import("lanes_adapter_test.zig");
const L = @import("core").lanes;
const Api = @import("core").api;

const t = std.testing;
const a = t.allocator;

fn writeSyntheticCascadeSidecar(
    dir: std.Io.Dir,
    io: std.Io,
    sub_path: []const u8,
    adp: cascade_cfg.Adapter,
    prec: cascade_adp.Precision,
    inject_nan: bool,
) !cascade_adp.Digest {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const Item = struct { name: []u8, dt: cascade_adp.TensorDType, shape: [4]usize, rank: usize, bytes: []u8 };
    const Collector = struct {
        mem: std.mem.Allocator,
        items: std.ArrayList(Item) = .empty,
        seed: usize = 1,
        inject_nan: bool,

        pub fn visit(self: *@This(), name: []const u8, dt: cascade_adp.TensorDType, shape: []const usize) !void {
            var elems: usize = 1;
            for (shape) |d| elems *= d;
            const bpe = dt.byteSize();
            const raw = try self.mem.alloc(u8, elems * bpe);
            for (0..elems) |i| {
                const vi: i32 = @as(i32, @intCast((i * 17 + self.seed * 11 + 5) % 19)) - 9;
                var val: f32 = @as(f32, @floatFromInt(vi)) * 0.03125;
                if (self.inject_nan and self.seed == 1 and i == 0) val = std.math.nan(f32);
                if (dt == .f32) {
                    std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(val), .little);
                } else {
                    const bits: u32 = @bitCast(val);
                    const h: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], h, .little);
                }
            }
            var sh: [4]usize = @splat(1);
            @memcpy(sh[0..shape.len], shape);
            try self.items.append(self.mem, .{
                .name = try self.mem.dupe(u8, name),
                .dt = dt,
                .shape = sh,
                .rank = shape.len,
                .bytes = raw,
            });
            self.seed += 1;
        }
    };
    var col: Collector = .{ .mem = mem, .inject_nan = inject_nan };
    try cascade_adp.expected(adp, prec, &col);
    var hdr: std.Io.Writer.Allocating = .init(mem);
    try hdr.writer.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    var at: usize = 0;
    for (col.items.items) |it| {
        const dt_s: []const u8 = if (it.dt == .f32) "F32" else "BF16";
        try hdr.writer.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ it.name, dt_s });
        for (it.shape[0..it.rank], 0..) |d, j| try hdr.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try hdr.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + it.bytes.len });
        at += it.bytes.len;
    }
    try hdr.writer.writeAll("}");
    const h = hdr.written();
    const img = try mem.alloc(u8, 8 + h.len + at);
    std.mem.writeInt(u64, img[0..8], h.len, .little);
    @memcpy(img[8..][0..h.len], h);
    var cur: usize = 8 + h.len;
    for (col.items.items) |it| {
        @memcpy(img[cur..][0..it.bytes.len], it.bytes);
        cur += it.bytes.len;
    }
    if (std.fs.path.dirname(sub_path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = img });
    return cascade_adp.digest(img);
}

fn buildMoeConfigJson(mem: std.mem.Allocator, hidden: usize, with_cascade_block: bool, phase_gated: bool) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(mem);
    try w.writer.print(
        \\{{"model_type":"qwen4_moe","hidden_size":{d},"vocab_size":64,"num_hidden_layers":40,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"norm_topk_prob":true,"max_position_embeddings":64,"rms_norm_eps":1e-6,"num_attention_heads":1,
        \\"num_key_value_heads":1,"head_dim":256,"linear_num_key_heads":1,"linear_num_value_heads":1,
        \\"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hc_count":4,
        \\"hc_lowrank":64,"indexer_n_heads":1,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":8,
        \\"indexer_compress_ratio":4,"rope_parameters":{{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.25}},
        \\"eos_token_id":2,"hidden_act":"silu","attention_bias":false,"output_gate_type":"sigmoid","layer_types":[
    , .{hidden});
    for (0..40) |i| {
        const kind: []const u8 = if ((i + 1) % 4 == 0) "indexed_attention" else "linear_attention";
        try w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", kind });
    }
    try w.writer.writeAll("]");
    if (with_cascade_block) {
        try w.writer.print(
            \\,"hc_cascade":{{"version":"hc-cascade-v4.0","num_hidden_layers":40,"hidden_size":{d},"hc_count":4,
            \\"num_experts":256,"top_k":8,"router_refine_start":12,"router_refine_end":40,"hop2_start":12,"hop2_end":28,
            \\"router_refine_rank":4,"router_max_logit_delta":2.0,"hop2_query_rank":4,"hop2_router_rank":4,
            \\"hop2_out_rank":4,"hop2_target_lanes":[2,3],"phase_gated":{s},
            \\"think_start_token_id":10,"think_end_token_id":11,
            \\"sidecar_fp32":"hc_cascade/hc_cascade_v40_qwen4_35b_fp32.safetensors",
            \\"sidecar_bf16":"hc_cascade/hc_cascade_v40_qwen4_35b_bf16.safetensors"}}
        , .{ hidden, if (phase_gated) "true" else "false" });
    }
    try w.writer.writeAll("}");
    return w.written();
}

const Model = @import("model.zig").Model(support.B);
const Arena = @import("arena.zig").Arena(support.B);
const Tensor = Arena.Tensor;

const CascadeMockG = struct {
    pub const Storage = support.B;
    pub const kind: @import("native_admission.zig").Backend = .metal;
    b: *support.B,
    cascade_loaded: usize = 0,
    rr_calls: usize = 0,
    hop2_query_calls: usize = 0,
    hop2_route_calls: usize = 0,
    hop2_inject_calls: usize = 0,
    routed_with_shared_calls: usize = 0,
    routed_only_calls: usize = 0,
    delta_slots: [64]u32 = @splat(0),
    indexed_slots: [64]u32 = @splat(0),
    last_masks: [32]u32 = @splat(0),
    last_mask_len: usize = 0,

    pub const hc_cascade_ops = struct {
        fn recordMasks(g: *CascadeMockG, mask_t: Tensor) void {
            const n = @min(mask_t.rows, g.last_masks.len);
            const raw = mask_t.buffer[mask_t.offset..][0 .. n * 4];
            for (0..n) |i| g.last_masks[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            g.last_mask_len = n;
        }
        pub fn routerRefine(g: *CascadeMockG, _: anytype, _: usize, _: Tensor, _: Tensor, mask_t: Tensor, _: Tensor, _: Tensor) !void {
            g.rr_calls += 1;
            recordMasks(g, mask_t);
        }
        pub fn hop2Query(g: *CascadeMockG, _: anytype, _: usize, _: Tensor, mask_t: Tensor, _: Tensor, _: Tensor, _: Tensor, q_hop2: Tensor) !void {
            g.hop2_query_calls += 1;
            recordMasks(g, mask_t);
            @memset(q_hop2.buffer[q_hop2.offset..][0..try q_hop2.bytes()], 0);
        }
        pub fn hop2Route(g: *CascadeMockG, _: anytype, _: usize, _: Tensor, _: Tensor, _: Tensor, picks: Tensor, weights: Tensor) !void {
            g.hop2_route_calls += 1;
            @memset(picks.buffer[picks.offset..][0..try picks.bytes()], 0);
            @memset(weights.buffer[weights.offset..][0..try weights.bytes()], 0);
        }
        pub fn hop2Inject(g: *CascadeMockG, _: anytype, _: usize, _: Tensor, _: Tensor, mask_t: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {
            g.hop2_inject_calls += 1;
            recordMasks(g, mask_t);
        }
    };

    pub fn usesBf16Moe(_: anytype, _: *const cfg.Config) bool {
        return true;
    }
    pub fn bf16MoeBytes(_: anytype, _: *const cfg.Config, _: *cfg.Problem) !usize {
        return 0;
    }
    pub fn loadBf16Moe(_: *@This(), _: std.mem.Allocator, _: anytype, _: *cfg.Problem) !void {}
    pub fn loadHcCascade(g: *@This(), _: std.mem.Allocator) !void {
        g.cascade_loaded += 1;
    }
    pub fn deinitDrained(_: *@This()) void {}
    pub fn begin(_: *@This()) !void {}
    pub fn submit(_: *@This()) !void {}
    pub fn discard(_: *@This()) void {}
    fn zero(x: Tensor) !void {
        @memset(x.buffer[x.offset..][0..try x.bytes()], 0);
    }
    pub fn project(_: *@This(), _: Model.Matrix, _: Tensor, y: Tensor) !void {
        try zero(y);
    }
    pub fn hcNorm(_: *@This(), _: Model.Norm, _: Tensor, _: Tensor, y: Tensor, _: f32) !void {
        try zero(y);
    }
    pub fn hcActivation(_: *@This(), _: Tensor, y: Tensor, _: usize, _: bool) !void {
        try zero(y);
    }
    pub fn hcMix(_: *@This(), _: Tensor, _: Tensor, y: Tensor, _: Tensor) !void {
        try zero(y);
    }
    pub fn writeback(_: *@This(), _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn swiglu(_: *@This(), _: Tensor, _: Tensor, y: Tensor) !void {
        try zero(y);
    }
    pub fn expertsForward(g: *@This(), _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, y: Tensor) !void {
        g.routed_with_shared_calls += 1;
        try zero(y);
    }
    pub fn expertsRoutedOnly(g: *@This(), _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, y: Tensor) !void {
        g.routed_only_calls += 1;
        try zero(y);
    }
    pub fn delta(g: *@This(), _: Model.Linear, _: anytype, slot: usize, _: Tensor, y: Tensor, _: Tensor) !void {
        g.delta_slots[slot] += 1;
        try zero(y);
    }
    pub fn indexed(g: *@This(), _: *Arena, _: Model.Indexed, _: anytype, slot: usize, _: Tensor, y: Tensor) !void {
        g.indexed_slots[slot] += 1;
        try zero(y);
    }
    pub fn ple(_: *@This(), _: *Arena, _: Model.Ple, _: anytype, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    fn resetCounts(g: *@This()) void {
        g.rr_calls = 0;
        g.hop2_query_calls = 0;
        g.hop2_route_calls = 0;
        g.hop2_inject_calls = 0;
        g.routed_with_shared_calls = 0;
        g.routed_only_calls = 0;
        g.delta_slots = @splat(0);
        g.indexed_slots = @splat(0);
    }
};

const CascadeMockLoader = struct {
    pub fn load(_: @This(), _: std.mem.Allocator, b: *support.B, _: *const cfg.Config, _: *cfg.Problem) !CascadeMockG {
        return .{ .b = b };
    }
};

test "HC-Cascade v4.0 discovery: explicit file/dir/off, auto-detect, BF16->FP32 promotion, and error refusals" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const small_adp: cascade_cfg.Adapter = .{
        .hidden_size = 256,
        .router_refine_rank = 4,
        .hop2_query_rank = 4,
        .hop2_router_rank = 4,
        .hop2_out_rank = 4,
        .think_start_id = 10,
        .think_end_id = 11,
    };
    const d_bf16 = try writeSyntheticCascadeSidecar(tmp.dir, std.testing.io, "hc_cascade/hc_cascade_v40_qwen4_35b_bf16.safetensors", small_adp, .bf16_mixed, false);
    const d_fp32 = try writeSyntheticCascadeSidecar(tmp.dir, std.testing.io, "hc_cascade/hc_cascade_v40_qwen4_35b_fp32.safetensors", small_adp, .fp32, false);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hc_cascade/config.json",
        .data = "{\"version\":\"hc-cascade-v4.0\",\"hidden_size\":256,\"router_refine_rank\":4,\"hop2_query_rank\":4,\"hop2_router_rank\":4,\"hop2_out_rank\":4,\"think_start_token_id\":10,\"think_end_token_id\":11}",
    });

    // 1. Auto-detect from `<model_dir>/hc_cascade/` (without root config block) prefers FP32 over BF16.
    const raw_cfg = try buildMoeConfigJson(mem, 256, false, true);
    var p: cfg.Problem = .{};
    var c_plain = try cfg.parse(a, raw_cfg, &p);
    defer c_plain.deinit();
    var disc_auto = (try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, null)).?;
    defer disc_auto.deinit(a);
    try t.expect(std.mem.endsWith(u8, disc_auto.safetensors_path, "hc_cascade_v40_qwen4_35b_fp32.safetensors"));

    // 2. Explicit `"off"` and `"none"` disable auto-detection cleanly.
    try t.expect((try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, "off")) == null);
    try t.expect((try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, "NONE")) == null);

    // 3. Explicit directory and explicit BF16 file both resolve cleanly and promote BF16 -> FP32 with tanh pre-folding.
    const sub_dir = try std.fs.path.join(mem, &.{ dir_path, "hc_cascade" });
    var disc_dir = (try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, sub_dir)).?;
    defer disc_dir.deinit(a);
    try t.expect(std.mem.endsWith(u8, disc_dir.safetensors_path, "fp32.safetensors"));

    const bf16_file = try std.fs.path.join(mem, &.{ dir_path, "hc_cascade/hc_cascade_v40_qwen4_35b_bf16.safetensors" });
    var disc_file = (try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, bf16_file)).?;
    defer disc_file.deinit(a);
    try t.expectEqualStrings(bf16_file, disc_file.safetensors_path);

    for ([_]struct { path: []const u8, prec: cascade_adp.Precision, dig: cascade_adp.Digest }{
        .{ .path = disc_auto.safetensors_path, .prec = .fp32, .dig = d_fp32 },
        .{ .path = bf16_file, .prec = .bf16_mixed, .dig = d_bf16 },
    }) |item| {
        var raw = try cascade_w.loadRaw(a, std.testing.io, item.path, small_adp);
        defer raw.deinit();
        try t.expectEqual(item.prec, raw.precision);
        try t.expectEqualSlices(u8, &item.dig, &raw.digest);
        var b: support.B = .{};
        var dw = try cascade_w.DeviceWeights(support.B).load(a, std.testing.io, &b, item.path, small_adp);
        defer {
            dw.deinitDrained(&b);
            t.expectEqual(@as(usize, 0), b.held) catch unreachable;
        }
        try t.expectEqual(try cascade_w.deviceBytes(small_adp), dw.layout.bytes);
        const gt: [*]const f32 = @ptrCast(@alignCast(dw.buffer[dw.layout.hop2s[0].g_hop2_tanh.offset..].ptr));
        for (raw.hop2s[0].g_hop2, 0..) |v, i| try t.expectApproxEqAbs(std.math.tanh(v), gt[i], 1e-6);
    }

    // 4. Error handling: missing file, corrupt file, NaN weight, and escaping relative path in config.json.
    try t.expectError(error.HcCascadeSidecarMissing, cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, "/nonexistent/hc_cascade.safetensors"));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "corrupt.safetensors", .data = "not-safetensors" });
    const corrupt = try std.fs.path.join(mem, &.{ dir_path, "corrupt.safetensors" });
    try t.expectError(error.BadHcCascadeSidecar, cascade_w.loadRaw(a, std.testing.io, corrupt, small_adp));

    _ = try writeSyntheticCascadeSidecar(tmp.dir, std.testing.io, "nan.safetensors", small_adp, .fp32, true);
    const nan_path = try std.fs.path.join(mem, &.{ dir_path, "nan.safetensors" });
    try t.expectError(error.NonfiniteCascadeWeight, cascade_w.loadRaw(a, std.testing.io, nan_path, small_adp));

    const blk_cfg = try buildMoeConfigJson(mem, 256, true, true);
    const evil_cfg = try std.mem.replaceOwned(u8, mem, blk_cfg, "hc_cascade/hc_cascade_v40_qwen4_35b_fp32.safetensors", "../outside.safetensors");
    var c_evil = try cfg.parse(a, evil_cfg, &p);
    defer c_evil.deinit();
    try t.expectError(error.BadHcCascadeSidecar, cascade_w.discover(a, std.testing.io, dir_path, c_evil.root, null));

    // 5. Explicit file beside base config.json succeeds; sibling <stem>.json takes priority.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = raw_cfg });
    _ = try writeSyntheticCascadeSidecar(tmp.dir, std.testing.io, "standalone.safetensors", small_adp, .bf16_mixed, false);
    const standalone = try std.fs.path.join(mem, &.{ dir_path, "standalone.safetensors" });
    var disc_beside_base = (try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, standalone)).?;
    defer disc_beside_base.deinit(a);
    try t.expectEqualStrings(standalone, disc_beside_base.safetensors_path);
    try t.expectEqual(@as(usize, 2048), disc_beside_base.adapter.hidden_size);

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "standalone.json",
        .data = "{\"version\":\"hc-cascade-v4.0\",\"hidden_size\":256,\"router_refine_rank\":4,\"hop2_query_rank\":4,\"hop2_router_rank\":4,\"hop2_out_rank\":4,\"phase_gated\":false}",
    });
    var disc_sib = (try cascade_w.discover(a, std.testing.io, dir_path, c_plain.root, standalone)).?;
    defer disc_sib.deinit(a);
    try t.expectEqual(@as(usize, 256), disc_sib.adapter.hidden_size);
    try t.expectEqual(false, disc_sib.adapter.phase_gated);

    // 6. Root config.json["hc_cascade"] phase_gated & think IDs are preserved when hc_cascade/config.json omits them.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hc_cascade/config.json",
        .data = "{\"version\":\"hc-cascade-v4.0\",\"hidden_size\":256,\"router_refine_rank\":4,\"hop2_query_rank\":4,\"hop2_router_rank\":4,\"hop2_out_rank\":4}",
    });
    const uni_blk = try buildMoeConfigJson(mem, 256, true, false);
    var c_uni = try cfg.parse(a, uni_blk, &p);
    defer c_uni.deinit();
    var disc_merge = (try cascade_w.discover(a, std.testing.io, dir_path, c_uni.root, null)).?;
    defer disc_merge.deinit(a);
    try t.expectEqual(false, disc_merge.adapter.phase_gated);
    try t.expectEqual(@as(?u32, 10), disc_merge.adapter.think_start_id);
    try t.expectEqual(@as(?u32, 11), disc_merge.adapter.think_end_id);

    // 7. Unsupported safetensors dtype (F16) reports UnexpectedDType instead of MissingTensor.
    const f16_raw = try tmp.dir.readFileAlloc(std.testing.io, "standalone.safetensors", mem, .limited(16 << 20));
    const f16_patched = try std.mem.replaceOwned(u8, mem, f16_raw, "\"BF16\"", "\"F16\" ");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "bad_f16.safetensors", .data = f16_patched });
    const f16_path = try std.fs.path.join(mem, &.{ dir_path, "bad_f16.safetensors" });
    try t.expectError(error.UnexpectedDType, cascade_w.loadRaw(a, std.testing.io, f16_path, small_adp));
}

test "HC-Cascade v4.0 runtime: strict 1.00x KV/GDN, phase-gated Stock fast-path, mixed batch, verify rollback, uniform" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const adp: cascade_cfg.Adapter = .{
        .hidden_size = 256,
        .router_refine_rank = 4,
        .hop2_query_rank = 4,
        .hop2_router_rank = 4,
        .hop2_out_rank = 4,
        .think_start_id = 10,
        .think_end_id = 11,
    };
    const cfg_text = try buildMoeConfigJson(mem, 256, true, true);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_text });
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, cfg_text, &p);
    defer c.deinit();
    try reader_fixture.write(tmp, mem, &c, false);

    // 1. Missing sidecar refuses cleanly before allocation.
    const E = engine_mod.Engine(CascadeMockG);
    var b: support.B = .{};
    const opts: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 8, .streams = 2, .budget = std.math.maxInt(u64) };
    try t.expectError(error.UnsupportedQwen4, E.open(a, std.testing.io, path, &b, opts, &p, CascadeMockLoader{}));
    try t.expectEqualStrings("hc_cascade sidecar missing", p.name());
    try t.expectEqual(@as(usize, 0), b.held);

    // Write valid 200-tensor BF16-mixed sidecar.
    _ = try writeSyntheticCascadeSidecar(tmp.dir, std.testing.io, "hc_cascade/hc_cascade_v40_qwen4_35b_bf16.safetensors", adp, .bf16_mixed, false);

    // 2. Non-Metal backend refuses cleanly; `--hc-cascade off` opens Stock with 0 cascade loads.
    const PlainE = engine_mod.Engine(support.G);
    try t.expectError(error.UnsupportedQwen4, PlainE.open(a, std.testing.io, path, &b, opts, &p, support.Loader{}));
    try t.expectEqualStrings("hc_cascade requires Metal backend", p.name());

    var opts_off = opts;
    opts_off.hc_cascade = "off";
    const e_off = try E.open(a, std.testing.io, path, &b, opts_off, &p, CascadeMockLoader{});
    const A = lanes_mod.Adapter(E, lanes_fixture.D, L);
    var d_off: lanes_fixture.D = .{};
    var a_off = try A.init(a, e_off, &d_off);
    const key_stock = a_off.key;
    const stock_state_bytes = e_off.plan.state;
    try t.expect(e_off.hc_cascade == null and e_off.gpu.cascade_loaded == 0);
    a_off.deinitDrained();
    try e_off.close();

    // 3. Phase-gated HC-Cascade v4.0: strict 1.00x KV/GDN state (exact 40 slots, exact stock_state_bytes!).
    const e_pg = try E.open(a, std.testing.io, path, &b, opts, &p, CascadeMockLoader{});
    defer {
        e_pg.close() catch unreachable;
        t.expectEqual(@as(usize, 0), b.held) catch unreachable;
    }
    try t.expect(e_pg.hc_cascade != null and e_pg.gpu.cascade_loaded == 1);
    try t.expectEqual(@as(usize, 40), e_pg.slots[0].state.layers());
    try t.expectEqual(stock_state_bytes, e_pg.plan.state);

    var d_pg: lanes_fixture.D = .{};
    var a_pg = try A.init(a, e_pg, &d_pg);
    defer a_pg.deinitDrained();
    try t.expect(!std.mem.eql(u8, &key_stock, &a_pg.key));
    const be = a_pg.backend();

    // 3a. Prefill ending in `<think>` runs exact Stock fast-path (0 cascade calls, 40 base layers once each).
    var s_think = try L.Stream.init(a, .{ .id = "think", .prompt = &.{ 1, 10, 5 }, .max_new = 8 });
    defer s_think.deinit(a);
    try be.prefill(&s_think);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.hop2_query_calls);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.routed_only_calls);
    for (0..40) |li| try t.expectEqual(@as(u32, 1), e_pg.gpu.delta_slots[li] + e_pg.gpu.indexed_slots[li]);

    // 3b. Decode inside `<think>` runs 28 router refinements + 16 Hop-2 routed-only cascades (still 1x GDN/QSA!).
    e_pg.gpu.resetCounts();
    _ = try be.queue(&s_think, .{ .value = 20 }, 4);
    try t.expectEqual(@as(usize, 28), e_pg.gpu.rr_calls);
    try t.expectEqual(@as(usize, 16), e_pg.gpu.hop2_query_calls);
    try t.expectEqual(@as(usize, 16), e_pg.gpu.hop2_route_calls);
    try t.expectEqual(@as(usize, 16), e_pg.gpu.routed_only_calls);
    try t.expectEqual(@as(usize, 16), e_pg.gpu.hop2_inject_calls);
    try t.expectEqual(@as(usize, 40), e_pg.gpu.routed_with_shared_calls);
    try t.expect(e_pg.scratch.peak <= e_pg.plan.scratch);
    for (0..40) |li| try t.expectEqual(@as(u32, 1), e_pg.gpu.delta_slots[li] + e_pg.gpu.indexed_slots[li]);

    // 3c. Mixed concurrent batch: s_think (in_think=true) + s_ans (non-thinking) -> phase_mask = [1, 0].
    var s_ans = try L.Stream.init(a, .{ .id = "ans", .prompt = &.{ 1, 10, 11, 6 }, .max_new = 8 });
    defer s_ans.deinit(a);
    e_pg.gpu.resetCounts();
    try be.prefill(&s_ans);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);
    // Non-thinking decode runs Stock fast-path (0 cascade calls).
    _ = try be.queue(&s_ans, .{ .value = 21 }, 5);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);

    // Joint verify across both streams + `</think>` crossing on s_think: masks = [1, 0, 0, 0].
    e_pg.gpu.resetCounts();
    const pos_t = [_]u64{ 5, 6, 7 };
    const pos_a = [_]u64{6};
    var out_t_s: [3]u32 = undefined;
    var out_t_d: [2]u32 = undefined;
    var out_a_s: [1]u32 = undefined;
    var out_a_d: [0]u32 = undefined;
    const wins = [_]L.backend.Window{
        .{ .stream = &s_think, .pending = 22, .tokens = &.{ 11, 30 }, .positions = &pos_t, .held = 0, .parents = null },
        .{ .stream = &s_ans, .pending = 23, .tokens = &.{}, .positions = &pos_a, .held = 0, .parents = null },
    };
    var ver = [_]L.backend.Verified{
        .{ .sampled = &out_t_s, .drafts = &out_t_d, .rows = &.{} },
        .{ .sampled = &out_a_s, .drafts = &out_a_d, .rows = &.{} },
    };
    try be.verify(&wins, &ver);
    try t.expectEqual(@as(usize, 28), e_pg.gpu.rr_calls);
    try t.expectEqual(@as(usize, 4), e_pg.gpu.last_mask_len);
    try t.expectEqualSlices(u32, &.{ 1, 0, 0, 0 }, e_pg.gpu.last_masks[0..4]);
    // Partial keep(1) on s_think rolls back `</think>`, keeping s_think active.
    const paths = [_][]const u32{ &.{0}, &.{0} };
    try be.keep(&wins, &paths);
    e_pg.gpu.resetCounts();
    _ = try be.queue(&s_think, .{ .value = 11 }, 6); // `</think>` closes thinking -> Stock fast-path!
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);
    _ = try be.queue(&s_think, .{ .value = 31 }, 7); // Post-`</think>` answer -> Stock fast-path!
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);
    be.release(&s_think);
    be.release(&s_ans);

    // 3d. Snapshot restore rebuilds `slot.phase.in_think` from restored prefix tokens (both active & non-think).
    var s_snap_src = try L.Stream.init(a, .{ .id = "snap_src", .prompt = &.{ 1, 10, 5, 6 }, .max_new = 8 });
    defer s_snap_src.deinit(a);
    try be.prefill(&s_snap_src);
    const snap_lane = try a_pg.find(&s_snap_src);
    var snap_think = try A.Snap.open(a, &snap_lane.slot.?.state, a_pg.key, std.math.maxInt(u64));
    defer snap_think.close() catch unreachable;
    try snap_think.captureWithLogits(&snap_lane.slot.?.state, a_pg.key, a_pg.last(snap_lane));
    be.release(&s_snap_src);
    var s_resumed = try L.Stream.init(a, .{ .id = "resumed", .prompt = &.{ 1, 10, 5, 6 }, .max_new = 8, .reuse = .{ .at = 4, .saved = &snap_think } });
    defer s_resumed.deinit(a);
    try be.prefill(&s_resumed);
    try t.expectEqual(@as(u32, 4), s_resumed.cached);
    e_pg.gpu.resetCounts();
    _ = try be.queue(&s_resumed, .{ .value = 25 }, 5);
    try t.expectEqual(@as(usize, 28), e_pg.gpu.rr_calls);
    try t.expectEqual(@as(usize, 16), e_pg.gpu.hop2_inject_calls);
    be.release(&s_resumed);

    // 3e. Restoring a non-thinking prefix keeps `in_think = false` (Stock fast-path on first decode).
    var s_nt_src = try L.Stream.init(a, .{ .id = "nt_src", .prompt = &.{ 1, 10, 11, 6 }, .max_new = 8 });
    defer s_nt_src.deinit(a);
    try be.prefill(&s_nt_src);
    const nt_lane = try a_pg.find(&s_nt_src);
    var snap_nt = try A.Snap.open(a, &nt_lane.slot.?.state, a_pg.key, std.math.maxInt(u64));
    defer snap_nt.close() catch unreachable;
    try snap_nt.captureWithLogits(&nt_lane.slot.?.state, a_pg.key, a_pg.last(nt_lane));
    be.release(&s_nt_src);
    var s_nt_res = try L.Stream.init(a, .{ .id = "nt_res", .prompt = &.{ 1, 10, 11, 6 }, .max_new = 8, .reuse = .{ .at = 4, .saved = &snap_nt } });
    defer s_nt_res.deinit(a);
    try be.prefill(&s_nt_res);
    e_pg.gpu.resetCounts();
    _ = try be.queue(&s_nt_res, .{ .value = 25 }, 5);
    try t.expectEqual(@as(usize, 0), e_pg.gpu.rr_calls);
    be.release(&s_nt_res);

    // 4. Uniform mode override (`hc_cascade_phase_gated = false`) runs cascade on prefill too.
    var opts_uni = opts;
    opts_uni.hc_cascade_phase_gated = false;
    const e_uni = try E.open(a, std.testing.io, path, &b, opts_uni, &p, CascadeMockLoader{});
    defer e_uni.close() catch unreachable;
    var d_uni: lanes_fixture.D = .{};
    var a_uni = try A.init(a, e_uni, &d_uni);
    defer a_uni.deinitDrained();
    try t.expect(!std.mem.eql(u8, &a_pg.key, &a_uni.key));
    var s_uni = try L.Stream.init(a, .{ .id = "uni", .prompt = &.{ 1, 5 }, .max_new = 4 });
    defer s_uni.deinit(a);
    try a_uni.backend().prefill(&s_uni);
    try t.expectEqual(@as(usize, 28), e_uni.gpu.rr_calls);
    try t.expectEqual(@as(usize, 16), e_uni.gpu.hop2_inject_calls);
    a_uni.backend().release(&s_uni);

    // 5. Native host refusal checks mutual exclusion, whitespace trimming, mode flags, and backend gate.
    const bad_cuda: Api.Open = .{ .dir = "d", .model_type = "qwen4_moe", .hc_cascade = "  adapter.safetensors  " };
    try t.expect(native_host.refusalFor(bad_cuda, .cuda) != null);
    try t.expect(native_host.refusalFor(bad_cuda, .metal) == null);
    const bad_mode: Api.Open = .{ .dir = "d", .model_type = "qwen4_moe", .hc_cascade_phase_gated = false };
    try t.expect(native_host.refusalFor(bad_mode, .cuda) != null);
    try t.expect(native_host.refusalFor(bad_mode, .metal) == null);
    const off_ws: Api.Open = .{ .dir = "d", .model_type = "qwen4_moe", .hc_cascade = " off " };
    try t.expect(native_host.refusalFor(off_ws, .cuda) == null);
    const bad_combo: Api.Open = .{ .dir = "d", .model_type = "qwen4_moe", .hc_cascade = "adapter.safetensors", .loops = 2 };
    try t.expect(native_host.refusalFor(bad_combo, .metal) != null);
}

test "Qwen4 prompt rows (975-M1): a prefill window over the state window runs state-window passes without last-only" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg_text = try buildMoeConfigJson(mem, 256, false, false);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_text });
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, cfg_text, &p);
    defer c.deinit();
    try reader_fixture.write(tmp, mem, &c, false);
    // Metal without final-state-only kernels (pre-M5): an opted-in 32-row prefill over the 16-row serving window
    const E = engine_mod.Engine(CascadeMockG);
    var b: support.B = .{};
    const opts: @import("native_admission.zig").Options = .{ .capacity = 64, .window = 16, .prefill_window = 32, .streams = 1, .budget = std.math.maxInt(u64), .hc_cascade = "off" };
    const e = try E.open(a, std.testing.io, path, &b, opts, &p, CascadeMockLoader{});
    defer e.close() catch unreachable;
    try t.expect(!@import("prompt_rows.zig").lastOnly(e, true));
    try t.expectEqual(@as(usize, 16), @import("prompt_rows.zig").rows(e));
    const A = lanes_mod.Adapter(E, lanes_fixture.D, L);
    var d: lanes_fixture.D = .{};
    var ad = try A.init(a, e, &d);
    defer ad.deinitDrained();
    const prompt: [40]u32 = @splat(5);
    var s = try L.Stream.init(a, .{ .id = "wide", .prompt = &prompt, .max_new = 4 });
    defer s.deinit(a);
    try ad.backend().prefill(&s); // a 32-row pass is refused here: Qwen4BatchWindow, then Qwen4StateCapacity
    const state = &(try ad.find(&s)).slot.?.state;
    try t.expectEqual(@as(usize, 40), state.pos);
    try state.canBeginMode(16, false);
    try t.expectError(error.Qwen4StateCapacity, state.canBeginMode(17, false)); // the frames hold 16 rows a pass
}
