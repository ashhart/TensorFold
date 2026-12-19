//! Host runtime tests for Loop4-HC v3.0 config, weights, multi-pass state layout, forward and Prompt-Split forking.
const std = @import("std");
const cfg = @import("config.zig");
const loop_cfg = @import("loop4hc_config.zig");
const loop_adp = @import("loop4hc_adapter.zig");
const loop_w = @import("loop4hc_weights.zig");
const state_layout = @import("state_layout.zig");
const state_mod = @import("state.zig");
const snapshot_mod = @import("snapshot.zig");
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

fn writeSyntheticSidecar(dir: std.Io.Dir, io: std.Io, sub_path: []const u8, adp: loop_cfg.Adapter, prec: loop_adp.Precision, inject_nan: bool) !loop_adp.Digest {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const Item = struct { name: []u8, dt: loop_adp.TensorDType, shape: [4]usize, rank: usize, bytes: []u8 };
    const Collector = struct {
        mem: std.mem.Allocator,
        items: std.ArrayList(Item) = .empty,
        seed: usize = 1,
        inject_nan: bool,

        pub fn visit(self: *@This(), name: []const u8, dt: loop_adp.TensorDType, shape: []const usize) !void {
            var elems: usize = 1;
            for (shape) |d| elems *= d;
            const bpe: usize = if (dt == .f32) 4 else 2;
            const raw = try self.mem.alloc(u8, elems * bpe);
            for (0..elems) |i| {
                const v_i: i32 = @as(i32, @intCast((i * 19 + self.seed * 7 + 3) % 17)) - 8;
                var val: f32 = @as(f32, @floatFromInt(v_i)) * 0.0625;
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
    try loop_adp.expected(adp, prec, &col);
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
    return loop_adp.digest(img);
}

fn buildLoopConfigJson(mem: std.mem.Allocator, hidden: usize, with_loop_block: bool, prompt_split: bool, omega: f32, passes: usize) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(mem);
    try w.writer.print(
        \\{{"model_type":"qwen4","hidden_size":{d},"vocab_size":64,"num_hidden_layers":40,"intermediate_size":64,
        \\"max_position_embeddings":64,"rms_norm_eps":1e-6,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":256,
        \\"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"hc_count":4,"hc_lowrank":64,"indexer_n_heads":1,"indexer_kv_heads":1,
        \\"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":4,"quantization":{{"bits":4,"group_size":64}},
        \\"rope_parameters":{{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.25}},
        \\"eos_token_id":2,"hidden_act":"silu","attention_bias":false,"output_gate_type":"sigmoid","layer_types":[
    , .{hidden});
    for (0..40) |i| {
        const kind: []const u8 = if ((i + 1) % 4 == 0) "indexed_attention" else "linear_attention";
        try w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", kind });
    }
    try w.writer.writeAll("]");
    if (with_loop_block) {
        try w.writer.print(
            \\,"loop4hc":{{"version":"loop4-hc-v3.0-zero-lora","base_model_id":"Qwen/Qwen4-35B-A3B",
            \\"core_start":12,"core_end":28,"mixer_layers":[15,19,23,27],"num_passes":{d},
            \\"entry_rank":4,"mixer_rank":4,"query_dim":4,"lora_rank":0,"prompt_split":{s},"loop_cd_omega":{d:.3},
            \\"sidecar_fp32":"loop4hc/loop4hc_v3.0_fp32.safetensors",
            \\"sidecar_bf16":"loop4hc/loop4hc_v3.0_bf16.safetensors"}}
        , .{ passes, if (prompt_split) "true" else "false", omega });
    }
    try w.writer.writeAll("}");
    return w.written();
}

test "Loop4-HC config.json: loop4hc block parses in unwrapped and wrapped forms and rejects non-object" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = try buildLoopConfigJson(mem, 256, true, true, 0.15, 3);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try t.expectEqual(@as(usize, 40), c.layers);
    const blk = try loop_cfg.parseBundleBlock(c.root.get("loop4hc").?);
    try t.expect(blk.prompt_split);
    try t.expectEqual(@as(usize, 3), blk.default_passes);
    try t.expectApproxEqAbs(@as(f32, 0.15), blk.loop_cd_omega, 1e-6);

    const raw = try buildLoopConfigJson(mem, 256, false, false, 0.0, 1);
    const bad_json = try std.fmt.allocPrint(mem, "{s},\"loop4hc\":7}}", .{raw[0 .. raw.len - 1]});
    try t.expectError(error.UnsupportedQwen4, cfg.parse(a, bad_json, &p));
    try t.expectEqualStrings("loop4hc", p.name());

    const inner = try std.mem.replaceOwned(u8, mem, raw, "\"model_type\":\"qwen4\"", "\"model_type\":\"qwen4_text\"");
    const wrapped_ok = try std.fmt.allocPrint(mem, "{{\"model_type\":\"qwen4\",\"text_config\":{s},\"loop4hc\":{{\"version\":\"loop4-hc-v3.0-zero-lora\"}}}}", .{inner});
    var cw = try cfg.parse(a, wrapped_ok, &p);
    defer cw.deinit();
    try t.expect(cw.root.get("loop4hc") != null);

    for ([_][]const u8{ "{}", "7" }) |stray_val| {
        const inner_bad = try std.fmt.allocPrint(mem, "{s},\"loop4hc\":{s}}}", .{ inner[0 .. inner.len - 1], stray_val });
        const wrapped_bad = try std.fmt.allocPrint(mem, "{{\"model_type\":\"qwen4\",\"text_config\":{s}}}", .{inner_bad});
        try t.expectError(error.UnsupportedQwen4, cfg.parse(a, wrapped_bad, &p));
        try t.expectEqualStrings("loop4hc", p.name());
    }
}

test "Loop4-HC weights: BF16/FP32 safetensors round-trip, discovery preference, pre-folding and NaN refusal" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const small_adp: loop_cfg.Adapter = .{
        .hidden_size = 16,
        .hc_count = 4,
        .entry_rank = 4,
        .mixer_rank = 4,
        .query_dim = 4,
        .max_trained_passes = 4,
        .default_passes = 3,
    };
    const d_bf16 = try writeSyntheticSidecar(tmp.dir, std.testing.io, "loop4hc/loop4hc_v3.0_bf16.safetensors", small_adp, .bf16_mixed, false);
    const d_fp32 = try writeSyntheticSidecar(tmp.dir, std.testing.io, "loop4hc/loop4hc_v3.0_fp32.safetensors", small_adp, .fp32, false);

    // Discovery with both FP32 and BF16 present prefers FP32.
    const cfg_text = try buildLoopConfigJson(mem, 2048, true, true, 0.15, 3);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, cfg_text, &p);
    defer c.deinit();
    var disc = (try loop_w.discover(a, std.testing.io, dir_path, c.root)).?;
    defer disc.deinit(a);
    try t.expect(std.mem.endsWith(u8, disc.safetensors_path, "loop4hc_v3.0_fp32.safetensors"));
    try t.expect(disc.adapter.prompt_split);
    try t.expectEqual(@as(usize, 3), disc.adapter.default_passes);

    for ([_]struct { sub: []const u8, prec: loop_adp.Precision, dig: loop_adp.Digest }{
        .{ .sub = "loop4hc/loop4hc_v3.0_bf16.safetensors", .prec = .bf16_mixed, .dig = d_bf16 },
        .{ .sub = "loop4hc/loop4hc_v3.0_fp32.safetensors", .prec = .fp32, .dig = d_fp32 },
    }) |item| {
        const full = try std.fs.path.join(mem, &.{ dir_path, item.sub });
        var raw = try loop_w.loadRaw(a, std.testing.io, full, small_adp);
        defer raw.deinit();
        try t.expectEqual(item.prec, raw.precision);
        try t.expectEqualSlices(u8, &item.dig, &raw.digest);

        var b: support.B = .{};
        var dw = try loop_w.DeviceWeights(support.B).load(a, std.testing.io, &b, full, small_adp, 3);
        defer {
            dw.deinitDrained(&b);
            t.expectEqual(@as(usize, 0), b.held) catch unreachable;
        }
        try t.expectEqual(try loop_w.deviceBytes(small_adp, 3), dw.layout.bytes);
        try t.expectEqual(dw.layout.bytes, dw.buffer.len);

        // Verify transpose of q_proj [hc, D, Q] -> [hc, Q, D] and norm_s_w1 = 1 + norm_s_weight.
        const qt: [*]const f32 = @ptrCast(@alignCast(dw.buffer[dw.layout.entry.q_proj_t.offset..].ptr));
        for (0..small_adp.hc_count) |h| for (0..small_adp.query_dim) |qi| for (0..small_adp.hidden_size) |d| {
            const want = raw.entry.q_proj[(h * small_adp.hidden_size + d) * small_adp.query_dim + qi];
            try t.expectEqual(want, qt[(h * small_adp.query_dim + qi) * small_adp.hidden_size + d]);
        };
        const ns: [*]const f32 = @ptrCast(@alignCast(dw.buffer[dw.layout.entry.norm_s_w1.offset..].ptr));
        for (0..small_adp.streamDim()) |i| try t.expectEqual(@as(f32, 1.0) + raw.entry.norm_s_weight[i], ns[i]);
        const ga: [*]const f32 = @ptrCast(@alignCast(dw.buffer[dw.layout.entry.passes[0].g_a.offset..].ptr));
        const s = small_adp.streamDim();
        for (0..s) |i| {
            // T=3, p_idx=0 -> pi=0, ri=(3-1)-(0+1)=1.
            const want = std.math.tanh(raw.entry.g_open_base[i] + raw.entry.g_open_pass[i] + raw.entry.g_open_rem[s + i]);
            try t.expectEqual(want, ga[i]);
        }
    }

    // Nonfinite weight must refuse.
    _ = try writeSyntheticSidecar(tmp.dir, std.testing.io, "bad_nan.safetensors", small_adp, .fp32, true);
    const bad_path = try std.fs.path.join(mem, &.{ dir_path, "bad_nan.safetensors" });
    try t.expectError(error.NonfiniteLoopWeight, loop_w.loadRaw(a, std.testing.io, bad_path, small_adp));

    // Escaping or absolute config sidecar paths must refuse; valid relative subdirectory succeeds.
    for ([_][]const u8{ "/etc/passwd", "../escape.safetensors", "loop4hc/../../outside.safetensors" }) |evil| {
        const evil_cfg = try std.mem.replaceOwned(u8, mem, cfg_text, "loop4hc/loop4hc_v3.0_fp32.safetensors", evil);
        var ce = try cfg.parse(a, evil_cfg, &p);
        defer ce.deinit();
        try t.expectError(error.BadLoopSidecar, loop_w.discover(a, std.testing.io, dir_path, ce.root));
    }
    const bf16_only_cfg = try std.mem.replaceOwned(u8, mem, cfg_text, "loop4hc/loop4hc_v3.0_fp32.safetensors", "loop4hc/missing_fp32.safetensors");
    var cb = try cfg.parse(a, bf16_only_cfg, &p);
    defer cb.deinit();
    var disc_bf16 = (try loop_w.discover(a, std.testing.io, dir_path, cb.root)).?;
    defer disc_bf16.deinit(a);
    try t.expect(std.mem.endsWith(u8, disc_bf16.safetensors_path, "loop4hc/loop4hc_v3.0_bf16.safetensors"));
}

test "Loop4-HC state layout: T=1..4 map 40/56/72/88 slots, Snapshot savedBytes and openWithLayout" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const text = try buildLoopConfigJson(arena.allocator(), 256, false, false, 0.0, 1);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    const adp: loop_cfg.Adapter = .{};
    var b: support.B = .{};
    for ([_]usize{ 1, 2, 3, 4 }, [_]usize{ 40, 56, 72, 88 }) |passes, want_slots| {
        const sched = try loop_cfg.buildSchedule(adp, passes);
        const lay = try state_layout.Layout.ofSchedule(&c, &sched, 16);
        try t.expectEqual(want_slots, lay.count);
        for (sched.slice(), 0..) |step, slot| {
            const identity = lay.identity(slot);
            try t.expectEqual(step.physical_layer, identity.physical_layer);
            try t.expectEqual(step.pass_index, identity.pass_index);
        }
        const sb0 = try lay.savedBytes(&c, 0);
        const sb8 = try lay.savedBytes(&c, 8);
        try t.expect(sb8 > sb0);
        var st = try state_mod.State(support.B).openWithLayout(a, &b, &c, lay, 4, std.math.maxInt(u64));
        defer st.close() catch unreachable;
        try st.reset();
        try t.expectEqual(want_slots, st.layers());
        if (passes == 3) {
            var snap = try snapshot_mod.Snapshot(support.B).open(a, &st, @splat(42), std.math.maxInt(u64));
            defer snap.close() catch unreachable;
            try snap.capture(&st, @splat(42));
            try snap.restore(&st, @splat(42));

            const other_schedule = try loop_cfg.buildSchedule(adp, 4);
            const other_layout = try state_layout.Layout.ofSchedule(&c, &other_schedule, 16);
            var incompatible = try state_mod.State(support.B).openWithLayout(a, &b, &c, other_layout, 4, std.math.maxInt(u64));
            defer incompatible.close() catch unreachable;
            try incompatible.reset();
            const before = b.copies;
            try t.expectError(error.Qwen4SnapshotDestination, snap.restore(&incompatible, @splat(42)));
            try t.expectEqual(before, b.copies);
            try t.expectEqual(@as(usize, 0), incompatible.pos);
        }
    }
    try t.expectEqual(@as(usize, 0), b.held);
}

const Model = @import("model.zig").Model(support.B);
const Arena = @import("arena.zig").Arena(support.B);
const Tensor = Arena.Tensor;
const LoopWeights = loop_w.DeviceWeights(support.B);

const LoopMockG = struct {
    pub const Storage = support.B;
    pub const kind: @import("native_admission.zig").Backend = .metal;
    b: *support.B,
    loop_loaded: usize = 0,
    entry_calls: usize = 0,
    mixer_calls: usize = 0,
    cd_calls: usize = 0,
    delta_slots: [128]u32 = @splat(0),
    indexed_slots: [128]u32 = @splat(0),

    pub fn loadLoop4Hc(g: *@This(), _: std.mem.Allocator) !void {
        g.loop_loaded += 1;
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
    pub fn delta(g: *@This(), _: Model.Linear, state: anytype, slot: usize, _: Tensor, y: Tensor, _: Tensor) !void {
        g.delta_slots[slot] += 1;
        try zero(y);
        const l = state.layout.layers[slot];
        for (0..y.rows) |r| {
            const c_row = try state.row(r, l.conv);
            const rec_row = try state.row(r, l.recurrent);
            @memset(c_row.buffer[c_row.offset..][0..c_row.len], @truncate(slot + r + 11));
            @memset(rec_row.buffer[rec_row.offset..][0..rec_row.len], @truncate(slot + r + 37));
        }
    }
    pub fn indexed(g: *@This(), _: *Arena, _: Model.Indexed, state: anytype, slot: usize, _: Tensor, y: Tensor) !void {
        g.indexed_slots[slot] += 1;
        try zero(y);
        const l = state.layout.layers[slot];
        const kv_row = state.c.kv_heads * state.c.head_dim * 2;
        const idx_row = state.c.index_dim * 2;
        const n = y.rows;
        const kv_off = state.base_pos * kv_row;
        const idx_off = state.base_pos * idx_row;
        @memset(state.buffer[l.key.offset + kv_off ..][0 .. n * kv_row], @truncate(slot + 51));
        @memset(state.buffer[l.value.offset + kv_off ..][0 .. n * kv_row], @truncate(slot + 71));
        @memset(state.buffer[l.index.offset + idx_off ..][0 .. n * idx_row], @truncate(slot + 91));
        const pools = (state.base_pos + n) / state.c.index_ratio - state.base_pos / state.c.index_ratio;
        if (pools > 0) {
            const p_off = (state.base_pos / state.c.index_ratio) * idx_row;
            @memset(state.buffer[l.pooled.offset + p_off ..][0 .. pools * idx_row], @truncate(slot + 111));
        }
    }
    pub fn ple(_: *@This(), _: *Arena, _: Model.Ple, _: anytype, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn loop4hcWorkspaceEntry(g: *@This(), _: *const LoopWeights, _: usize, base: Tensor, _: []const Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, out: Tensor) !void {
        g.entry_calls += 1;
        try g.b.copy(out.buffer, out.offset, base.buffer, base.offset, try base.bytes());
    }
    pub fn loop4hcCrossPassMixer(g: *@This(), _: *const LoopWeights, _: usize, _: usize, base: Tensor, _: []const Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, out: Tensor) !void {
        g.mixer_calls += 1;
        try g.b.copy(out.buffer, out.offset, base.buffer, base.offset, try base.bytes());
    }
    pub fn loop4hcCdHidden(g: *@This(), final_s: Tensor, _: Tensor, _: f32, _: f32, out: Tensor) !void {
        g.cd_calls += 1;
        try g.b.copy(out.buffer, out.offset, final_s.buffer, final_s.offset, try final_s.bytes());
    }
};

const LoopMockLoader = struct {
    pub fn load(_: @This(), _: std.mem.Allocator, b: *support.B, _: *const cfg.Config, _: *cfg.Problem) !LoopMockG {
        return .{ .b = b };
    }
};

test "Loop4-HC runtime: T=1 parity, T=3 Uniform, T=3 Prompt-Split state-fork, Snapshot and mode-salted key" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const adp: loop_cfg.Adapter = .{ .entry_rank = 4, .mixer_rank = 4, .query_dim = 4, .default_passes = 3 };
    const text_uniform = try buildLoopConfigJson(mem, 2048, true, false, 0.15, 3);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text_uniform });
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text_uniform, &p);
    defer c.deinit();
    try reader_fixture.write(tmp, mem, &c, false);

    // Missing sidecar must refuse before allocation.
    const E = engine_mod.Engine(LoopMockG);
    var b: support.B = .{};
    const opts: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = 2, .budget = std.math.maxInt(u64) };
    try t.expectError(error.UnsupportedQwen4, E.open(a, std.testing.io, path, &b, opts, &p, LoopMockLoader{}));
    try t.expectEqualStrings("loop4hc sidecar missing", p.name());
    try t.expectEqual(@as(usize, 0), b.held);

    // Write valid 76-tensor sidecar.
    _ = try writeSyntheticSidecar(tmp.dir, std.testing.io, "loop4hc/loop4hc_v3.0_bf16.safetensors", adp, .bf16_mixed, false);

    // Non-Metal backend without loadLoop4Hc must refuse cleanly.
    const PlainE = engine_mod.Engine(support.G);
    try t.expectError(error.UnsupportedQwen4, PlainE.open(a, std.testing.io, path, &b, opts, &p, support.Loader{}));
    try t.expectEqualStrings("loop4hc requires Metal in this slice", p.name());
    try t.expectEqual(@as(usize, 0), b.held);

    // Over-limit entry_rank or query_dim must refuse at admission before allocating weights or states.
    for ([_]struct { needle: []const u8, repl: []const u8 }{
        .{ .needle = "\"entry_rank\":4", .repl = "\"entry_rank\":512" },
        .{ .needle = "\"query_dim\":4", .repl = "\"query_dim\":256" },
    }) |case| {
        const bad_lim = try std.mem.replaceOwned(u8, mem, text_uniform, case.needle, case.repl);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = bad_lim });
        try t.expectError(error.UnsupportedQwen4, E.open(a, std.testing.io, path, &b, opts, &p, LoopMockLoader{}));
        try t.expectEqualStrings("loop4hc kernel rank/query_dim limit", p.name());
        try t.expectEqual(@as(usize, 0), b.held);
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text_uniform });

    // 1. T=1 explicit override runs untouched stock 40-slot path without loading Loop4-HC kernels.
    var opts_t1 = opts;
    opts_t1.loops = 1;
    const e1 = try E.open(a, std.testing.io, path, &b, opts_t1, &p, LoopMockLoader{});
    var d1: lanes_fixture.D = .{};
    const A = lanes_mod.Adapter(E, lanes_fixture.D, L);
    var a1 = try A.init(a, e1, &d1);
    const key_t1 = a1.key;
    try t.expect(e1.loop4hc == null);
    try t.expectEqual(@as(usize, 0), e1.gpu.loop_loaded);
    try t.expectEqual(@as(usize, 40), e1.slots[0].state.layers());
    a1.deinitDrained();
    try e1.close();
    try t.expectEqual(@as(usize, 0), b.held);

    // 2. T=3 Uniform + LoopCD (omega=0.15): 72 distinct slots, 2 entries, 8 mixers, 1 CD call.
    const e_uni = try E.open(a, std.testing.io, path, &b, opts, &p, LoopMockLoader{});
    try t.expect(e_uni.loop4hc != null);
    try t.expectEqual(@as(usize, 1), e_uni.gpu.loop_loaded);
    try t.expectEqual(@as(usize, 72), e_uni.slots[0].state.layers());
    var a_uni = try A.init(a, e_uni, &d1);
    const key_uni = a_uni.key;
    try t.expect(!std.mem.eql(u8, &key_t1, &key_uni));
    const slot_u = try e_uni.lease();
    try e_uni.forwardMode(&.{.{ .state = &slot_u.state, .tokens = &.{ 1, 2, 3, 4 } }}, true, E.NoDraw{}, &p);
    try t.expectEqual(@as(usize, 2), e_uni.gpu.entry_calls);
    try t.expectEqual(@as(usize, 8), e_uni.gpu.mixer_calls);
    try t.expectEqual(@as(usize, 1), e_uni.gpu.cd_calls);
    try t.expect(e_uni.scratch.peak <= e_uni.plan.scratch);
    for (0..72) |s_idx| {
        const total_hits = e_uni.gpu.delta_slots[s_idx] + e_uni.gpu.indexed_slots[s_idx];
        try t.expectEqual(@as(u32, 1), total_hits);
    }
    try e_uni.keep(slot_u, 4);
    try e_uni.release(slot_u);
    a_uni.deinitDrained();
    try e_uni.close();
    try t.expectEqual(@as(usize, 0), b.held);

    // 3. T=3 Prompt-Split: prefill runs Pass 0 only + forks GDN/QSA into Passes 1..2; Snapshot restores all 72 slots.
    const text_ps = try buildLoopConfigJson(mem, 2048, true, true, 0.0, 3);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text_ps });
    const e_ps = try E.open(a, std.testing.io, path, &b, opts, &p, LoopMockLoader{});
    defer {
        e_ps.close() catch unreachable;
        t.expectEqual(@as(usize, 0), b.held) catch unreachable;
    }
    try t.expect(e_ps.loopPromptSplit());
    var d_ps: lanes_fixture.D = .{};
    var a_ps = try A.init(a, e_ps, &d_ps);
    defer a_ps.deinitDrained();
    try t.expect(!std.mem.eql(u8, &key_uni, &a_ps.key));

    const be = a_ps.backend();
    var stream = try L.Stream.init(a, .{ .id = "ps", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer stream.deinit(a);
    try be.prefill(&stream);
    try t.expectEqual(@as(usize, 0), e_ps.gpu.entry_calls);
    try t.expectEqual(@as(usize, 0), e_ps.gpu.mixer_calls);
    try t.expectEqual(@as(usize, 0), e_ps.gpu.cd_calls);

    // Verify Pass 0's GDN & QSA state bytes were forked identically into Pass 1 and Pass 2 slots.
    const lane = try a_ps.find(&stream);
    const st = &lane.slot.?.state;
    const sched = &e_ps.loop4hc.?.schedule;
    for (adp.core_start..adp.core_end) |phys| {
        const s0 = sched.slotOf(0, phys).?;
        for (1..3) |pass_i| {
            const sp = sched.slotOf(pass_i, phys).?;
            const l0 = st.layout.layers[s0];
            const lp = st.layout.layers[sp];
            if (c.kinds[phys] == .linear_attention) {
                const c0 = try st.current(l0.conv);
                const cp = try st.current(lp.conv);
                try t.expectEqualSlices(u8, c0.buffer[c0.offset..][0..c0.len], cp.buffer[cp.offset..][0..cp.len]);
                try t.expect(cp.buffer[cp.offset] != 0);
                const r0 = try st.current(l0.recurrent);
                const rp = try st.current(lp.recurrent);
                try t.expectEqualSlices(u8, r0.buffer[r0.offset..][0..r0.len], rp.buffer[rp.offset..][0..rp.len]);
            } else {
                const kv_len = 4 * c.kv_heads * c.head_dim * 2;
                const idx_len = 4 * c.index_dim * 2;
                const pool_len = 1 * c.index_dim * 2;
                try t.expectEqualSlices(u8, st.buffer[l0.key.offset..][0..kv_len], st.buffer[lp.key.offset..][0..kv_len]);
                try t.expectEqualSlices(u8, st.buffer[l0.value.offset..][0..kv_len], st.buffer[lp.value.offset..][0..kv_len]);
                try t.expectEqualSlices(u8, st.buffer[l0.index.offset..][0..idx_len], st.buffer[lp.index.offset..][0..idx_len]);
                try t.expectEqualSlices(u8, st.buffer[l0.pooled.offset..][0..pool_len], st.buffer[lp.pooled.offset..][0..pool_len]);
                try t.expect(st.buffer[lp.pooled.offset] != 0);
            }
        }
    }

    // Snapshot capture and restore into a second stream preserves every pass slot.
    var snap = try A.Snap.open(a, st, a_ps.key, std.math.maxInt(u64));
    defer snap.close() catch unreachable;
    try snap.captureWithLogits(st, a_ps.key, a_ps.last(lane));
    be.release(&stream);

    var resumed = try L.Stream.init(a, .{ .id = "resumed", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4, .reuse = .{ .at = 4, .saved = &snap } });
    defer resumed.deinit(a);
    try be.prefill(&resumed);
    try t.expectEqual(@as(u32, 4), resumed.cached);
    // Decode step runs bridges (2 entries + 8 mixers).
    _ = try be.queue(&resumed, .{ .value = 5 }, 5);
    try t.expectEqual(@as(usize, 2), e_ps.gpu.entry_calls);
    try t.expectEqual(@as(usize, 8), e_ps.gpu.mixer_calls);
    be.release(&resumed);

    // Native host refusal enforces --loops 1..4.
    const bad0: Api.Open = .{ .dir = "d", .model_type = "qwen4", .loops = 0 };
    const bad5: Api.Open = .{ .dir = "d", .model_type = "qwen4", .loops = 5 };
    const ok3: Api.Open = .{ .dir = "d", .model_type = "qwen4", .loops = 3 };
    try t.expectEqualStrings("Qwen4: --loops must be 1 through 4", native_host.refusal(bad0).?);
    try t.expectEqualStrings("Qwen4: --loops must be 1 through 4", native_host.refusal(bad5).?);
    try t.expect(native_host.refusal(ok3) == null);
}
