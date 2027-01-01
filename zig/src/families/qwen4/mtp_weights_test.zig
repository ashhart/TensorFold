//! The MTP head's tensors are admitted and placed in their stored formats; each expert keeps its own stored bytes.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const st = @import("core").safetensors;
const fake = @import("engine_test.zig");

fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}
const Sink = struct {
    a: std.mem.Allocator,
    map: st.Header = .empty,
    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
        try s.map.put(s.a, key, entry(.bf16, w.shape.dims[0..w.shape.rank]));
    }
};
fn routed() !cfg.Config {
    const text = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1");
    defer a.free(text);
    var p: cfg.Problem = .{};
    return cfg.parse(a, text, &p);
}

test "Qwen4 MTP weights: the head's 31 tensors are admitted; a missing or re-encoded one is named" {
    try checkAdmission(false);
    try checkAdmission(true);
}

fn checkAdmission(utq: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try routed();
    defer c.deinit();
    var sink: Sink = .{ .a = arena.allocator() };
    var p: cfg.Problem = .{};
    try weights.walkMtp(&c, &sink, &p);
    try t.expectEqual(@as(usize, 31), sink.map.count());
    if (utq) c.quant.mode = .utq;
    try weights.admitMtp(a, &c, sink.map, &p);
    var missing = try sink.map.clone(arena.allocator());
    _ = missing.swapRemove("mtp.fc_hidden.weight");
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, missing, &p));
    try t.expectEqualStrings("mtp.fc_hidden.weight", p.name());
    const stack = "mtp.layers.0.mlp.experts.gate_up_proj";
    var wide = try sink.map.clone(arena.allocator());
    try wide.put(arena.allocator(), stack, entry(.f32, &.{ c.experts, 2 * c.intermediate, c.hidden }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, wide, &p));
    try t.expectEqualStrings(stack, p.name());
    var flipped = try sink.map.clone(arena.allocator());
    try flipped.put(arena.allocator(), stack, entry(.bf16, &.{ c.experts, c.hidden, 2 * c.intermediate }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, flipped, &p));
    try t.expectEqualStrings(stack, p.name());
}

test "Qwen4 MTP weights: placement keeps every expert's gate, up and down bytes and the host embedding norm" {
    try checkPlacement(false, false);
    try checkPlacement(false, true);
}

test "Qwen4 EXL3 MTP weights: the host widens the FP16 hidden norm and applies gamma once" {
    try checkPlacement(true, false);
}

fn checkPlacement(half_hidden: bool, utq: bool) !void {
    var c = try routed();
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    try @import("reader_fixture.zig").writeMtp(tmp.dir, t.io, arena.allocator(), &c, half_hidden);
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const ck = try @import("core").checkpoint.Checkpoint.openModel(a, t.io, path);
    var r: @import("reader.zig").Reader = .{ .a = a, .checkpoint = ck, .header = .empty, .namespace = .causal, .stats = .{} };
    defer r.close();
    const P = @import("device_weights.zig").Placed(fake.B);
    var p: cfg.Problem = .{};
    if (utq) c.quant.mode = .utq;
    const bytes = try P.measurePart(a, &r, &c, .mtp, &p);
    var b: fake.B = .{};
    try t.expectError(error.Qwen4WeightsDoNotFit, P.openPart(a, &b, &r, &c, .mtp, bytes - 1, &p));
    try t.expectEqual(@as(usize, 0), b.held);
    var w = try P.openPart(a, &b, &r, &c, .mtp, bytes, &p);
    defer w.deinitDrained();
    var m = try @import("model.zig").Model(fake.B).mtp(a, &w, &p);
    defer m.deinit();
    try t.expectEqual(utq, m.fc_embedding.mtp_bf16);
    try t.expectEqual(c.experts, m.experts.len);
    const per = c.intermediate * c.hidden * 2;
    const gate_up = (try r.get("mtp.layers.0.mlp.experts.gate_up_proj")).bytes;
    const down = (try r.get("mtp.layers.0.mlp.experts.down_proj")).bytes;
    for ([_]usize{ 0, 3, c.experts - 1 }) |e| {
        const x = m.experts[e];
        for ([_]@TypeOf(x.gate){ x.gate, x.up, x.down }) |projection| try t.expectEqual(utq, projection.mtp_bf16);
        try t.expectEqualSlices(u8, gate_up[2 * e * per ..][0..per], x.gate.weight);
        try t.expectEqualSlices(u8, gate_up[(2 * e + 1) * per ..][0..per], x.up.weight);
        try t.expectEqualSlices(u8, down[e * per ..][0..per], x.down.weight);
        try t.expectEqual(@as(c_int, @intCast(c.intermediate)), x.gate.params.n);
        try t.expectEqual(@as(c_int, @intCast(c.hidden)), x.down.params.n);
    }
    const norm = (try r.get("mtp.pre_fc_norm_embedding.weight")).bytes;
    for (m.embedding_norm, 0..) |v, i| {
        const stored: f32 = @bitCast(@as(u32, std.mem.readInt(u16, norm[2 * i ..][0..2], .little)) << 16);
        try t.expectEqual(1 + stored, v);
    }
    if (half_hidden) {
        try t.expectEqual(c.wide(), m.hidden_norm_host.len);
        for (m.hidden_norm_host, 0..) |v, i| try t.expectEqual(@as(f32, if (i % 2 == 0) 0.5 else 1.25), v);
    }
    try t.expect(m.hidden_norm.centered and m.readout.inject == null and m.layer.attention.inject != null);
}

test "Qwen4 EXL3 MTP weights: split experts require all three matrices at their stored shapes" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try routed();
    defer c.deinit();
    var sink: Sink = .{ .a = arena.allocator() };
    var p: cfg.Problem = .{};
    const pre = "mtp.layers.0.mlp.experts.";
    try weights.walkMtp(&c, &sink, &p);
    try t.expect(sink.map.swapRemove(pre ++ "gate_up_proj"));
    try t.expect(sink.map.swapRemove(pre ++ "down_proj"));
    const alloc = arena.allocator();
    for (0..c.experts) |id| {
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, i| {
            const name = try std.fmt.allocPrint(alloc, pre ++ "{d}.{s}_proj.weight", .{ id, proj });
            const dims: [2]usize = if (i == 2) .{ c.hidden, c.intermediate } else .{ c.intermediate, c.hidden };
            try sink.map.put(alloc, name, entry(.f16, &dims));
        }
    }
    try t.expect(!weights.mtpSplit(&c, sink.map));
    c.quant.mode = .exl3;
    try weights.admitMtp(a, &c, sink.map, &p);
    const bad = pre ++ "3.down_proj.weight";
    try t.expect(sink.map.swapRemove(bad));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, sink.map, &p));
    try t.expectEqualStrings(bad, p.name());
    try sink.map.put(alloc, bad, entry(.f16, &.{ c.hidden, c.intermediate + 1 }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, sink.map, &p));
    try t.expectEqualStrings(bad, p.name());
}

const experts = "mtp.layers.0.mlp.experts.";

fn fp8Config(mem: std.mem.Allocator, p: *cfg.Problem) !cfg.Config {
    const text = try @import("mtp_fixture.zig").native(mem,
        \\"mtp_num_hidden_layers": 1,
        \\"quantization_config": {
        \\  "quant_method": "fp8", "weight_block_size": [128, 128],
        \\  "modules_to_not_convert": ["mtp.fc_*", "mtp.hyper_connection_mixer.*",
        \\    "mtp.layers.0.attn_hyper_connection.*", "mtp.layers.0.mlp_hyper_connection.*",
        \\    "mtp.layers.0.self_attn.*", "mtp.layers.0.mlp.gate", "mtp.layers.0.mlp.shared_expert*",
        \\    "lm_head", "model.embed_tokens", "model.hyper_connection_mixer.*",
        \\    "model.layers.0.attn_hyper_connection.*", "model.layers.0.mlp_hyper_connection.*",
        \\    "model.layers.0.linear_attn.*", "model.layers.0.mlp.gate", "model.layers.0.mlp.shared_expert*",
        \\    "model.layers.1.attn_hyper_connection.*", "model.layers.1.mlp_hyper_connection.*",
        \\    "model.layers.1.self_attn.*", "model.layers.1.mlp.gate", "model.layers.1.mlp.shared_expert*"]
        \\}
    );
    return cfg.parse(a, text, p);
}

fn splitHeader(mem: std.mem.Allocator, c: *const cfg.Config, p: *cfg.Problem) !st.Header {
    var sink: Sink = .{ .a = mem };
    try weights.walkMtp(c, &sink, p);
    try t.expect(sink.map.swapRemove(experts ++ "gate_up_proj"));
    try t.expect(sink.map.swapRemove(experts ++ "down_proj"));
    try addExperts(mem, &sink.map, c, experts);
    return sink.map;
}

fn addExperts(mem: std.mem.Allocator, map: *st.Header, c: *const cfg.Config, prefix: []const u8) !void {
    for (0..c.experts) |i| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            const down = std.mem.eql(u8, proj, "down_proj");
            const n = if (down) c.hidden else c.intermediate;
            const k = if (down) c.intermediate else c.hidden;
            const stem = try std.fmt.allocPrint(mem, "{s}{d}.{s}", .{ prefix, i, proj });
            try map.put(mem, try std.fmt.allocPrint(mem, "{s}.weight", .{stem}), entry(.f8_e4m3, &.{ n, k }));
            try map.put(mem, try std.fmt.allocPrint(mem, "{s}.weight_scale_inv", .{stem}), entry(if (down) .bf16 else .f32, &.{ n / 128, k / 128 }));
        }
    }
}

/// Give the checkpoint real offsets while leaving the routed payload sparse.
fn writeSplit(dir: std.Io.Dir, path: []const u8, mem: std.mem.Allocator, map: st.Header) !void {
    var header: std.Io.Writer.Allocating = .init(mem);
    try header.writer.writeAll("{");
    var at: usize = 0;
    for (map.keys(), map.values()) |name, e| {
        const dtype: []const u8 = switch (e.dtype) {
            .bf16 => "BF16",
            .f8_e4m3 => "F8_E4M3",
            .f32 => "F32",
            else => unreachable,
        };
        const end = at + (e.end - e.begin);
        try header.writer.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{f},\"data_offsets\":[{d},{d}]}}", .{
            if (at == 0) "" else ",", name, dtype, std.json.fmt(e.shape[0..e.rank], .{}), at, end,
        });
        at = end;
    }
    try header.writer.writeAll("}");
    var file = try dir.createFile(t.io, path, .{});
    defer file.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.written().len, .little);
    try file.writeStreamingAll(t.io, &len);
    try file.writeStreamingAll(t.io, header.written());
    try file.setLength(t.io, 8 + header.written().len + at);
}

test "Qwen4 MTP weights: split block128 admits 256 experts and places only the common tensors" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fp8Config(mem, &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeSplit(tmp.dir, "model.safetensors", mem, try splitHeader(mem, &c, &p));
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const ck = try @import("core").checkpoint.Checkpoint.openModel(a, t.io, path);
    var r: @import("reader.zig").Reader = .{ .a = a, .checkpoint = ck, .header = .empty, .namespace = .causal, .stats = .{ .routed = .fp8_block128 } };
    defer r.close();
    r.header = try r.checkpoint.files.items[0].names.clone(a);
    try t.expectEqual(@as(usize, 29 + 256 * 6), r.header.count());
    try weights.admitMtpFp8(a, &c, r.header, &p);
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, r.header, &p));
    try t.expectEqualStrings(experts ++ "gate_up_proj", p.name());

    const P = @import("device_weights.zig").Placed(fake.B);
    const bytes = try P.measurePart(a, &r, &c, .mtp_fp8, &p);
    var b: fake.B = .{};
    try t.expectError(error.Qwen4WeightsDoNotFit, P.openPart(a, &b, &r, &c, .mtp_fp8, bytes - 1, &p));
    try t.expectEqual(@as(usize, 0), b.held);
    var w = try P.openPart(a, &b, &r, &c, .mtp_fp8, bytes, &p);
    defer w.deinitDrained();
    try t.expect(w.mtp_fp8);
    try t.expectEqual(bytes, b.held);
    var m = try @import("model.zig").Model(fake.B).mtp(a, &w, &p);
    defer m.deinit();
    try t.expectEqual(@as(usize, 0), m.experts.len);
    try t.expect(m.layer.router != null and m.layer.shared_router != null and m.layer.dense != null);
    try t.expectEqual(@as(usize, 29), r.checkpoint.used.count());
    try t.expectEqual(@as(usize, 20), w.matrices.count());

    // Missing fused slices alone must never select the packed layer.
    w.mtp_fp8 = false;
    try t.expectError(error.UnsupportedQwen4, @import("model.zig").Model(fake.B).mtp(a, &w, &p));
    try t.expectEqualStrings(experts ++ "gate_up_proj.0.gate", p.name());
}

const Reader = @import("reader.zig").Reader;
const ProbeGpu = struct {
    pub const Storage = fake.B;
    pub const kind = @import("native_admission.zig").Backend.cuda;
    pub const projection_rows = @import("core").weight_only.max_rows;
    pub const MtpLayer = struct {
        pub fn deinit(_: *@This()) void {}
    };
    pub fn loadMtpLayer(_: *@This(), _: std.mem.Allocator, _: *Reader, _: *cfg.Problem) !MtpLayer {
        return error.UnexpectedMtpUpload;
    }
    pub fn begin(_: *@This()) !void {
        unreachable;
    }
    pub fn discard(_: *@This()) void {}
    pub fn submit(_: *@This()) !void {
        unreachable;
    }
    pub fn project(_: *@This(), _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn hcNorm(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: f32) !void {
        unreachable;
    }
    pub fn hcActivation(_: *@This(), _: anytype, _: anytype, _: usize, _: anytype) !void {
        unreachable;
    }
    pub fn hcMix(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn writeback(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn swiglu(_: *@This(), _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn indexed(_: *@This(), _: anytype, _: anytype, _: anytype, _: usize, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn delta(_: *@This(), _: anytype, _: anytype, _: usize, _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
    pub fn ple(_: *@This(), _: anytype, _: anytype, _: anytype, _: usize, _: anytype, _: anytype, _: anytype, _: anytype, _: usize) !void {
        unreachable;
    }
    pub fn mtpForward(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype) !void {
        unreachable;
    }
};

test "Qwen4 MTP weights: a shard one byte short names the last scale before eager or lazy placement" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const L = @import("core").lanes;
    const E = @import("engine.zig").Engine(ProbeGpu);
    const A = @import("lanes_adapter.zig").Adapter(E, void, L);
    const M = @import("mtp_drafter.zig").Drafter(E, A, L);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fp8Config(mem, &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    var target: Sink = .{ .a = mem };
    try weights.walk(&c, .causal, &target, &p);
    for (0..c.layers) |i| {
        try addExperts(mem, &target.map, &c, try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.", .{i}));
    }
    try writeSplit(tmp.dir, "model-00001-of-00002.safetensors", mem, target.map);
    const shard = "model-00002-of-00002.safetensors";
    const head = try splitHeader(mem, &c, &p);
    const last = experts ++ "255.down_proj.weight_scale_inv";
    try writeSplit(tmp.dir, shard, mem, head);
    const file = try tmp.dir.openFile(t.io, shard, .{ .mode = .read_write });
    defer file.close(t.io);
    const size = try file.length(t.io);
    for ([_]bool{ false, true }) |lazy| {
        var b: fake.B = .{ .fail_alloc = 1 };
        const budget = std.math.maxInt(u64);
        var e: E = .{
            .a = a,
            .backend = &b,
            .o = .{ .capacity = 64, .window = 8, .budget = budget },
            .config_text = &.{},
            .c = c,
            .reader = try Reader.openMaps(a, t.io, path, &c, .safetensors, lazy, &p),
            .gpu = .{},
            .slots = &.{},
        };
        defer e.reader.close();
        var draw: void = {};
        var adapter = try A.init(a, &e, &draw);
        defer adapter.deinitDrained();
        // Both uploads and allocations hit the same tripwire on the intact checkpoint.
        try t.expectError(error.PlantedAllocation, M.load(a, &e, &adapter, 1, e.o.window, budget, &p));
        try file.setLength(t.io, size - 1);
        p = .{};
        try t.expectError(error.UnsupportedQwen4, M.load(a, &e, &adapter, 1, e.o.window, budget, &p));
        try t.expectEqualStrings(last, p.name());
        try t.expectEqual(0, b.allocs);
        try t.expect(adapter.mtp == null);

        // A fresh open sees the same short payload before the drafter has a reader.
        p = .{};
        try t.expectError(error.UnsupportedQwen4, Reader.openMaps(a, t.io, path, &c, .safetensors, lazy, &p));
        try t.expectEqualStrings(last, p.name());
        try file.setLength(t.io, size);
    }
}

test "Qwen4 MTP weights: split block128 refuses missing, malformed and ambiguous headers by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fp8Config(mem, &p);
    defer c.deinit();
    const map = try splitHeader(mem, &c, &p);
    try weights.admitMtpFp8(a, &c, map, &p);
    const Case = struct { name: []const u8, replacement: ?st.Entry = null };
    var truncated = map.get(experts ++ "255.up_proj.weight").?;
    truncated.end -= 1;
    const cases = [_]Case{
        .{ .name = "mtp.fc_hidden.weight" },
        .{ .name = experts ++ "255.up_proj.weight", .replacement = truncated },
        .{ .name = experts ++ "0.gate_proj.weight" },
        .{ .name = experts ++ "255.down_proj.weight_scale_inv" },
        .{ .name = experts ++ "129.up_proj.weight", .replacement = entry(.u8, &.{ c.intermediate, c.hidden }) },
        .{ .name = experts ++ "3.down_proj.weight", .replacement = entry(.f8_e4m3, &.{ c.intermediate, c.hidden }) },
        .{ .name = experts ++ "255.down_proj.weight_scale_inv", .replacement = entry(.f32, &.{ c.intermediate / 128, c.hidden / 128 }) },
        .{ .name = experts ++ "17.gate_proj.weight_scale_inv", .replacement = entry(.f16, &.{ c.intermediate / 128, c.hidden / 128 }) },
        .{ .name = experts ++ "gate_up_proj", .replacement = entry(.bf16, &.{ c.experts, 2 * c.intermediate, c.hidden }) },
        .{ .name = experts ++ "down_proj", .replacement = entry(.bf16, &.{ c.experts, c.hidden, c.intermediate }) },
        .{ .name = experts ++ "256.gate_proj.weight", .replacement = entry(.f8_e4m3, &.{ c.intermediate, c.hidden }) },
    };
    for (cases) |case| {
        var damaged = try map.clone(mem);
        if (case.replacement) |e| {
            try damaged.put(mem, case.name, e);
        } else try t.expect(damaged.swapRemove(case.name));
        try t.expectError(error.UnsupportedQwen4, weights.admitMtpFp8(a, &c, damaged, &p));
        try t.expectEqualStrings(case.name, p.name());
    }
}

test "Qwen4 MTP weights: split BF16 per-expert layout admits all experts and rejects malformed or mixed headers" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var c = try routed();
    defer c.deinit();
    var sink: Sink = .{ .a = mem };
    var p: cfg.Problem = .{};
    try weights.walkMtp(&c, &sink, &p);
    try t.expect(sink.map.swapRemove(experts ++ "gate_up_proj"));
    try t.expect(sink.map.swapRemove(experts ++ "down_proj"));
    for (0..c.experts) |id| {
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, i| {
            const name = try std.fmt.allocPrint(mem, experts ++ "{d}.{s}_proj.weight", .{ id, proj });
            const dims: [2]usize = if (i == 2) .{ c.hidden, c.intermediate } else .{ c.intermediate, c.hidden };
            try sink.map.put(mem, name, entry(.bf16, &dims));
        }
    }
    try t.expect(weights.mtpSplit(&c, sink.map));
    try weights.admitMtp(a, &c, sink.map, &p);
    // Block-FP8 and UTQ keep their own MTP admission paths even when split keys exist.
    var other = c;
    other.quant.mode = .fp8_block;
    try t.expect(!weights.mtpSplit(&other, sink.map));
    other.quant.mode = .utq;
    try t.expect(!weights.mtpSplit(&other, sink.map));
    // Missing, wrong-shape, wrong-dtype, or mixed stacked+split headers are refused by name.
    const bad = experts ++ "3.down_proj.weight";
    var missing = try sink.map.clone(mem);
    try t.expect(missing.swapRemove(bad));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, missing, &p));
    try t.expectEqualStrings(bad, p.name());
    var bad_shape = try sink.map.clone(mem);
    try bad_shape.put(mem, bad, entry(.bf16, &.{ c.hidden, c.intermediate + 1 }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, bad_shape, &p));
    try t.expectEqualStrings(bad, p.name());
    var bad_dtype = try sink.map.clone(mem);
    try bad_dtype.put(mem, bad, entry(.f16, &.{ c.hidden, c.intermediate }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, bad_dtype, &p));
    try t.expectEqualStrings(bad, p.name());
    var mixed = try sink.map.clone(mem);
    try mixed.put(mem, experts ++ "down_proj", entry(.bf16, &.{ c.experts, c.hidden, c.intermediate }));
    try t.expect(!weights.mtpSplit(&c, mixed));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, mixed, &p));
    try t.expectEqualStrings(experts ++ "gate_up_proj", p.name());
    var extra = try sink.map.clone(mem);
    const stray = experts ++ "0.gate_proj.weight_scale_inv";
    try extra.put(mem, stray, entry(.f32, &.{ 1, 1 }));
    try t.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, extra, &p));
    try t.expectEqualStrings(stray, p.name());
}

test "Qwen4 MTP weights: split BF16 placement keeps every expert's gate, up and down bytes" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var c = try routed();
    defer c.deinit();
    const fx = @import("reader_fixture.zig");
    const ItemSink = struct {
        a: std.mem.Allocator,
        list: std.ArrayList(fx.Item) = .empty,
        pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
            const matrix = w.role == .matrix or w.role == .embedding;
            const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
            var n: usize = 1;
            for (w.shape.dims[0..w.shape.rank]) |d| n *= d;
            const bytes = try s.a.alloc(u8, n * 2);
            const tag: u8 = @truncate(s.list.items.len + 1);
            for (bytes, 0..) |*b, idx| b.* = tag ^ @as(u8, @truncate(idx));
            try s.list.append(s.a, .{ .name = key, .dtype = "BF16", .shape = w.shape, .bytes = bytes });
        }
    };
    var sink: ItemSink = .{ .a = mem };
    var p: cfg.Problem = .{};
    try weights.walkMtpLayout(&c, true, &sink, &p);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try fx.image(mem, sink.list.items, null) });
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const ck = try @import("core").checkpoint.Checkpoint.openModel(a, t.io, path);
    var r: @import("reader.zig").Reader = .{ .a = a, .checkpoint = ck, .header = .empty, .namespace = .causal, .stats = .{} };
    defer r.close();
    r.header = try r.checkpoint.files.items[0].names.clone(a);
    try t.expect(weights.mtpSplit(&c, r.header));
    try weights.admitMtp(a, &c, r.header, &p);
    const P = @import("device_weights.zig").Placed(fake.B);
    const bytes = try P.measurePart(a, &r, &c, .mtp, &p);
    var b: fake.B = .{};
    try t.expectError(error.Qwen4WeightsDoNotFit, P.openPart(a, &b, &r, &c, .mtp, bytes - 1, &p));
    try t.expectEqual(@as(usize, 0), b.held);
    var w = try P.openPart(a, &b, &r, &c, .mtp, bytes, &p);
    defer w.deinitDrained();
    var m = try @import("model.zig").Model(fake.B).mtp(a, &w, &p);
    defer m.deinit();
    try t.expectEqual(c.experts, m.experts.len);
    for ([_]usize{ 0, 3, c.experts - 1 }) |e| {
        const x = m.experts[e];
        const g = (try r.get(try std.fmt.allocPrint(mem, experts ++ "{d}.gate_proj.weight", .{e}))).bytes;
        const u = (try r.get(try std.fmt.allocPrint(mem, experts ++ "{d}.up_proj.weight", .{e}))).bytes;
        const d = (try r.get(try std.fmt.allocPrint(mem, experts ++ "{d}.down_proj.weight", .{e}))).bytes;
        try t.expectEqualSlices(u8, g, x.gate.weight);
        try t.expectEqualSlices(u8, u, x.up.weight);
        try t.expectEqualSlices(u8, d, x.down.weight);
        try t.expectEqual(@as(c_int, @intCast(c.intermediate)), x.gate.params.n);
        try t.expectEqual(@as(c_int, @intCast(c.hidden)), x.down.params.n);
    }
}
