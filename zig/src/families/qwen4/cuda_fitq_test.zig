const std = @import("std");
const C = @import("cuda");
const storage = @import("cuda_fitq_storage.zig");
const contract = @import("cuda_fitq_contract.zig");
const fq = @import("core").checkpoint.fitq_model.format;
const core = @import("core");
const fixture = @import("cuda_fitq_fixture.zig");
const loader = @import("cuda_fitq_reader.zig");
const cfg = @import("config.zig");
const dflash2 = @import("dflash2.zig");
const qwen_weights = @import("weights.zig");
const t = std.testing;

test "Qwen4 CUDA FITQ: each public code uses the shipped CUDA encoding" {
    for (std.enums.values(fq.Code)) |cd| {
        const r: contract.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 128, 512, 1, 1, 1 }, .code = cd };
        const gpu = try storage.code(C, &r);
        try std.testing.expectEqual(@as(u32, cd.spec().W), gpu.words());
    }
}

test "Qwen4 CUDA FITQ: every rate and rot_128 rot_256 rot_512 validate their exact payload sizes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"w\",\"experts\":\"e\",\"head\":\"w\",\"layers\":\"model.layers.\"}" });
    for ([_]usize{ 128, 256, 512 }) |rot| {
        const sn = try std.fmt.allocPrint(a, "s.{d}", .{rot});
        try fixture.addSigns(&f, sn, 512, rot);
        for (std.enums.values(C.fitq.Code)) |code| {
            if (!code.isV1()) continue;
            const name = try std.fmt.allocPrint(a, "w.{s}.{d}", .{ @tagName(code), rot });
            const cd = if (code == .plain8) null else fq.Code.parse(@tagName(code)).?;
            try fixture.addMatrix(&f, name, cd, 128, 512, rot, sn);
            try f.set(name, "rot_out", "128");
            const signs = try a.alloc(u8, 16);
            @memset(signs, 0);
            try f.tensor(name).parts.append(a, .{ .name = "out_signs", .bytes = signs });
        }
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, dir);
    defer ck.close();
    const index = ck.fitq.?;
    for (index.records) |*r| {
        if (r.kind == .signs) continue;
        try contract.matrix(index, r, 128, 512);
        const code = try storage.code(C, r);
        try t.expect((try storage.MatrixLayout.of(C, .{ .first = r }, true, 0)).output_signs != null);
        try t.expectEqual(C.fitq.fileBytes(code, 128, 512), contract.rawBytes(r).len);
        try t.expect((try storage.matrixBytes(C, .{ .first = r }, true)) >= try C.fitq.layout(code, 128, 512));
    }
}

fn inventory(a: std.mem.Allocator, r: *@import("reader.zig").Reader, c: *const cfg.Config) !contract.Inventory {
    var problem: cfg.Problem = .{};
    return contract.inventory(a, r.checkpoint.fitq.?, c, r.namespace, r.header, &problem);
}

test "Qwen4 CUDA FITQ: DFlash2 startup binds FITQ target before validating drafter config" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, false, false);
    var target_tmp = t.tmpDir(.{});
    defer target_tmp.cleanup();
    try fixture.write(target_tmp, &f, .{});
    const target = try target_tmp.dir.realPathFileAlloc(t.io, ".", a);
    var drafter_tmp = t.tmpDir(.{});
    defer drafter_tmp.cleanup();
    const drafter = try drafter_tmp.dir.realPathFileAlloc(t.io, ".", a);

    var p: cfg.Problem = .{};
    try t.expectError(error.UnsupportedQwen4, dflash2.startup(
        a,
        t.io,
        target,
        drafter,
        &c,
        qwen_weights.SharedExpert.safetensors,
        .{ .runs = true },
        &p,
    ));
    try t.expect(std.mem.startsWith(u8, p.name(), "DFlash2 config.json"));
}

test "Qwen4 CUDA FITQ: real reader and placement classify exact and coded dense records without expanding matrices" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, false, false);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try t.expect(try loader.marked(t.io, dir));
    var p: cfg.Problem = .{};
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const inv = try inventory(t.allocator, &r, &c);
    defer contract.freeInventory(t.allocator, inv);
    try t.expect(inv.dense.len > 0);
    try t.expectEqual(@as(usize, 0), inv.layers.len);
    const exact = try r.get("model.embed_tokens.weight");
    try t.expect(exact.is(.bf16, &.{ c.vocab, c.hidden }));
    const coded_head = r.checkpoint.fitq.?.find("lm_head.weight").?;
    try t.expect(contract.coded(coded_head));
    try t.expectError(error.UnsupportedFitqKind, r.get("lm_head.weight"));
    try t.expectEqual(@as(usize, 0), loader.rowCount(&r));
    const B = struct {
        pub const Buffer = struct { len: usize };
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn upload(_: *@This(), _: []const u8) !Buffer {
            return error.UnexpectedDeviceCall;
        }
        pub fn release(_: *@This(), _: Buffer) void {
            unreachable;
        }
    };
    const bytes = try @import("device_weights.zig").Placed(B).measure(t.allocator, &r, &c, &p);
    var expected: usize = 4;
    for (r.checkpoint.fitq.?.records) |record| {
        if (record.kind == .exact and record.rank != 2) expected += record.numel() * 4;
        if (record.kind == .exact and record.rank == 2 and !std.mem.endsWith(u8, record.name, "embed_tokens.weight")) expected += record.parts.data.len;
    }
    try t.expectEqual(expected, bytes);
    const plan = try storage.Plan.of(C, inv, r.checkpoint.fitq.?, &c, 16, 16);
    try t.expectEqual(inv.dense.len, plan.count);
    try t.expectEqual((try plan.kept()) + plan.staging + plan.ones, try plan.required());
}

test "Qwen4 CUDA FITQ: inter-matrix padding is charged for twenty narrow projections" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try fixture.config(arena.allocator());
    defer c.deinit();
    const raw: [64]u8 = @splat(0);
    const scales: [32]u8 = @splat(0);
    const r: contract.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 16, 16, 1, 1, 1 }, .code = .t2, .unit = 0.125, .parts = .{ .streams = &raw, .s_row = &scales } };
    const dense: [20]contract.Projection = @splat(.{ .first = &r });
    const inv: contract.Inventory = .{ .dense = &dense, .layers = &.{}, .stats = .{} };
    const plan = try storage.Plan.of(C, inv, .{ .records = &.{r} }, &c, 16, 16);
    try t.expectEqual(@as(usize, 20 * (2048 + 256)), plan.buf);
    try t.expectEqual(@as(usize, 256), plan.staging);
    try t.expectEqual(@as(usize, 256), plan.ones);
    const offsets = try storage.MatrixLayout.of(C, dense[0], false, 7);
    try t.expectEqual(@as(usize, 256), offsets.weight);
    try t.expectEqual(@as(usize, 2304), offsets.scales);
    try t.expectEqual(@as(usize, 2336), offsets.end);
}

test "Qwen4 CUDA FITQ: int8row embedding bytes decode exactly and reuse one owned table" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, false, false);
    for (f.tensors.items, 0..) |record, i| if (std.mem.eql(u8, record.name, "model.embed_tokens.weight")) {
        _ = f.tensors.orderedRemove(i);
        break;
    };
    const bytes = try a.alloc(u8, c.vocab * c.hidden);
    for (bytes, 0..) |*b, i| b.* = ([_]u8{ 0, 128, 129, 255 })[i % 4];
    const scales = try a.alloc(u8, c.vocab * 2);
    for (0..c.vocab) |i| std.mem.writeInt(u16, scales[2 * i ..][0..2], 0x3800, .little);
    try f.add("model.embed_tokens.weight", "int8row", &.{ c.vocab, c.hidden }, &.{}, &.{
        .{ .name = "u8", .bytes = bytes }, .{ .name = "scale", .bytes = scales },
    });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const one = try r.get("model.embed_tokens.weight");
    const two = try r.get("model.embed_tokens.weight");
    try t.expectEqual(one.bytes.ptr, two.bytes.ptr);
    try t.expectEqual(@as(usize, 1), loader.rowCount(&r));
    for (0..c.vocab * c.hidden) |i| {
        const want: u16 = ([_]u16{ 0xc280, 0, 0x3f00, 0x427e })[i % 4];
        try t.expectEqual(want, std.mem.readInt(u16, one.bytes[2 * i ..][0..2], .little));
    }
    c.tie_embeddings = true;
    try t.expectError(error.UnsupportedQwen4, loader.open(t.allocator, t.io, dir, &c, &p));
    try t.expectEqualStrings("FITQ tied embeddings require exact records", p.name());
}

test "Qwen4 CUDA FITQ: ordinary CUDA reader retains the same exact headers tensors and placement bytes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try @import("reader_fixture.zig").write(tmp, a, &c, false);
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var direct = try @import("reader.zig").Reader.openMaps(t.allocator, t.io, dir, &c, .safetensors, false, &p);
    defer direct.close();
    var cuda = try @import("cuda_gpu.zig").Gpu(C).openReader(t.allocator, t.io, dir, &c, .safetensors, &p);
    defer cuda.close();
    try t.expect(cuda.checkpoint.fitq == null);
    try t.expectEqual(@as(usize, 0), loader.rowCount(&cuda));
    try t.expectEqualDeep(direct.stats, cuda.stats);
    try t.expectEqual(direct.header.count(), cuda.header.count());
    for (direct.header.keys(), direct.header.values()) |name, entry| {
        try t.expectEqualDeep(entry, cuda.header.get(name).?);
        try t.expectEqualSlices(u8, (try direct.get(name)).bytes, (try cuda.get(name)).bytes);
    }
}

test "Qwen4 CUDA FITQ: fused and separate MoE records have identical storage plans for uniform and mixed rates" {
    for ([_]bool{ false, true }) |mixed| {
        var plans: [2]storage.Plan = undefined;
        for ([_]bool{ false, true }, &plans) |split, *plan| {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var c = try fixture.config(a);
            defer c.deinit();
            c.experts = 256;
            c.top_k = 8;
            var f = try fixture.model(a, &c, split, mixed);
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            try fixture.write(tmp, &f, .{});
            const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
            var p: cfg.Problem = .{};
            var r = try loader.open(t.allocator, t.io, dir, &c, &p);
            defer r.close();
            const inv = try inventory(t.allocator, &r, &c);
            defer contract.freeInventory(t.allocator, inv);
            try t.expectEqual(@as(usize, 1), inv.layers.len);
            try t.expectEqual(@as(usize, 256), inv.layers[0].len);
            const first = inv.layers[0][0];
            try t.expectEqual(@as(usize, 256), first.gu.n());
            try t.expectEqual(split, first.gu.second != null);
            try t.expectEqual(@as(usize, 512), first.down.n());
            plan.* = try storage.Plan.of(C, inv, r.checkpoint.fitq.?, &c, 16, 16);
            const tables = 2 * 256 * @sizeOf(C.fitq.moe.W) + 256 * 4 * (c.intermediate / 32) + @as(usize, if (mixed) 512 else 0);
            try t.expectEqual(tables, plan.tables);
            try t.expectEqual(try storage.moeWorkBytes(C, 16, 8, 256, 128, 512), plan.moe_work);
            try t.expectEqual(@as(usize, 16 * 8 * 512 * @sizeOf(f32)), plan.expert_out);
            try t.expectEqual((try @import("cuda_safetensors_experts.zig").planLayout(16, 257, C.grouped.small)).total, plan.router);
            var expected_buf: usize = 0;
            var raw_most: usize = 256;
            for (r.checkpoint.fitq.?.records) |record| if (record.kind == .signs) {
                expected_buf = (try storage.alignUp(expected_buf, 16)) + record.parts.bits.len;
            };
            for (inv.dense) |m| {
                expected_buf = (try storage.alignUp(expected_buf, 256)) + try storage.matrixBytes(C, m, true);
                raw_most = @max(raw_most, (try storage.alignUp(m.raw(), 256)));
            }
            for (inv.layers[0]) |e| {
                expected_buf = (try storage.alignUp(expected_buf, 256)) + try storage.matrixBytes(C, e.gu, false);
                expected_buf = (try storage.alignUp(expected_buf, 256)) + try storage.matrixBytes(C, e.down, false);
                raw_most = @max(raw_most, (try storage.alignUp(@max(e.gu.raw(), e.down.raw()), 256)));
            }
            try t.expectEqual((try storage.alignUp(expected_buf, 256)), plan.buf);
            try t.expectEqual(raw_most, plan.staging);
        }
        try t.expectEqualDeep(plans[0], plans[1]);
    }
}

test "Qwen4 CUDA FITQ: corrupt checksums missing tensors unsupported kinds and incompatible gate-up fail closed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, false, false);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    try fixture.write(tmp, &f, .{ .flip = .{ "lm_head.weight", "streams", 0 } });
    try t.expectError(error.TensorHashMismatch, loader.open(t.allocator, t.io, dir, &c, &p));
    try fixture.write(tmp, &f, .{ .flip = .{ "model.embed_tokens.weight", "data", 0 } });
    try t.expectError(error.TensorHashMismatch, loader.open(t.allocator, t.io, dir, &c, &p));
    try f.set("lm_head.weight", "kind", "\"future\"");
    try fixture.write(tmp, &f, .{});
    if (loader.open(t.allocator, t.io, dir, &c, &p)) |value| {
        var r = value;
        r.close();
        return error.TestExpectedError;
    } else |_| {}
    f = try fixture.model(a, &c, false, false);
    for (f.tensors.items, 0..) |record, i| if (std.mem.eql(u8, record.name, "lm_head.weight")) {
        _ = f.tensors.orderedRemove(i);
        break;
    };
    try fixture.write(tmp, &f, .{});
    try t.expectError(error.UnsupportedQwen4, loader.open(t.allocator, t.io, dir, &c, &p));
    try t.expectEqualStrings("lm_head.weight", p.name());
    f = try fixture.model(a, &c, false, false);
    try fixture.write(tmp, &f, .{});
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const index = r.checkpoint.fitq.?;
    const m = index.find("lm_head.weight").?;
    var bad = m.*;
    bad.kind = .int8row;
    try t.expectError(error.UnsupportedFitqKind, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = m.*;
    bad.parts.s_row = &.{};
    try t.expectError(error.FitqMissingPart, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = m.*;
    bad.rot_in = 512;
    bad.sign_in = "absent";
    try t.expectError(error.FitqMissingPart, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = m.*;
    bad.rot_out = 128;
    try t.expectError(error.FitqMissingPart, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad.rot_out = 256;
    try t.expectError(error.FitqShape, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = m.*;
    bad.unit = 0.25;
    try t.expectError(error.FitqIncompatibleGateUp, contract.fuse(index, m, &bad, 128, 512));
}

test "Qwen4 CUDA FITQ: folder admission refuses missing siblings competing weights and partial models" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.config(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, false, false);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    try fixture.write(tmp, &f, .{});
    try tmp.dir.deleteFile(t.io, "config.json");
    try t.expectError(error.MissingConfig, loader.open(t.allocator, t.io, dir, &c, &p));
    try fixture.write(tmp, &f, .{});
    try tmp.dir.deleteFile(t.io, "tokenizer.json");
    try t.expectError(error.MissingTokenizer, loader.open(t.allocator, t.io, dir, &c, &p));
    try fixture.write(tmp, &f, .{});
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "{}" });
    try t.expectError(error.AmbiguousFolder, loader.open(t.allocator, t.io, dir, &c, &p));
    try tmp.dir.deleteFile(t.io, "model.safetensors");
    try f.meta.append(a, .{ .key = "partial", .text = "{\"ends\":false,\"layers\":[0]}" });
    try fixture.write(tmp, &f, .{});
    try t.expectError(error.PartialModel, loader.open(t.allocator, t.io, dir, &c, &p));
}

test "Qwen4 CUDA FITQ: expert aliases resolve once and missing or ambiguous gate-up is refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"w\",\"experts\":\"e\",\"head\":\"w\",\"layers\":\"model.layers.\"}" });
    try fixture.addSigns(&f, "s.gu", 512, 512);
    try fixture.addSigns(&f, "s.down", 128, 128);
    const pre = "model.layers.0.mlp.experts.0.";
    try fixture.addMatrix(&f, pre ++ "gate.weight", .t3p5, 128, 512, 512, "s.gu");
    try fixture.addMatrix(&f, pre ++ "up.weight", .t3p5, 128, 512, 512, "s.gu");
    try fixture.addMatrix(&f, pre ++ "gate_up.weight", .t4, 256, 512, 512, "s.gu");
    try fixture.addMatrix(&f, pre ++ "down.weight", null, 512, 128, 128, "s.down");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp, &f, .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, dir);
    defer ck.close();
    try t.expectError(error.FitqAmbiguousExpert, contract.expert(ck.fitq.?, "model.", 0, 0, 128, 512));
    var records: std.ArrayList(contract.Record) = .empty;
    for (ck.fitq.?.records) |r| if (!std.mem.eql(u8, r.name, pre ++ "gate_up.weight")) try records.append(a, r);
    const index: fq.Index = .{ .records = records.items };
    const e = try contract.expert(index, "model.", 0, 0, 128, 512);
    try t.expectEqualStrings(pre ++ "gate.weight", e.gu.first.name);
    try t.expectEqualStrings(pre ++ "up.weight", e.gu.second.?.name);
    try t.expectEqualStrings(pre ++ "down.weight", e.down.first.name);
    for (records.items, 0..) |r, i| if (std.mem.eql(u8, r.name, pre ++ "up.weight")) {
        _ = records.orderedRemove(i);
        break;
    };
    try t.expectError(error.MissingTensor, contract.expert(.{ .records = records.items }, "model.", 0, 0, 128, 512));
}

test "Qwen4 CUDA FITQ: ordinary checkpoints bypass detection with no allocation or FITQ parsing" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    for ([_][]const u8{ "model.safetensors", "model.exl3", "model.exlr8", "moe_L00.tfp6", "nvfp4.bin" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "not a FITQ container" });
        try t.expect(!try loader.marked(t.io, dir));
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.fitq", .data = "broken" });
    try t.expect(try loader.marked(t.io, dir));
}

test "Qwen4 CUDA FITQ: admission overflow returns errors before allocation" {
    const max = std.math.maxInt(usize);
    try t.expectEqual(max - 255, try storage.alignUp(max - 255, 256));
    try t.expectError(error.Overflow, storage.alignUp(max - 254, 256));
    try t.expectError(error.FitqShape, storage.alignUp(1, 0));
    try t.expectEqual(@as(usize, 65536), try storage.expertOutputBytes(1, 8, 2048));
    try t.expectError(error.Overflow, storage.expertOutputBytes(max / 4 + 1, 1, 1));
    try t.expectError(error.Overflow, storage.moeWorkBytes(C, 128, max, 256, 512, 2048));
    try t.expectError(error.Overflow, storage.moeWorkBytes(C, 1, 8, max, 512, 2048));
    try t.expectError(error.Overflow, storage.moeWorkBytes(C, 1, 8, 256, max / 16, 2048));
    try t.expectError(error.Overflow, storage.moeWorkBytes(C, 1, 8, 256, 512, max));
    inline for (.{ "dense_work", "dense_once", "moe_work", "expert_out", "tables", "router" }) |field| {
        var plan: storage.Plan = .{ .buf = max };
        @field(plan, field) = 1;
        try t.expectError(error.Overflow, plan.kept());
        try t.expectError(error.Overflow, plan.required());
    }
    try t.expectError(error.Overflow, (storage.Plan{ .buf = max - 511 }).required());
    var r: contract.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 128, 16, 1, 1, 1 }, .code = .t2 };
    try t.expectError(error.Overflow, storage.MatrixLayout.of(C, .{ .first = &r }, false, max));
    try t.expectError(error.Overflow, storage.MatrixLayout.of(C, .{ .first = &r }, false, max - 255));
    try t.expectError(error.Overflow, storage.MatrixLayout.of(C, .{ .first = &r }, false, max - 2303));
    r.shape[0] = max;
    try t.expectError(error.Overflow, storage.MatrixLayout.of(C, .{ .first = &r, .second = &r }, false, 0));
    r.shape[0] = 128;
    r.shape[1] = max;
    const experts = [_]contract.Expert{.{ .gu = .{ .first = &r }, .down = .{ .first = &r } }};
    try t.expectError(error.Overflow, storage.layerBytes(C, &experts));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try fixture.config(arena.allocator());
    defer c.deinit();
    const inv: contract.Inventory = .{ .dense = &.{}, .layers = &.{}, .stats = .{} };
    const fake: [*]const u8 = @ptrFromInt(16);
    const signs = [_]contract.Record{
        .{ .name = "s", .kind = .signs, .layer = 0, .role = "", .rank = 0, .shape = @splat(1), .parts = .{ .bits = fake[0 .. max - 31] } },
        .{ .name = "t", .kind = .signs, .layer = 0, .role = "", .rank = 0, .shape = @splat(1), .parts = .{ .bits = fake[0..32] } },
    };
    try t.expectError(error.Overflow, storage.Plan.of(C, inv, .{ .records = &signs }, &c, 16, 16));
    try t.expectError(error.Overflow, storage.Plan.of(C, inv, .{ .records = &.{} }, &c, 16, std.math.maxInt(u32)));
    r.shape[1] = 16;
    r.parts.streams = fake[0..max];
    const dense = [_]contract.Projection{.{ .first = &r, .second = &r }};
    try t.expectError(error.Overflow, storage.Plan.of(C, .{ .dense = &dense, .layers = &.{}, .stats = .{} }, .{ .records = &.{} }, &c, 16, 16));
}

test "Qwen4 CUDA FITQ: competing family markers fail before container parsing or legacy dispatch" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try fixture.config(arena.allocator());
    defer c.deinit();
    var f = try fixture.model(arena.allocator(), &c, false, false);
    for ([_][]const u8{ "experts.tffp5", "moe_L00.tffp6", "pw_v5_tables.bin", "dense/exlr8-vocab.safetensors" }) |marker| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(t.io, "dense");
        try tmp.dir.writeFile(t.io, .{ .sub_path = marker, .data = "unread legacy source" });
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
        try t.expect(!try loader.marked(t.io, dir));
        var p: cfg.Problem = .{};
        try fixture.write(tmp, &f, .{});
        try t.expectError(error.AmbiguousFolder, loader.open(t.allocator, t.io, dir, &c, &p));
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.fitq", .data = "invalid container" });
        try t.expectError(error.AmbiguousFolder, loader.marked(t.io, dir));
        try t.expectError(error.AmbiguousFolder, loader.open(t.allocator, t.io, dir, &c, &p));
        try t.expectError(error.AmbiguousFolder, @import("cuda_gpu.zig").Gpu(C).openReader(t.allocator, t.io, dir, &c, .safetensors, &p));
    }
    const engine = @embedFile("engine.zig");
    const marker = std.mem.indexOf(u8, engine, "const fitq_marked =").?;
    try t.expect(marker < std.mem.indexOf(u8, engine, "const use_tfp6 =").?);
    try t.expect(marker < std.mem.indexOf(u8, engine, "try G.tfp6Bytes").?);
    try t.expect(std.mem.indexOf(u8, engine, "!fitq_marked and !use_exl3") != null);
    try t.expect(std.mem.indexOf(u8, engine, "const exlr8 = !use_fitq and") != null);
}

const ActivationRecorder = struct {
    pub const Function = u8;
    pub const Stream = C.Stream;
    pub const Args = C.Args;
    pub const fitq = C.fitq;
    var calls: usize = 0;
    var result: f32 = 0;
    pub const launch = struct {
        pub fn launch(f: u8, config: C.launch.Config, _: Stream, args: *Args) !void {
            try t.expectEqual(@as(u8, 7), f);
            try t.expectEqual(@as(u32, 1), config.grid.x);
            try t.expectEqual(@as(u32, 2), config.grid.y);
            try t.expectEqual(@as(u32, 256), config.block.x);
            try t.expectEqual(@as(u64, 4096 + calls * 512 * 4), args.integer(0).?);
            try t.expectEqual(@as(u64, 4096 + calls * 512 * 4 + 512 * 2), args.integer(1).?);
            try t.expectEqual(@as(u64, 32768 + calls * 512 * 2), args.integer(2).?);
            try t.expectEqual(@as(u64, 512), args.integer(3).?);
            try t.expectEqual(@as(u64, 0), args.integer(4).?);
            const round = core.bf16_round.round32;
            const gate: f32 = 1;
            const up: f32 = 1.0078125;
            result = round(round(gate / (1 + @exp(-gate))) * up);
            calls += 1;
        }
    };
};

test "Qwen4 CUDA FITQ: every call supplies Act and preserves the intermediate BF16 SiLU witness" {
    const A = @import("cuda_fitq_activation.zig").Activation(ActivationRecorder);
    const activation: A = .{ .function = 7 };
    ActivationRecorder.calls = 0;
    for ([_]u32{ 1, 2, 16, 128 }) |rows| {
        const call = activation.call(.{ .x = 16, .ldx = 2048, .rows = rows, .topk = 8, .picks = 32, .plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 }, .y = 64, .ldy = 2048 });
        try t.expect(call.act != null and call.act_rot == null and call.softcap == null);
        const act = call.act.?;
        const driver: C.Driver = undefined;
        ActivationRecorder.calls = 0;
        try act.f(act.ctx, .{ .d = &driver, .handle = null }, 4096, 32768, rows * 8, 512);
        try t.expectEqual(@as(usize, rows * 8), ActivationRecorder.calls);
        try t.expectEqual(@as(f32, 0.734375), ActivationRecorder.result);
    }
    const round = core.bf16_round.round32;
    try t.expectEqual(@as(f32, 0.73828125), round((1 / (1 + @exp(@as(f32, -1)))) * 1.0078125));
    const source = @embedFile("cuda_fitq_weights.zig");
    try t.expect(std.mem.indexOf(u8, source, "self.activation.?.call(") != null);
    try t.expect(std.mem.indexOf(u8, source, "module.function(\"qwen4_dense_act\")") != null);
    const kernels = @embedFile("../../../kernels/cuda/qwen4_hc.cu");
    try t.expect(std.mem.indexOf(u8, kernels, "tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gate[at]))))*tf_wo_bf(up[at]))") != null);
}

test "Qwen4 CUDA FITQ 2.0: code2 mapping, dense group coalescing, QMMF eligibility, and WY GDN bounds" {
    const cases = [_]struct { fq.v2.Code, C.fitq.Code }{
        .{ .fq2, .fq2 }, .{ .fq2p5, .fq2p5 }, .{ .fq3, .fq3 }, .{ .fq3p5, .t3p5 }, .{ .fq4, .t4 }, .{ .fq5, .t5 }, .{ .fq5p5, .fq5p5 }, .{ .fq6, .fq6 },
    };
    for (cases) |tc| {
        const r: contract.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 128, 512, 1, 1, 1 }, .code2 = tc[0] };
        try t.expectEqual(tc[1], try storage.code(C, &r));
    }
    const unsupported: contract.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 128, 512, 1, 1, 1 }, .code2 = .fq1 };
    try t.expectError(error.UnsupportedFitqCode, storage.code(C, &unsupported));
    try t.expectEqual(@as(u32, 2048), storage.cap(2048));
    try t.expectEqual(@as(u32, 2048), storage.cap(4096));

    const r_q: contract.Record = .{ .name = "model.layers.0.self_attn.q_proj.weight", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 8192, 2048, 1, 1, 1 }, .code2 = .fq6, .rot_in = 128, .sign_in = "s" };
    const r_k: contract.Record = .{ .name = "model.layers.0.self_attn.k_proj.weight", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 512, 2048, 1, 1, 1 }, .code2 = .fq6, .rot_in = 128, .sign_in = "s" };
    const r_v: contract.Record = .{ .name = "model.layers.0.self_attn.v_proj.weight", .kind = .@"packed", .layer = 0, .role = "", .rank = 2, .shape = .{ 512, 2048, 1, 1, 1 }, .code2 = .fq6, .rot_in = 128, .sign_in = "s" };
    const grp = [_]contract.Projection{ .{ .first = &r_q }, .{ .first = &r_k }, .{ .first = &r_v } };
    try t.expectEqual(@as(usize, 3), storage.denseGroupLen(&grp, 0));

    const qmmf_bf16 = @import("cuda_qmmf_bf16.zig");
    try t.expect(qmmf_bf16.eligibleShape(256, 8192, 0x1000, 256 * 8192 * 2));
    try t.expect(!qmmf_bf16.eligibleShape(248320, 2048, 0x1000, 248320 * 2048 * 2));
    try t.expect(!qmmf_bf16.eligibleShape(64, 2048, 0x1000, 64 * 2048 * 2));
    try t.expect(!qmmf_bf16.eligibleShape(256, 8192, 0x1004, 256 * 8192 * 2));
    try t.expect(!qmmf_bf16.eligibleShape(256, 8192, 0x1000, 256 * 8192 * 2 - 1));
    try t.expect(qmmf_bf16.narrowShape(4, 8192, 0x1000, 4 * 8192 * 2));
    try t.expect(qmmf_bf16.narrowShape(32, 2048, 0x1000, 32 * 2048 * 2));
    try t.expect(!qmmf_bf16.narrowShape(0, 2048, 0x1000, 4096));
    try t.expect(!qmmf_bf16.narrowShape(65, 2048, 0x1000, 65 * 2048 * 2));
    try t.expect(!qmmf_bf16.narrowShape(32, 2048, 0x1008, 32 * 2048 * 2));

    const gdn = @import("cuda_gdn.zig");
    const gp: gdn.Params = .{ .rows = 2048, .keys = 16, .values = 32, .eps = 1e-6 };
    const lay = try gdn.wyLayout(gp);
    try t.expectEqual(@as(usize, 128 << 20), lay.main_bytes);
    try t.expectEqual(@as(usize, 786432), lay.aux_bytes);
    try t.expect(gdn.wyScratchFits(gp, .{ .main = 0x10000, .main_len = lay.main_bytes, .aux = 0x20000, .aux_len = lay.aux_bytes }));
    try t.expect(!gdn.wyScratchFits(gp, .{ .main = 0x10000, .main_len = lay.main_bytes - 1, .aux = 0x20000, .aux_len = lay.aux_bytes }));
    try t.expect(!gdn.wyScratchFits(gp, .{ .main = 0x10008, .main_len = lay.main_bytes, .aux = 0x20000, .aux_len = lay.aux_bytes }));
    try t.expect(!gdn.wyScratchFits(gp, .{ .main = 0x10000, .main_len = lay.main_bytes, .aux = 0, .aux_len = lay.aux_bytes }));
}

test {
    _ = @import("cuda_decode_graph.zig");
}
