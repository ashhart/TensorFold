//! Host tests for Qwen4 Metal 3.2 FITQ 1.0 contract, reader, planner, packing and oracle parity.
const std = @import("std");
const core = @import("core");
const fitq_plan = @import("fitq_plan");
const fq = core.checkpoint.fitq_model.format;
const contract = @import("metal_fitq_contract.zig");
const loader = @import("metal_fitq_reader.zig");
const planner = @import("metal_fitq_plan.zig");
const fixture = @import("metal_fitq_fixture.zig");
const cfg = @import("config.zig");
const t = std.testing;

fn makeInputs(a: std.mem.Allocator, len: usize, seed: usize) ![]u16 {
    const x = try a.alloc(u16, len);
    for (x, 0..) |*v, i| {
        const signed: i32 = @as(i32, @intCast((i + seed) % 19)) - 9;
        v.* = planner.oracle.bf16(@as(f32, @floatFromInt(signed)) * 0.0625);
    }
    return x;
}

fn checkAligned(sp: planner.AbsoluteSpans) !void {
    try t.expectEqual(@as(u64, 0), sp.payload.offset % 256);
    try t.expectEqual(@as(u64, 0), sp.scales.offset % 256);
    try t.expectEqual(@as(u64, 0), sp.sign_in.offset % 256);
    try t.expectEqual(@as(u64, 0), sp.sign_out.offset % 256);
    try t.expectEqual(@as(u64, 0), sp.bytes % 256);
}

test "Qwen4 Metal FITQ: all codes and rotations validate exact 36-byte ABI, alignment and oracle parity" {
    try t.expectEqual(@as(usize, 36), @sizeOf(planner.Args));
    try t.expectEqual(@as(usize, 32), @offsetOf(planner.Args, "unit"));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f: fq.fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"w\",\"experts\":\"e\",\"head\":\"w\",\"layers\":\"model.layers.\"}" });
    const rots = [_]usize{ 1, 128, 256, 512 };
    for (rots, 0..) |rot, ri| {
        const sn: ?[]const u8 = if (rot == 1) null else try std.fmt.allocPrint(a, "s.{d}", .{rot});
        if (sn) |s| try fixture.addSigns(&f, s, 512, rot, @intCast(50 + ri * 17));
        for (0..8) |ci| {
            const cd: ?fq.Code = if (ci == 7) null else @fromBackingInt(@intCast(ci));
            const name = try std.fmt.allocPrint(a, "m.{d}.{d}", .{ rot, ci });
            try fixture.addMatrix(&f, name, cd, 512, 512, rot, rot, sn, @intCast(200 + ri * 31 + ci * 7));
        }
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeFolder(tmp, &f, "qwen4", .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, dir);
    defer ck.close();
    const index = ck.fitq.?;
    const x = try makeInputs(a, 512, 3);
    const want = try a.alloc(u16, 512);
    const got = try a.alloc(u16, 512);
    const scratch = try a.alloc(f32, 1024);
    for (rots) |rot| for (0..8) |ci| {
        const name = try std.fmt.allocPrint(a, "m.{d}.{d}", .{ rot, ci });
        const r = index.find(name).?;
        const proj = try contract.matrix(index, r, 512, 512);
        try t.expectEqual(@as(u32, @intCast(ci)), proj.plan.args.code);
        try t.expectEqual(@as(u32, @intCast(rot)), proj.plan.args.rot_in);
        try t.expectEqual(@as(u32, @intCast(rot)), proj.plan.args.rot_out);
        try checkAligned(try planner.AbsoluteSpans.at(0, proj.plan.layout));
        const disp = try fitq_plan.dispatch(proj.plan, 2, 1, null);
        try t.expectEqual([3]u32{ @intCast(512 / rot), 2, 1 }, disp.groups);
        const buf = try a.alloc(u8, @intCast(proj.plan.layout.bytes));
        @memset(buf, 0);
        try planner.packProjection(proj, buf);
        const desc: planner.DenseDescriptor = .{ .name = name, .layer = null, .entry_index = 0, .plan = proj.plan, .buffer_offset = 0 };
        try planner.evalDensePacked(desc, buf, 1, x, got, scratch);
        planner.oracle.gemv(r, proj.sign_in, x, want, scratch);
        try t.expectEqualSlices(u16, want, got);
    };
}

test "Qwen4 Metal FITQ: dense GDN, indexed-attention and PLE fixture packs and matches FP32/BF16 oracle" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.denseConfig(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, .{ .dense_code = .t4, .head_code = null, .dense_rot_in = 128, .dense_rot_out = 128 });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeFolder(tmp, &f, "qwen4", .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try t.expect(try loader.marked(t.io, dir));
    var p: cfg.Problem = .{};
    var opened = try loader.openWithInventory(t.allocator, t.io, dir, &c, &p);
    defer opened.reader.close();
    defer contract.freeInventory(t.allocator, opened.inventory);
    const plan = try planner.ModelPlan.build(t.allocator, opened.inventory, &c);
    defer plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), plan.layers.len);
    try t.expect(plan.model_dense.len >= 3);
    try t.expect(plan.layers[0].dense.len >= 10);
    try t.expect(plan.layers[1].dense.len >= 8);
    try t.expect(plan.layers[0].moe == null and plan.layers[1].moe == null);
    try t.expectEqual(@as(u64, 0), plan.coded_weight_bytes % 256);
    try t.expectEqual(plan.coded_weight_bytes + plan.exact_weight_bytes + plan.row_table_bytes, plan.total_weight_bytes);
    const buf = try t.allocator.alloc(u8, @intCast(plan.coded_weight_bytes));
    defer t.allocator.free(buf);
    try planner.packModel(opened.inventory, plan, buf);
    const probe_names = [_][]const u8{
        "lm_head.weight",
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.ple.key_proj.weight",
        "model.layers.0.ple.value_proj.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.self_attn.indexer.index_qk_proj.weight",
    };
    const tokens: u32 = 2;
    for (probe_names, 0..) |name, idx| {
        const desc = plan.findDense(name) orelse return error.MissingTensor;
        try checkAligned(try desc.spans());
        const disp = try desc.dispatch(tokens);
        try t.expectEqual([3]u32{ desc.plan.args.n / desc.plan.args.rot_out, tokens, 1 }, disp.groups);
        const deq = try desc.dequant();
        try deq.checkOutputs(deq.code_bytes, deq.weight_bytes);
        const k: usize = desc.plan.args.k;
        const n: usize = desc.plan.args.n;
        const x = try makeInputs(a, tokens * k, idx + 11);
        const got = try a.alloc(u16, tokens * n);
        const want = try a.alloc(u16, tokens * n);
        const scratch = try a.alloc(f32, k + n);
        try planner.evalDensePacked(desc, buf, tokens, x, got, scratch);
        const entry = opened.inventory.dense[desc.entry_index];
        for (0..tokens) |tok| {
            planner.oracle.gemv(entry.projection.first, entry.projection.sign_in, x[tok * k ..][0..k], want[tok * n ..][0..n], scratch);
        }
        try t.expectEqualSlices(u16, want, got);
    }
    const embed = try opened.reader.get("model.embed_tokens.weight");
    try t.expect(embed.is(.bf16, &.{ c.vocab, c.hidden }));
    try t.expectError(error.UnsupportedFitqKind, opened.reader.get("lm_head.weight"));
}

test "Qwen4 Metal FITQ: MoE fused and split experts pack identically and match routed oracle parity" {
    for ([_]usize{ 1, 128 }) |rot_out| {
        var totals: [2]u64 = undefined;
        for ([_]bool{ false, true }, &totals) |split, *total| {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var c = try fixture.moeConfig(a, 4, 2);
            defer c.deinit();
            var f = try fixture.model(a, &c, .{
                .dense_code = .t4,
                .head_code = null,
                .gu_code = .t3p5,
                .down_code = null,
                .dense_rot_in = 128,
                .dense_rot_out = 1,
                .moe_gu_rot_in = 512,
                .moe_gu_rot_out = rot_out,
                .moe_down_rot_in = 128,
                .moe_down_rot_out = rot_out,
                .split_experts = split,
                .short_aliases = split,
            });
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            try fixture.writeFolder(tmp, &f, "qwen4_moe", .{});
            const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
            var p: cfg.Problem = .{};
            var opened = try loader.openWithInventory(t.allocator, t.io, dir, &c, &p);
            defer opened.reader.close();
            defer contract.freeInventory(t.allocator, opened.inventory);
            const plan = try planner.ModelPlan.build(t.allocator, opened.inventory, &c);
            defer plan.deinit(t.allocator);
            total.* = plan.coded_weight_bytes;
            const buf = try t.allocator.alloc(u8, @intCast(plan.coded_weight_bytes));
            defer t.allocator.free(buf);
            try planner.packModel(opened.inventory, plan, buf);
            const routes = [_]u32{ 3, 1, 1, std.math.maxInt(u32) };
            const tokens: u32 = 2;
            const topk: u32 = 2;
            for (plan.layers, 0..) |layer, li| {
                const moe = layer.moe orelse return error.MissingTensor;
                try checkAligned(try moe.guSpans());
                try checkAligned(try moe.downSpans());
                const gu_disp = try moe.dispatchGu(tokens, topk, &routes);
                const dn_disp = try moe.dispatchDown(tokens, topk, &routes);
                try t.expectEqual([3]u32{ @intCast(2 * c.intermediate / rot_out), tokens, topk }, gu_disp.groups);
                try t.expectEqual([3]u32{ @intCast(c.hidden / rot_out), tokens, topk }, dn_disp.groups);
                const x_gu = try makeInputs(a, tokens * c.hidden, li * 13 + 1);
                const y_gu = try a.alloc(u16, tokens * topk * 2 * c.intermediate);
                const scratch = try a.alloc(f32, c.hidden + 2 * c.intermediate);
                try planner.evalMoePacked(t.allocator, moe.gu_plan, moe.gu_offset, buf, x_gu, &routes, tokens, topk, y_gu, scratch);
                const le = opened.inventory.layers[li];
                const want_row = try a.alloc(u16, 2 * c.intermediate);
                for (routes, 0..) |eid, slot| {
                    const got_row = y_gu[slot * 2 * c.intermediate ..][0 .. 2 * c.intermediate];
                    if (eid == std.math.maxInt(u32)) {
                        for (got_row) |v| try t.expectEqual(@as(u16, 0), v);
                        continue;
                    }
                    const x_tok = x_gu[(slot / topk) * c.hidden ..][0..c.hidden];
                    const ex = le.experts[eid];
                    if (ex.gu.second) |up| {
                        planner.oracle.gemv(ex.gu.first, ex.gu.sign_in, x_tok, want_row[0..c.intermediate], scratch);
                        planner.oracle.gemv(up, ex.gu.sign_in, x_tok, want_row[c.intermediate..][0..c.intermediate], scratch);
                    } else {
                        planner.oracle.gemv(ex.gu.first, ex.gu.sign_in, x_tok, want_row, scratch);
                    }
                    try t.expectEqualSlices(u16, want_row, got_row);
                }
                const x_dn = try makeInputs(a, tokens * c.intermediate, li * 17 + 5);
                const y_dn = try a.alloc(u16, tokens * topk * c.hidden);
                try planner.evalMoePacked(t.allocator, moe.down_plan, moe.down_offset, buf, x_dn, &routes, tokens, topk, y_dn, scratch);
                const want_dn = try a.alloc(u16, c.hidden);
                for (routes, 0..) |eid, slot| {
                    const got_row = y_dn[slot * c.hidden ..][0..c.hidden];
                    if (eid == std.math.maxInt(u32)) {
                        for (got_row) |v| try t.expectEqual(@as(u16, 0), v);
                        continue;
                    }
                    const ex = le.experts[eid];
                    planner.oracle.gemv(ex.down.first, ex.down.sign_in, x_dn[(slot / topk) * c.intermediate ..][0..c.intermediate], want_dn, scratch);
                    try t.expectEqualSlices(u16, want_dn, got_row);
                }
            }
        }
        try t.expectEqual(totals[0], totals[1]);
    }
}

test "Qwen4 Metal FITQ: 35B-A3B mixed t3p5/plain8 unified-memory budgeting admits 24 GiB and refuses 16 GiB" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tfq-ultra-config.json"), &p);
    defer c.deinit();
    const with_ple = try planner.estimateProfile(&c, .{});
    try t.expect(with_ple.ple_table_bytes > 0);
    try t.expectEqual(@as(usize, 40), with_ple.moe_layers);
    try t.expect(with_ple.dense_count > 300);
    c.ple_count = 0;
    c.ple = @splat(false);
    const est = try planner.estimateProfile(&c, .{
        .dense_code = 7,
        .moe_gu_code = 3,
        .moe_down_code = 3,
        .head_code = 7,
        .rot_in = 128,
        .rot_out = 1,
        .moe_gu_rot_in = 512,
        .moe_gu_rot_out = 1,
        .moe_down_rot_in = 512,
        .moe_down_rot_out = 1,
        .embed_plain8 = true,
    });
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 0), est.ple_table_bytes);
    try t.expect(est.total_weights > 15 * gib and est.total_weights < 17 * gib);
    try t.expect(est.coded_weights > std.math.maxInt(u32));
    const act = try planner.scratchBytes(&c, 16);
    try t.expectEqual(@as(u64, 0), act % 256);
    const budget = est.budget(gib, act, gib / 4, gib);
    const used = try budget.admit(24 * gib, 22 * gib);
    try t.expectEqual(est.total_weights + gib + act + gib / 4 + gib, used);
    try t.expectError(error.ResidencyBudget, budget.admit(16 * gib, 16 * gib));
    try t.expectError(error.ResidencyBudget, budget.admit(24 * gib, 16 * gib));
    try t.expectError(error.BadCode, planner.estimateProfile(&c, .{ .moe_gu_code = 8 }));
    try t.expectError(error.BadRotation, planner.estimateProfile(&c, .{ .rot_in = 64 }));
    try t.expectError(error.BadRotation, planner.estimateProfile(&c, .{ .moe_gu_rot_in = 1024 }));
    const huge = planner.Args{ .n = 0xFFFFFFF0, .k = 0xFFFFFFF0, .code = 0, .rot_in = 1, .rot_out = 1, .experts = 2, .tokens = 1, .topk = 1, .unit = 0.0625 };
    _ = try fitq_plan.storage(huge);
    try t.expectError(error.Overflow, fitq_plan.dequantize(huge));
}

test "Qwen4 Metal FITQ: int8row embedding and PLE decode exact BF16 and tied non-exact embedding refuses" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.denseConfig(a);
    defer c.deinit();
    var f = try fixture.model(a, &c, .{ .int8_embed = true, .int8_ple = true });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeFolder(tmp, &f, "qwen4", .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var opened = try loader.openWithInventory(t.allocator, t.io, dir, &c, &p);
    defer opened.reader.close();
    defer contract.freeInventory(t.allocator, opened.inventory);
    try t.expectEqual(@as(usize, 2), opened.inventory.row_tables.len);
    const plan = try planner.ModelPlan.build(t.allocator, opened.inventory, &c);
    defer plan.deinit(t.allocator);
    try t.expect(plan.row_table_bytes > 0);
    const one = try opened.reader.get("model.embed_tokens.weight");
    const two = try opened.reader.get("model.embed_tokens.weight");
    try t.expectEqual(one.bytes.ptr, two.bytes.ptr);
    const ple_t = try opened.reader.get("model.layers.0.ple.ple_embedding.ngram_embedding.weight");
    try t.expectEqual(@as(usize, 2), ple_t.rank);
    c.tie_embeddings = true;
    try t.expectError(error.UnsupportedQwen4, loader.open(t.allocator, t.io, dir, &c, &p));
    try t.expectEqualStrings("FITQ tied embeddings require exact records", p.name());
}

test "Qwen4 Metal FITQ: malformed records, unsupported rotations, mixed experts and folders fail closed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.moeConfig(a, 4, 2);
    defer c.deinit();
    var f = try fixture.model(a, &c, .{ .dense_rot_in = 128, .moe_gu_rot_in = 512, .moe_down_rot_in = 128 });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    try fixture.writeFolder(tmp, &f, "qwen4_moe", .{});
    var opened = try loader.openWithInventory(t.allocator, t.io, dir, &c, &p);
    defer opened.reader.close();
    defer contract.freeInventory(t.allocator, opened.inventory);
    const index = opened.reader.checkpoint.fitq.?;
    const head = index.find("lm_head.weight").?;
    var bad = head.*;
    bad.kind = .int8row;
    try t.expectError(error.UnsupportedKind, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = head.*;
    bad.kind = .plain8;
    bad.code = .t4;
    try t.expectError(error.BadCode, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = head.*;
    bad.kind = .@"packed";
    bad.code = null;
    try t.expectError(error.BadCode, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = head.*;
    bad.rot_in = 64;
    bad.sign_in = null;
    try t.expectError(error.BadSigns, contract.matrix(index, &bad, c.vocab, c.hidden));
    var bad_si: contract.Record = .{ .name = "s.64", .kind = .signs, .layer = -1, .role = "signs", .rank = 1, .shape = .{ c.hidden, 1, 1, 1, 1 }, .n = c.hidden, .block = 64, .parts = .{ .bits = try fixture.signBits(a, c.hidden, 1) } };
    bad = head.*;
    bad.rot_in = 64;
    bad.sign_in = "s.64";
    try t.expectError(error.BadRotation, contract.matrix(.{ .records = &.{bad_si} }, &bad, c.vocab, c.hidden));
    bad_si.block = 1024;
    bad.rot_in = 1024;
    try t.expectError(error.BadRotation, contract.matrix(.{ .records = &.{bad_si} }, &bad, c.vocab, c.hidden));
    bad = head.*;
    bad.rot_out = 64;
    bad.parts.out_signs = try fixture.signBits(a, c.vocab, 2);
    try t.expectError(error.BadRotation, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = head.*;
    bad.parts.u8 = &.{};
    bad.parts.streams = &.{};
    try t.expectError(error.BadPartSize, contract.matrix(index, &bad, c.vocab, c.hidden));
    bad = head.*;
    const nan_scales = try a.alloc(u8, c.vocab * 2);
    @memset(nan_scales, 0xFF);
    bad.parts.s_row = nan_scales;
    try t.expectError(error.BadScale, contract.matrix(index, &bad, c.vocab, c.hidden));
    const coded_rec = index.find("model.layers.0.linear_attn.out_proj.weight").?;
    bad = coded_rec.*;
    bad.unit = 0;
    try t.expectError(error.BadUnit, contract.matrix(index, &bad, c.hidden, c.valueWidth()));
    bad = coded_rec.*;
    bad.unit = 0.1;
    try t.expectError(error.BadUnit, contract.matrix(index, &bad, c.hidden, c.valueWidth()));
    var bad_up = coded_rec.*;
    bad_up.unit = 0.125;
    try t.expectError(error.FitqIncompatibleGateUp, contract.fuse(index, coded_rec, &bad_up, c.hidden, c.valueWidth()));
    var ex_list = try a.dupe(contract.Expert, opened.inventory.layers[0].experts);
    ex_list[1].gu.plan.args.code = 7;
    try t.expectError(error.MixedExperts, contract.batchExperts(ex_list, true));
    ex_list = try a.dupe(contract.Expert, opened.inventory.layers[0].experts);
    ex_list[1].gu.plan.args.rot_in = 256;
    try t.expectError(error.FitqExpertRotation, contract.batchExperts(ex_list, true));
    const plan = try planner.ModelPlan.build(t.allocator, opened.inventory, &c);
    defer plan.deinit(t.allocator);
    var tiny: [16]u8 = @splat(0);
    try t.expectError(error.ShortOutput, planner.packModel(opened.inventory, plan, &tiny));
    const moe = plan.layers[0].moe.?;
    try t.expectError(error.BadDispatch, moe.dispatchGu(0, 2, &.{}));
    try t.expectError(error.BadRoutes, moe.dispatchGu(1, 2, &.{ 0, 99 }));
    try t.expectError(error.BadRoutes, moe.dispatchGu(1, 2, &.{0}));
    try t.expectError(error.Overflow, contract.add(std.math.maxInt(u64), 1));
    try t.expectError(error.Overflow, contract.alignUp(std.math.maxInt(u64) - 254));
    try t.expectError(error.BadDispatch, planner.scratchBytes(&c, 0));
    var bad_dir = t.tmpDir(.{});
    defer bad_dir.cleanup();
    const bad_path = try bad_dir.dir.realPathFileAlloc(t.io, ".", a);
    try fixture.writeFolder(bad_dir, &f, "qwen4_moe", .{ .flip = .{ "lm_head.weight", "u8", 0 } });
    try t.expectError(error.TensorHashMismatch, loader.open(t.allocator, t.io, bad_path, &c, &p));
    try fixture.writeFolder(bad_dir, &f, "llama", .{});
    try t.expectError(error.UnsupportedQwen4, loader.open(t.allocator, t.io, bad_path, &c, &p));
    try fixture.writeFolder(bad_dir, &f, "qwen4_moe", .{});
    try bad_dir.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = "competing" });
    try t.expectError(error.AmbiguousFolder, loader.marked(t.io, bad_path));
    try t.expectError(error.AmbiguousFolder, loader.open(t.allocator, t.io, bad_path, &c, &p));
    try bad_dir.dir.deleteFile(t.io, "moe_L00.tffp6");
    try bad_dir.dir.deleteFile(t.io, "tokenizer.json");
    try t.expectError(error.MissingTokenizer, loader.open(t.allocator, t.io, bad_path, &c, &p));
    try fixture.writeFolder(bad_dir, &f, "qwen4_moe", .{});
    try f.meta.append(a, .{ .key = "partial", .text = "{\"ends\":false,\"layers\":[0]}" });
    try fixture.writeFolder(bad_dir, &f, "qwen4_moe", .{});
    try t.expectError(error.PartialModel, loader.open(t.allocator, t.io, bad_path, &c, &p));
}

test "Qwen4 Metal FITQ: checkAllAllocationFailures leaves zero leaks across header, inventory, plan and pack" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.moeConfig(a, 2, 1);
    defer c.deinit();
    c.layers = 1;
    c.ple_count = 0;
    c.ple = @splat(false);
    var f = try fixture.model(a, &c, .{ .dense_code = .t4, .head_code = null, .gu_code = .t3p5, .down_code = .t4, .split_experts = true });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeFolder(tmp, &f, "qwen4_moe", .{});
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var p: cfg.Problem = .{};
    var r = try loader.open(t.allocator, t.io, dir, &c, &p);
    defer r.close();
    const x_gu = try makeInputs(a, c.hidden, 5);
    const routes = [_]u32{1};
    const Case = struct {
        fn run(alloc: std.mem.Allocator, rd: *const @import("reader.zig").Reader, conf: *const cfg.Config, x: []const u16, rts: []const u32) !void {
            var prob: cfg.Problem = .{};
            var hdr = try loader.buildHeader(alloc, rd.checkpoint.fitq.?);
            defer hdr.deinit(alloc);
            const inv = try contract.inventory(alloc, rd.checkpoint.fitq.?, conf, rd.namespace, hdr, &prob);
            defer contract.freeInventory(alloc, inv);
            const plan = try planner.ModelPlan.build(alloc, inv, conf);
            defer plan.deinit(alloc);
            const buf = try alloc.alloc(u8, @intCast(plan.coded_weight_bytes));
            defer alloc.free(buf);
            try planner.packModel(inv, plan, buf);
            const moe = plan.layers[0].moe.?;
            const y = try alloc.alloc(u16, 2 * conf.intermediate);
            defer alloc.free(y);
            const scratch = try alloc.alloc(f32, conf.hidden + 2 * conf.intermediate);
            defer alloc.free(scratch);
            try planner.evalMoePacked(alloc, moe.gu_plan, moe.gu_offset, buf, x, rts, 1, 1, y, scratch);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Case.run, .{ &r, &c, x_gu, &routes });
}
