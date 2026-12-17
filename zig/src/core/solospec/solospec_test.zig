//! Host unit tests, negative controls, and OOM unwind checks for core SoloSpec contracts.
const std = @import("std");
const st = @import("../safetensors.zig");
const bf16 = @import("bf16_round");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const sideband = @import("sideband.zig");
const schedule = @import("schedule.zig");
const tree_head = @import("tree_head.zig");
const t = std.testing;

const qwen38_adapter_json =
    \\{"peft_type":"LORA","r":128,"lora_alpha":256,"bias":"none","fan_in_fan_out":false,
    \\"lora_bias":false,"use_dora":false,"use_rslora":false,"rank_pattern":{},"alpha_pattern":{},
    \\"modules_to_save":null,"base_model_name_or_path":"target-nvfp4",
    \\"target_modules":["o_proj","out_proj"]}
;

const qwen38_tree_head_json =
    \\{"K":20,"d_embed":5120,"d_h":5120,"depth":31,"drop":0.5,"drop_h":0.1,"hid":512,"m_h":32,"r":512}
;

fn writeSafetensors(dir: std.Io.Dir, io: std.Io, sub_path: []const u8, header_json: []const u8, payload: []const u8) !void {
    const file = try dir.createFile(io, sub_path, .{});
    defer file.close(io);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, header_json.len, .little);
    try file.writePositionalAll(io, &prefix, 0);
    try file.writePositionalAll(io, header_json, 8);
    if (payload.len > 0) try file.writePositionalAll(io, payload, 8 + header_json.len);
}

fn addEntry(a: std.mem.Allocator, h: *st.Header, name: []const u8, dtype: st.DType, shape: []const usize, offset: *usize) !void {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .begin = offset.*, .end = offset.* };
    var bytes: usize = dtype.size();
    for (shape, 0..) |d, i| {
        e.shape[i] = d;
        bytes *= d;
    }
    e.end = offset.* + bytes;
    offset.* = e.end;
    try h.put(a, name, e);
}

test "SoloSpec schema: exact 64-layer Qwen3.8-27B adapter and 17-tensor tree head headers" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const adapter = try cfg.parseAdapterConfig(a, qwen38_adapter_json);
    try t.expectEqual(@as(usize, 128), adapter.rank);
    try t.expectEqual(@as(f64, 2.0), adapter.scale);
    try t.expect(try adapter.admitsModule("model.layers.3.self_attn.o_proj"));
    try t.expect(try adapter.admitsModule("model.layers.0.linear_attn.out_proj"));
    try t.expect(!(try adapter.admitsModule("model.layers.3.self_attn.q_proj")));
    const specs = weights.qwen38_27bLayers();
    var h: st.Header = .empty;
    var off: usize = 0;
    for (0..64) |layer| {
        const mod = if (layer % 4 == 3) "self_attn.o_proj" else "linear_attn.out_proj";
        const na = try std.fmt.allocPrint(a, "base_model.model.model.layers.{d}.{s}.lora_A.weight", .{ layer, mod });
        const nb = try std.fmt.allocPrint(a, "base_model.model.model.layers.{d}.{s}.lora_B.weight", .{ layer, mod });
        try addEntry(a, &h, na, .f32, &.{ 128, 6144 }, &off);
        try addEntry(a, &h, nb, .f32, &.{ 5120, 128 }, &off);
    }
    const summary = try weights.validateAdapterHeader(t.allocator, adapter, h, &specs);
    try t.expectEqual(@as(usize, 64), summary.pair_count);
    try t.expectEqual(@as(usize, 48), summary.linear_pairs);
    try t.expectEqual(@as(usize, 16), summary.attention_pairs);
    try t.expectEqual(@as(usize, 92_274_688), summary.parameter_count);
    const th_cfg = try cfg.parseTreeHeadConfig(t.allocator, qwen38_tree_head_json);
    try t.expectEqual(@as(usize, 147), th_cfg.mlpIn());
    try t.expectEqual(@as(usize, 22), th_cfg.mlpOut());
    try t.expectEqual(@as(usize, 42), th_cfg.qWidth());
    var th: st.Header = .empty;
    var th_off: usize = 0;
    try addEntry(a, &th, "M.weight", .f32, &.{ 512, 512 }, &th_off);
    try addEntry(a, &th, "T", .f32, &.{ 31, 21, 20 }, &th_off);
    try addEntry(a, &th, "Wh.weight", .f32, &.{ 512, 5120 }, &th_off);
    try addEntry(a, &th, "Wm.weight", .f32, &.{ 32, 512 }, &th_off);
    try addEntry(a, &th, "Wu.weight", .f32, &.{ 512, 5120 }, &th_off);
    try addEntry(a, &th, "Wv.weight", .f32, &.{ 512, 5120 }, &th_off);
    try addEntry(a, &th, "bn", .f32, &.{31}, &th_off);
    try addEntry(a, &th, "eq", .f32, &.{31}, &th_off);
    try addEntry(a, &th, "g", .f32, &.{ 31, 512 }, &th_off);
    try addEntry(a, &th, "gh", .f32, &.{ 31, 512 }, &th_off);
    try addEntry(a, &th, "log_a", .f32, &.{31}, &th_off);
    try addEntry(a, &th, "mlp.0.bias", .f32, &.{512}, &th_off);
    try addEntry(a, &th, "mlp.0.weight", .f32, &.{ 512, 147 }, &th_off);
    try addEntry(a, &th, "mlp.2.bias", .f32, &.{22}, &th_off);
    try addEntry(a, &th, "mlp.2.weight", .f32, &.{ 22, 512 }, &th_off);
    try addEntry(a, &th, "q.weight", .f32, &.{ 1, 42 }, &th_off);
    try addEntry(a, &th, "w.weight", .f32, &.{ 1, 5120 }, &th_off);
    const th_sum = try weights.validateTreeHeadHeader(th_cfg, th);
    try t.expectEqual(@as(usize, 17), th_sum.tensor_count);
    try t.expectEqual(@as(usize, 8_279_929), th_sum.parameter_count);
}

test "SoloSpec config: refuses malformed adapters and admits regex target_modules and rslora" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rx_json =
        \\{"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"none","use_rslora":true,
        \\"target_modules":"^model\\.layers\\.[0-9]+\\.self_attn\\.(q_proj|o_proj)$"}
    ;
    const rx = try cfg.parseAdapterConfig(a, rx_json);
    try t.expectEqual(@as(f64, 8.0), rx.scale);
    try t.expect(try rx.admitsModule("model.layers.0.self_attn.q_proj"));
    try t.expect(try rx.admitsModule("model.layers.0.self_attn.o_proj"));
    try t.expect(!(try rx.admitsModule("model.layers.0.linear_attn.out_proj")));
    try t.expect(!(try rx.admitsModule("model.language_model.layers.0.self_attn.q_proj")));
    try t.expectError(error.UnsupportedLoraVariant, cfg.parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"use_dora\":true,\"target_modules\":[\"o_proj\"]}"));
    try t.expectError(error.UnsupportedLoraVariant, cfg.parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"bias\":\"all\",\"target_modules\":[\"o_proj\"]}"));
    try t.expectError(error.InvalidAdapterRank, cfg.parseAdapterConfig(a, "{\"peft_type\":\"LORA\",\"r\":0,\"lora_alpha\":16,\"target_modules\":[\"o_proj\"]}"));
    try t.expectError(error.UnsupportedAdapterType, cfg.parseAdapterConfig(a, "{\"peft_type\":\"IA3\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[\"o_proj\"]}"));
}

test "SoloSpec folder detection: separates adapter, dflash, dspine, mtp, and refuses ambiguous dirs" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    const subdirs = [_][]const u8{ "solospec", "solospec_tree", "dflash", "dspine", "mtp", "ambig", "empty" };
    for (subdirs) |d| try tmp.dir.createDir(io, d, .default_dir);
    try tmp.dir.createDirPath(io, "solospec_tree/litetree");
    try tmp.dir.writeFile(io, .{ .sub_path = "solospec/adapter_config.json", .data = qwen38_adapter_json });
    try writeSafetensors(tmp.dir, io, "solospec/adapter_model.safetensors", "{}", "");
    try tmp.dir.writeFile(io, .{ .sub_path = "solospec_tree/adapter_config.json", .data = qwen38_adapter_json });
    try writeSafetensors(tmp.dir, io, "solospec_tree/adapter_model.safetensors", "{}", "");
    try tmp.dir.writeFile(io, .{ .sub_path = "solospec_tree/litetree/config.json", .data = qwen38_tree_head_json });
    try writeSafetensors(tmp.dir, io, "solospec_tree/litetree/head.safetensors", "{}", "");
    try tmp.dir.writeFile(io, .{ .sub_path = "dflash/config.json", .data = "{\"dflash_config\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dspine/config.json", .data = "{\"dspine\":{}}" });
    try writeSafetensors(tmp.dir, io, "mtp/mtp.safetensors", "{}", "");
    try tmp.dir.writeFile(io, .{ .sub_path = "ambig/adapter_config.json", .data = qwen38_adapter_json });
    try writeSafetensors(tmp.dir, io, "ambig/adapter_model.safetensors", "{}", "");
    try tmp.dir.writeFile(io, .{ .sub_path = "ambig/config.json", .data = "{\"dflash_config\":{}}" });
    const checks = [_]struct { name: []const u8, fmt: cfg.DrafterFormat, tree: bool }{
        .{ .name = "solospec", .fmt = .solospec, .tree = false },
        .{ .name = "solospec_tree", .fmt = .solospec, .tree = true },
        .{ .name = "dflash", .fmt = .dflash, .tree = false },
        .{ .name = "dspine", .fmt = .dspine, .tree = false },
        .{ .name = "mtp", .fmt = .mtp, .tree = false },
        .{ .name = "ambig", .fmt = .ambiguous, .tree = false },
        .{ .name = "empty", .fmt = .unknown, .tree = false },
    };
    for (checks) |c| {
        const path = try std.fs.path.join(t.allocator, &.{ root, c.name });
        defer t.allocator.free(path);
        const probe = try cfg.inspectDir(t.allocator, io, path);
        try t.expectEqual(c.fmt, probe.format);
        try t.expectEqual(c.tree, probe.has_tree_head);
        if (c.fmt == .ambiguous) {
            try t.expectError(error.AmbiguousDrafterFormat, cfg.detect(t.allocator, io, path));
        } else {
            try t.expectEqual(c.fmt == .solospec, try cfg.detect(t.allocator, io, path));
        }
    }
}

test "SoloSpec sideband: 0-ULP verify isolation and planted negative control" {
    const part: sideband.Partition = .{ .verify_rows = 3, .draft_rows = 2 };
    const in_dim: usize = 4;
    const out_dim: usize = 3;
    const rank: usize = 2;
    const x = [_]f32{
        1, 2, 3,  4, 5,   6,    7, 8, -1, 0.5, 2, -3,
        1, 0, -1, 2, 0.5, -0.5, 1, 1,
    };
    const a = [_]f32{ 10.0, -5.0, 2.0, 3.0, -4.0, 6.0, 1.0, -2.0 };
    const b = [_]f32{ 3.0, -1.0, 0.5, 4.0, -2.0, 2.0 };
    var y = [_]f32{
        0.25, -0.5, 1.75, 2.0,  -3.25, 0.125, -0.0, 4.5, -1.5,
        1.0,  2.0,  3.0,  -1.0, 0.5,   0.25,
    };
    const before = y;
    var work: [4]f32 = undefined;
    try sideband.applyF32(part, &x, in_dim, &a, &b, out_dim, rank, 2.0, &y, &work);
    try t.expect(sideband.verifyRowsBitEqualF32(&before, &y, part.verify_rows, out_dim));
    try t.expect(y[3 * out_dim] != before[3 * out_dim]);
    try t.expect(y[4 * out_dim + 1] != before[4 * out_dim + 1]);
    var tampered = y;
    tampered[0] = @bitCast(@as(u32, @bitCast(tampered[0])) ^ 1);
    try t.expect(!sideband.verifyRowsBitEqualF32(&before, &tampered, part.verify_rows, out_dim));
    var x_bf: [20]u16 = undefined;
    for (x, 0..) |v, i| x_bf[i] = bf16.bits(v);
    var y_bf: [15]u16 = undefined;
    for (before, 0..) |v, i| y_bf[i] = bf16.bits(v);
    const before_bf = y_bf;
    var a_t_bf: [8]u16 = undefined;
    var b_t_bf: [6]u16 = undefined;
    const lw: weights.LayerWeights = .{ .slot = .attn_o, .in_dim = in_dim, .out_dim = out_dim, .rank = rank, .a = @constCast(&a), .b = @constCast(&b) };
    try weights.LoadedAdapter.packTransposedABf16(lw, &a_t_bf);
    try weights.LoadedAdapter.packScaledTransposedBBf16(lw, 2.0, &b_t_bf);
    var lat_bf: [4]u16 = undefined;
    try sideband.applyBf16GpuOrder(part, &x_bf, in_dim, &a_t_bf, &b_t_bf, out_dim, rank, &y_bf, &lat_bf);
    try t.expect(sideband.verifyRowsBitEqualBf16(&before_bf, &y_bf, part.verify_rows, out_dim));
    try t.expect(y_bf[3 * out_dim] != before_bf[3 * out_dim]);
    var bad_bf = y_bf;
    bad_bf[2] ^= 1;
    try t.expect(!sideband.verifyRowsBitEqualBf16(&before_bf, &bad_bf, part.verify_rows, out_dim));
}

test "SoloSpec schedule: hybrid mask isolation, GDN guard, and planted negative controls" {
    const parents = [_]i32{ -1, 0, 1, 0 };
    var mask = try schedule.HybridMask.buildOnePass(&parents, 4, 2);
    try t.expect(mask.verifyIsolated());
    for (0..4) |v| {
        for (4..8) |d| try t.expect(!mask.attends(v, d));
    }
    try t.expect(mask.attends(3, 0));
    try t.expect(!mask.attends(3, 1));
    for (4..8) |d| {
        try t.expect(mask.attends(d, 0));
        try t.expect(mask.attends(d, 1));
        try t.expect(mask.attends(d, 2));
        try t.expect(!mask.attends(d, 3));
        for (4..8) |k| try t.expect(mask.attends(d, k));
        try t.expectEqual(@as(u32, @intCast(3 + (d - 4))), mask.rows[d].depth);
    }
    var poisoned = mask;
    poisoned.rows[1].bits |= (@as(u64, 1) << 4);
    try t.expect(!poisoned.verifyIsolated());
    const two_pass = try schedule.HybridMask.buildTwoPassDraft(6);
    try t.expect(two_pass.verifyIsolated());
    var guard: schedule.RecurrentGuard = .{};
    try guard.beginRound(100, 4, 4);
    for (0..4) |r| try t.expect(guard.allowCommitRow(r));
    for (4..8) |r| try t.expect(!guard.allowCommitRow(r));
    try t.expectError(error.DraftRowCommitForbidden, guard.commitAccepted(&.{ 0, 1, 4 }));
    try t.expectError(error.InvalidAcceptedPath, guard.commitAccepted(&.{ 0, 2, 1 }));
    try t.expectEqual(@as(u64, 103), try guard.commitAccepted(&.{ 0, 1, 2 }));
    try guard.beginRound(103, 0, 6);
    try t.expectError(error.DraftOnlyRoundCannotCommit, guard.commitAccepted(&.{0}));
    try t.expectEqual(@as(u64, 103), guard.rollbackDraft());
}

test "SoloSpec adaptive budget: shrinks on low acceptance and high MoE fan-out" {
    var b = try schedule.AdaptiveBudget.init(2, 16, 12, 0.85);
    var cur = b.current;
    for (0..8) |_| cur = b.observe(1, 12, 4);
    try t.expect(cur <= 5);
    var code = try schedule.AdaptiveBudget.init(2, 16, 4, 0.25);
    var code_cur = code.current;
    for (0..10) |_| code_cur = code.observe(10, 12, 4);
    try t.expect(code_cur >= 11);
    const moe_cur = code.observe(10, 12, 32);
    try t.expect(moe_cur < code_cur);
}

fn syntheticBundleFixture(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const adapter_json =
        \\{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"none","target_modules":["o_proj","out_proj"]}
    ;
    try dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = adapter_json });
    const a_hdr =
        \\{"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},
        \\"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[32,64]},
        \\"base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[64,96]},
        \\"base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[96,128]}}
    ;
    var a_data: [32]f32 = undefined;
    for (&a_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.125;
    try writeSafetensors(dir, io, "adapter_model.safetensors", a_hdr, std.mem.sliceAsBytes(&a_data));
    try dir.createDirPath(io, "litetree");
    const th_json = "{\"K\":4,\"d_embed\":4,\"d_h\":4,\"depth\":3,\"drop\":0.0,\"drop_h\":0.0,\"hid\":6,\"m_h\":2,\"r\":4}";
    try dir.writeFile(io, .{ .sub_path = "litetree/config.json", .data = th_json });
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const th_cfg = try cfg.parseTreeHeadConfig(gpa, th_json);
    const th_specs = [_]struct { name: []const u8, shape: []const usize }{
        .{ .name = "M.weight", .shape = &.{ 4, 4 } },
        .{ .name = "T", .shape = &.{ 3, 5, 4 } },
        .{ .name = "Wh.weight", .shape = &.{ 4, 4 } },
        .{ .name = "Wm.weight", .shape = &.{ 2, 4 } },
        .{ .name = "Wu.weight", .shape = &.{ 4, 4 } },
        .{ .name = "Wv.weight", .shape = &.{ 4, 4 } },
        .{ .name = "bn", .shape = &.{3} },
        .{ .name = "eq", .shape = &.{3} },
        .{ .name = "g", .shape = &.{ 3, 4 } },
        .{ .name = "gh", .shape = &.{ 3, 4 } },
        .{ .name = "log_a", .shape = &.{3} },
        .{ .name = "mlp.0.bias", .shape = &.{6} },
        .{ .name = "mlp.0.weight", .shape = &.{ 6, th_cfg.mlpIn() } },
        .{ .name = "mlp.2.bias", .shape = &.{6} },
        .{ .name = "mlp.2.weight", .shape = &.{ 6, 6 } },
        .{ .name = "q.weight", .shape = &.{ 1, 10 } },
        .{ .name = "w.weight", .shape = &.{ 1, 4 } },
    };
    var json_buf: std.ArrayList(u8) = .empty;
    try json_buf.append(a, '{');
    var off: usize = 0;
    for (th_specs, 0..) |sp, idx| {
        if (idx > 0) try json_buf.append(a, ',');
        var n: usize = 4;
        for (sp.shape) |d| n *= d;
        const end = off + n;
        try json_buf.appendSlice(a, try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name}));
        for (sp.shape, 0..) |d, di| {
            if (di > 0) try json_buf.append(a, ',');
            try json_buf.appendSlice(a, try std.fmt.allocPrint(a, "{d}", .{d}));
        }
        try json_buf.appendSlice(a, try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, end }));
        off = end;
    }
    try json_buf.append(a, '}');
    const th_payload = try a.alloc(u8, off);
    @memset(th_payload, 0);
    try writeSafetensors(dir, io, "litetree/head.safetensors", json_buf.items, th_payload);
}

fn syntheticEmbed(_: *const anyopaque, tok: u32, out: []f32) bool {
    for (out, 0..) |*dst, i| dst.* = @as(f32, @floatFromInt((tok + @as(u32, @intCast(i))) % 5)) * 0.1;
    return true;
}

test "SoloSpec bundle load, tree head selection, carry boost, and OOM unwind" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try syntheticBundleFixture(t.allocator, io, tmp.dir);
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    const specs = [_]weights.LayerSpec{
        .{ .is_linear = true, .in_dim = 4, .out_dim = 4 },
        .{ .is_linear = false, .in_dim = 4, .out_dim = 4 },
    };
    var bundle = try weights.LoadedBundle.load(t.allocator, io, root, &specs);
    defer bundle.deinit();
    try t.expectEqual(@as(usize, 2), bundle.adapter.pair_count);
    try t.expect(bundle.tree_head != null);
    const ids = [_]u32{ 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33 };
    const logits = [_]f32{ 3.0, 2.0, 1.0, 0.0, 2.5, 2.4, 0.5, 0.1, 4.0, 1.0, 0.5, 0.1 };
    const hidden = [_]f32{ 0.1, 0.2, 0.3, 0.4, -0.1, 0.2, 0.0, 0.1, 0.3, -0.2, 0.1, 0.0 };
    const dummy: u8 = 0;
    const cands: tree_head.Candidates = .{
        .rows = 3,
        .topk = 4,
        .ids = &ids,
        .logits = &logits,
        .hidden = &hidden,
        .d_h = 4,
        .embed_ctx = &dummy,
        .embed_fn = syntheticEmbed,
    };
    const zero_tree = try tree_head.selectTree(t.allocator, &bundle.tree_head.?, cands, null, 7, 6, 2);
    const headless = try tree_head.selectTree(t.allocator, null, cands, null, 7, 6, 2);
    try t.expectEqual(headless.len, zero_tree.len);
    var verify_parents: [schedule.max_window]i32 = undefined;
    const vlen = try zero_tree.toVerifyParents(&verify_parents);
    const fused_mask = try schedule.HybridMask.buildOnePass(verify_parents[0..vlen], 4, vlen - 1);
    try t.expect(fused_mask.verifyIsolated());
    try t.expectEqual(headless.tokens[0], zero_tree.tokens[0]);
    try t.expectApproxEqAbs(headless.own_logp[0] - @log(@as(f64, 2.0)), zero_tree.own_logp[0], 1e-9);
    var bad_logits = logits;
    bad_logits[2] = std.math.nan(f32);
    var bad_cands = cands;
    bad_cands.logits = &bad_logits;
    try t.expectError(error.ProposalNonfinite, tree_head.selectTree(t.allocator, &bundle.tree_head.?, bad_cands, null, 7, 6, 2));
    var carry: schedule.CarryState = .{};
    try carry.setFromLogits(&.{ 11, 10 }, &.{ 5.0, 0.0 });
    try t.expect(carry.probOf(11) > 0.99);
    var load_completed = false;
    for (0..512) |fail_at| {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (weights.LoadedBundle.load(failing.allocator(), io, root, &specs)) |loaded| {
            var owned = loaded;
            owned.deinit();
            load_completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(load_completed);
    var tree_completed = false;
    for (0..256) |fail_at| {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (tree_head.selectTree(failing.allocator(), &bundle.tree_head.?, cands, &carry, 7, 6, 2)) |_| {
            tree_completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(tree_completed);
    var detect_completed = false;
    for (0..128) |fail_at| {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (cfg.detect(failing.allocator(), io, root)) |found| {
            try t.expect(found);
            detect_completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(detect_completed);
}

test "SoloSpec detect: absent adapter ignores legacy config I/O errors and non-SoloSpec overlap" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    try tmp.dir.createDir(io, "bad_cfg", .default_dir);
    try tmp.dir.createDir(io, "bad_cfg/config.json", .default_dir);
    try tmp.dir.createDir(io, "legacy_mix", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "legacy_mix/config.json", .data = "{\"dflash_config\":{}}" });
    try writeSafetensors(tmp.dir, io, "legacy_mix/mtp.safetensors", "{}", "");
    for ([_][]const u8{ "bad_cfg", "legacy_mix" }) |sub| {
        const path = try std.fs.path.join(t.allocator, &.{ root, sub });
        defer t.allocator.free(path);
        try t.expectEqual(false, try cfg.detect(t.allocator, io, path));
    }
}
