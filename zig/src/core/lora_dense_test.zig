//! Dense f32/bf16/f16 `tensorfold merge MODEL ADAPTER OUT` tests: Glimmer-shaped shards, rounding, gates and refusals.
const std = @import("std");
const bf16_round = @import("bf16_round");
const st = @import("safetensors.zig");
const se = @import("shard_edit.zig");
const fx = @import("lora_fixture.zig");
const dir = @import("lora_merge_dir.zig");
const lm = dir.math;
const Io = std.Io;

const io = fx.io;
const gpa = std.testing.allocator;

const glimmer_cfg =
    \\{"model_type":"muse_glimmer","dtype":"bfloat16","text_config":{"model_type":"muse_glimmer_text","hidden_size":16,"intermediate_size":24}}
;
const mod_down = "model.language_model.layers.0.mlp.down_proj";
const mod_q = "model.language_model.layers.0.self_attn.q_proj";
const mod_norm = "model.language_model.layers.0.input_layernorm";
const dense_shards = [_][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" };
const dense_files = [_][]const u8{ "config.json", "chat_template.jinja", "model.safetensors.index.json", dense_shards[0], dense_shards[1] };

fn contains(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

fn absent(s: *fx.Scratch, name: []const u8) !void {
    try std.testing.expectError(error.FileNotFound, Io.Dir.cwd().statFile(io, try s.path(&.{name}), .{}));
}

fn bf16Bytes(a: std.mem.Allocator, vals: []const f32) ![]const u8 {
    const out = try a.alloc(u16, vals.len);
    for (out, vals) |*h, v| h.* = bf16_round.bits(v);
    return std.mem.sliceAsBytes(out);
}

fn makeGlimmerDense(s: *fx.Scratch, config: []const u8) ![]const u8 {
    const a = s.arena.allocator();
    const base = try s.path(&.{"base"});
    try Io.Dir.cwd().createDirPath(io, base);
    const down = try bf16Bytes(a, try fx.randomValues(a, 6 * 13, 11));
    const q = try bf16Bytes(a, try fx.randomValues(a, 8 * 10, 12));
    const norm = try bf16Bytes(a, try fx.randomValues(a, 6, 13));
    const s1 = [_]se.New{
        .{ .name = mod_down ++ ".weight", .dtype = .bf16, .shape = &.{ 6, 13 }, .bytes = down },
        .{ .name = mod_norm ++ ".weight", .dtype = .bf16, .shape = &.{6}, .bytes = norm },
    };
    const s2 = [_]se.New{
        .{ .name = mod_q ++ ".weight", .dtype = .bf16, .shape = &.{ 8, 10 }, .bytes = q },
        .{ .name = "lm_head.weight", .dtype = .bf16, .shape = &.{ 4, 6 }, .bytes = try bf16Bytes(a, try fx.randomValues(a, 4 * 6, 14)) },
    };
    try se.create(gpa, try s.path(&.{ "base", dense_shards[0] }), &.{.{ "format", "pt" }}, &s1);
    try se.create(gpa, try s.path(&.{ "base", dense_shards[1] }), &.{.{ "format", "pt" }}, &s2);
    var ix: std.ArrayList(u8) = .empty;
    try ix.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    for ([2][]const se.New{ &s1, &s2 }, dense_shards, 0..) |ts, shard, i| {
        for (ts, 0..) |t, j| try ix.print(a, "{s}\"{s}\":\"{s}\"", .{ if (i == 0 and j == 0) "" else ",", t.name, shard });
    }
    try ix.appendSlice(a, "}}");
    try s.write("base", "model.safetensors.index.json", ix.items);
    try s.write("base", "config.json", config);
    try s.write("base", "chat_template.jinja", "{{ bos_token }}");
    return base;
}

fn makeBf16Adapter(s: *fx.Scratch, specs: []const fx.Spec, alpha: []const u8, rank: []const u8) ![]const u8 {
    const a = s.arena.allocator();
    const folder = try s.path(&.{"adapter"});
    try Io.Dir.cwd().createDirPath(io, folder);
    var prng = std.Random.DefaultPrng.init(19);
    var tensors: std.ArrayList(se.New) = .empty;
    for (specs) |sp| {
        const la = try a.alloc(u16, sp.r * sp.k);
        const lb = try a.alloc(u16, sp.n * sp.r);
        for (la) |*v| v.* = bf16_round.bits(sp.value orelse (prng.random().float(f32) - 0.5) * 0.1);
        for (lb) |*v| v.* = if (sp.neg_zero) 0x8000 else if (sp.zero) 0 else bf16_round.bits(sp.value orelse (prng.random().float(f32) - 0.5) * 0.1);
        if (sp.nan) la[0] = 0x7fc0;
        const an = try std.fmt.allocPrint(a, "base_model.model.{s}.lora_A.weight", .{sp.module});
        const bn = try std.fmt.allocPrint(a, "base_model.model.{s}.lora_B.weight", .{sp.module});
        try tensors.append(a, .{ .name = an, .dtype = .bf16, .shape = try a.dupe(usize, &.{ sp.r, sp.k }), .bytes = std.mem.sliceAsBytes(la) });
        try tensors.append(a, .{ .name = bn, .dtype = .bf16, .shape = try a.dupe(usize, &.{ sp.n, sp.r }), .bytes = std.mem.sliceAsBytes(lb) });
    }
    try se.create(gpa, try s.path(&.{ "adapter", "adapter_model.safetensors" }), &.{.{ "format", "pt" }}, tensors.items);
    try s.write("adapter", "adapter_config.json", try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"bias\":\"none\",\"r\":{s},\"lora_alpha\":{s}}}", .{ rank, alpha }));
    return folder;
}

test "Glimmer-shaped multi-shard BF16 merge touches only named weights, preserves non-32-aligned dims and passes gates" {
    var s = try fx.Scratch.init();
    defer s.deinit();
    const base = try makeGlimmerDense(&s, glimmer_cfg);
    const adapter = try makeBf16Adapter(&s, &.{
        .{ .module = mod_down, .n = 6, .k = 13, .r = 4 },
        .{ .module = mod_q, .n = 8, .k = 10, .r = 4 },
    }, "8", "4");
    var buf: [4096]u8 = undefined;
    const r = try fx.fold(&s, base, adapter, &buf);
    try std.testing.expectEqual(@as(u8, 0), r.code);
    try std.testing.expect(contains(r.out, "merged 2 projections (merged into the dense weights)"));
    for (dense_files[0..3]) |f| try std.testing.expectEqualStrings(try s.read("base", f), try s.read("merged", f));
    var big: [16384]u8 = undefined;
    const g = try fx.foldGates(&s, base, adapter, &big);
    try std.testing.expect(g.ok);
    try std.testing.expect(contains(g.out, "0 differ from OUT; weights beyond half a ULP: 0"));
    try std.testing.expect(contains(g.out, "merge check: all gates pass"));
}

test "dense merge handles f32, bf16 and f16 with single FP64 rounding (no double-rounding through f32) and keeps -0.0" {
    const odd_bf16 = bf16_round.bits(1.0 + 0x1p-7); // 0x3f81 (odd LSB)
    const a_bits = [_]u16{ odd_bf16, 0x8000 }; // odd bf16 and -0.0
    const src_bf16 = std.mem.sliceAsBytes(&a_bits);
    // A is [r=2, k=2]: col 0 sums 2^-8 - 2^-30 (< half ULP); f64->f32->bf16 wrongly ties-to-even up to 0x3f82
    const af = [_]f32{ 0x1p-8, 0, -0x1p-30, 0 };
    const bf = [_]f32{ 1, 1 };
    const l: lm.Lora = .{ .a = &af, .b = &bf, .r = 2, .scale = 1 };
    var out_bf16: [4]u8 = undefined;
    var bad: usize = 0;
    const changed = try lm.mergeDenseBytes(gpa, .bf16, 1, 2, src_bf16, l, &out_bf16, &bad);
    try std.testing.expectEqual(@as(usize, 0), changed);
    try std.testing.expectEqualSlices(u8, src_bf16, &out_bf16); // col 0 stayed 0x3f81; col 1 kept -0.0 bits
    try std.testing.expectEqual(@as(usize, 0), try lm.offDenseUlp(gpa, .bf16, 1, 2, src_bf16, l, &out_bf16));
    // Prove double-rounding through f32 really would have flipped col 0 to 0x3f82
    const double_rounded = bf16_round.bits(@as(f32, @floatCast(@as(f64, 1.0 + 0x1p-7) + (@as(f64, 0x1p-8) - @as(f64, 0x1p-30)))));
    try std.testing.expectEqual(@as(u16, 0x3f82), double_rounded);
    // Exact power-of-two target (±1.0): 1 lower-binade ULP toward zero (0x3f7f / 0xbf7f) exceeds half a ULP
    for ([_]struct { src: u16, delta: f32, exact: u16, below: u16 }{
        .{ .src = 0x3f7f, .delta = 0x1p-8, .exact = 0x3f80, .below = 0x3f7f },
        .{ .src = 0xbf7f, .delta = -0x1p-8, .exact = 0xbf80, .below = 0xbf7f },
    }) |p| {
        const s_bits = [_]u16{p.src};
        const e_bits = [_]u16{p.exact};
        const b_bits = [_]u16{p.below};
        const pl: lm.Lora = .{ .a = &.{p.delta}, .b = &.{1}, .r = 1, .scale = 1 };
        try std.testing.expectEqual(@as(usize, 0), try lm.offDenseUlp(gpa, .bf16, 1, 1, std.mem.sliceAsBytes(&s_bits), pl, std.mem.sliceAsBytes(&e_bits)));
        try std.testing.expectEqual(@as(usize, 1), try lm.offDenseUlp(gpa, .bf16, 1, 1, std.mem.sliceAsBytes(&s_bits), pl, std.mem.sliceAsBytes(&b_bits)));
    }

    // f16 and f32 end-to-end on synthetic single-shard dense checkpoints
    for ([_]st.DType{ .f16, .f32 }) |dt| {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const a = s.arena.allocator();
        const raw = try a.alloc(u8, 4 * 5 * dt.size());
        for (0..20) |i| {
            const v: f32 = (@as(f32, @floatFromInt(i)) - 10.0) * 0.125;
            if (dt == .f16) std.mem.writeInt(u16, raw[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little) else std.mem.writeInt(u32, raw[4 * i ..][0..4], @bitCast(v), .little);
        }
        try Io.Dir.cwd().createDirPath(io, try s.path(&.{"base"}));
        try se.create(gpa, try s.path(&.{ "base", "model.safetensors" }), &.{}, &.{.{ .name = mod_q ++ ".weight", .dtype = dt, .shape = &.{ 4, 5 }, .bytes = raw }});
        try s.write("base", "config.json", glimmer_cfg);
        const adapter = try fx.makeAdapter(&s, .{ .specs = &.{.{ .module = mod_q, .n = 4, .k = 5, .r = 2 }} });
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, try s.path(&.{"base"}), adapter, &buf);
        try std.testing.expectEqual(@as(u8, 0), r.code);
        var big: [16384]u8 = undefined;
        const g = try fx.foldGates(&s, try s.path(&.{"base"}), adapter, &big);
        try std.testing.expect(g.ok and contains(g.out, "weights beyond half a ULP: 0"));
    }
}

test "dense zero-effect adapter (alpha 0 or -0.0) leaves every byte identical; tampering fails the dense gates" {
    for ([_]struct { alpha: []const u8, neg: bool }{ .{ .alpha = "0", .neg = false }, .{ .alpha = "8", .neg = true } }) |c| {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 4, .value = if (c.neg) null else 0.1, .neg_zero = c.neg }}, c.alpha, "4");
        var buf: [4096]u8 = undefined;
        try std.testing.expectEqual(@as(u8, 0), (try fx.fold(&s, base, adapter, &buf)).code);
        for (dense_files) |f| try std.testing.expectEqualStrings(try s.read("base", f), try s.read("merged", f));
        var big: [16384]u8 = undefined;
        const g = try fx.foldGates(&s, base, adapter, &big);
        try std.testing.expect(g.ok and contains(g.out, "zero effect: true"));
    }

    // Tampering one merged weight fails both recomputation and ULP gates
    var s = try fx.Scratch.init();
    defer s.deinit();
    const base = try makeGlimmerDense(&s, glimmer_cfg);
    const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 4 }}, "8", "4");
    var buf: [4096]u8 = undefined;
    try std.testing.expectEqual(@as(u8, 0), (try fx.fold(&s, base, adapter, &buf)).code);
    const copy = try s.arena.allocator().dupe(u8, try s.read("merged", dense_shards[0]));
    var f = try st.File.open(gpa, io, try s.path(&.{ "merged", dense_shards[0] }));
    const at = f.data + f.names.get(mod_down ++ ".weight").?.begin;
    f.close(io);
    copy[at] ^= 0x02;
    try s.write("merged", dense_shards[0], copy);
    var big: [16384]u8 = undefined;
    const g = try fx.foldGates(&s, base, adapter, &big);
    try std.testing.expect(!g.ok and contains(g.out, "1 differ from OUT") and contains(g.out, "weights beyond half a ULP: 1"));
}

test "dense merge refuses non-MLX quantization configs (including nested text_config), non-rank-2 tensors and overflow" {
    // Nested EXL3 quantization_config under text_config must never be treated as dense
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const exl3_cfg = "{\"model_type\":\"muse_glimmer\",\"text_config\":{\"quantization_config\":{\"quant_method\":\"exl3\"}}}";
        const base = try makeGlimmerDense(&s, exl3_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 4 }}, "8", "4");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "not MLX affine"));
        try absent(&s, "merged");
    }
    // Rank-1 norm weight is refused naming the module and rank
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_norm, .n = 6, .k = 1, .r = 2 }}, "4", "2");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, mod_norm) and contains(r.err, "rank 1"));
        try absent(&s, "merged");
    }
    // Overflow past f16 max (65504) is refused naming module and row, leaving no OUT
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const raw: [4]u16 = @splat(@bitCast(@as(f16, 60000.0)));
        try Io.Dir.cwd().createDirPath(io, try s.path(&.{"base"}));
        try se.create(gpa, try s.path(&.{ "base", "model.safetensors" }), &.{}, &.{.{ .name = mod_q ++ ".weight", .dtype = .f16, .shape = &.{ 2, 2 }, .bytes = std.mem.sliceAsBytes(&raw) }});
        try s.write("base", "config.json", glimmer_cfg);
        const adapter = try fx.makeAdapter(&s, .{ .specs = &.{.{ .module = mod_q, .n = 2, .k = 2, .r = 1, .value = 100.0 }}, .alpha = "1", .rank = "1" });
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, try s.path(&.{"base"}), adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, mod_q) and contains(r.err, "row 0"));
        try absent(&s, "merged");
    }
    // Non-finite BF16 base weight is refused even with a zero adapter, leaving no OUT
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const raw = [_]u16{ bf16_round.bits(1.0), bf16_round.bits(1.0), 0x7f80, bf16_round.bits(1.0) }; // +Inf in row 1
        try Io.Dir.cwd().createDirPath(io, try s.path(&.{"base"}));
        try se.create(gpa, try s.path(&.{ "base", "model.safetensors" }), &.{}, &.{.{ .name = mod_q ++ ".weight", .dtype = .bf16, .shape = &.{ 2, 2 }, .bytes = std.mem.sliceAsBytes(&raw) }});
        try s.write("base", "config.json", glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_q, .n = 2, .k = 2, .r = 1, .zero = true }}, "1", "1");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, try s.path(&.{"base"}), adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, mod_q) and contains(r.err, "row 1"));
        try absent(&s, "merged");
    }
}

test "dense merge resolves namespace rewrite (language_model.model -> model.language_model) and survives OOM cleanly" {
    var s = try fx.Scratch.init();
    defer s.deinit();
    const base = try makeGlimmerDense(&s, glimmer_cfg);
    const rewritten = "language_model.model.layers.0.mlp.down_proj";
    const adapter = try makeBf16Adapter(&s, &.{.{ .module = rewritten, .n = 6, .k = 13, .r = 4 }}, "8", "4");
    var buf: [4096]u8 = undefined;
    var at: usize = 0;
    while (at < 2000) : (at += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = at });
        var out = Io.Writer.fixed(buf[0 .. buf.len / 2]);
        var err = Io.Writer.fixed(buf[buf.len / 2 ..]);
        const code = try dir.run(failing.allocator(), io, &out, &err, null, adapter, try s.path(&.{"merged"}), base);
        if (!failing.has_induced_failure) {
            try std.testing.expectEqual(@as(u8, 0), code);
            break;
        }
        try std.testing.expectEqual(@as(u8, 1), code);
        try absent(&s, "merged");
        for (try s.list(".")) |name| try std.testing.expect(!std.mem.startsWith(u8, name, "merged"));
    }
    try std.testing.expect(at > 10 and at < 2000);
    var big: [16384]u8 = undefined;
    try std.testing.expect((try fx.foldGates(&s, base, adapter, &big)).ok);
}

test "Thinkingless-shaped PEFT (language_model. -> model.language_model., r=1, sparse target_modules) merges cleanly" {
    var s = try fx.Scratch.init();
    defer s.deinit();
    const a = s.arena.allocator();
    const base = try s.path(&.{"base"});
    try Io.Dir.cwd().createDirPath(io, base);
    const o3 = "model.language_model.layers.3.self_attn.o_proj";
    const g51 = "model.language_model.layers.51.self_attn.gate_proj";
    const mlp_g51 = "model.language_model.layers.51.mlp.gate_proj";
    const vis = "model.vision_tower.layers.3.attn.q_proj";
    const s1 = [_]se.New{
        .{ .name = o3 ++ ".weight", .dtype = .bf16, .shape = &.{ 13, 8 }, .bytes = try bf16Bytes(a, try fx.randomValues(a, 13 * 8, 31)) },
        .{ .name = vis ++ ".weight", .dtype = .bf16, .shape = &.{ 6, 6 }, .bytes = try bf16Bytes(a, try fx.randomValues(a, 6 * 6, 32)) },
    };
    const s2 = [_]se.New{
        .{ .name = g51 ++ ".weight", .dtype = .bf16, .shape = &.{ 8, 13 }, .bytes = try bf16Bytes(a, try fx.randomValues(a, 8 * 13, 33)) },
        .{ .name = mlp_g51 ++ ".weight", .dtype = .bf16, .shape = &.{ 10, 13 }, .bytes = try bf16Bytes(a, try fx.randomValues(a, 10 * 13, 34)) },
    };
    try se.create(gpa, try s.path(&.{ "base", dense_shards[0] }), &.{.{ "format", "pt" }}, &s1);
    try se.create(gpa, try s.path(&.{ "base", dense_shards[1] }), &.{.{ "format", "pt" }}, &s2);
    var ix: std.ArrayList(u8) = .empty;
    try ix.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    for ([2][]const se.New{ &s1, &s2 }, dense_shards, 0..) |ts, shard, i| {
        for (ts, 0..) |t, j| try ix.print(a, "{s}\"{s}\":\"{s}\"", .{ if (i == 0 and j == 0) "" else ",", t.name, shard });
    }
    try ix.appendSlice(a, "}}");
    try s.write("base", "model.safetensors.index.json", ix.items);
    try s.write("base", "config.json", glimmer_cfg);

    const adapter = try makeBf16Adapter(&s, &.{
        .{ .module = "language_model.layers.3.self_attn.o_proj", .n = 13, .k = 8, .r = 1 },
        .{ .module = "language_model.layers.51.self_attn.gate_proj", .n = 8, .k = 13, .r = 1 },
    }, "1", "1");
    // Exact PEFT config shape shipped by Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless/adapters/peft/
    try s.write("adapter", "adapter_config.json",
        \\{"peft_type":"LORA","auto_mapping":null,"base_model_name_or_path":"meta-models/Muse-Glimmer-1.5-30B","bias":"none","fan_in_fan_out":false,"inference_mode":true,"lora_alpha":1,"lora_dropout":0.0,"modules_to_save":null,"r":1,"target_modules":["gate_proj","o_proj"],"task_type":"CAUSAL_LM"}
    );

    var buf: [4096]u8 = undefined;
    const r = try fx.fold(&s, base, adapter, &buf);
    try std.testing.expectEqual(@as(u8, 0), r.code);
    try std.testing.expect(contains(r.out, "merged 2 projections (merged into the dense weights), r = 1, alpha / r = 1"));
    var big: [16384]u8 = undefined;
    const g = try fx.foldGates(&s, base, adapter, &big);
    try std.testing.expect(g.ok and contains(g.out, "merge check: all gates pass"));
    // Untouched mlp.gate_proj and vision_tower weights stay byte-identical
    var f0_base = try st.File.open(gpa, io, try s.path(&.{ "base", dense_shards[0] }));
    defer f0_base.close(io);
    var f0_out = try st.File.open(gpa, io, try s.path(&.{ "merged", dense_shards[0] }));
    defer f0_out.close(io);
    try std.testing.expectEqualSlices(u8, f0_base.get(vis ++ ".weight").?.bytes, f0_out.get(vis ++ ".weight").?.bytes);
    var f1_base = try st.File.open(gpa, io, try s.path(&.{ "base", dense_shards[1] }));
    defer f1_base.close(io);
    var f1_out = try st.File.open(gpa, io, try s.path(&.{ "merged", dense_shards[1] }));
    defer f1_out.close(io);
    try std.testing.expectEqualSlices(u8, f1_base.get(mlp_g51 ++ ".weight").?.bytes, f1_out.get(mlp_g51 ++ ".weight").?.bytes);
}

test "language_model. prefix rewrite preserves exact/legacy pairs, refuses ambiguous fallbacks, and avoids double-model" {
    // 1. Fallback aliases refuse ambiguity when checkpoint lacks exact name and holds both rewrites
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const a = s.arena.allocator();
        try Io.Dir.cwd().createDirPath(io, try s.path(&.{"base"}));
        const raw = try bf16Bytes(a, try fx.randomValues(a, 6 * 8, 41));
        try se.create(gpa, try s.path(&.{ "base", "model.safetensors" }), &.{}, &.{
            .{ .name = "model.language_model.layers.3.self_attn.o_proj.weight", .dtype = .bf16, .shape = &.{ 6, 8 }, .bytes = raw },
            .{ .name = "language_model.model.layers.3.self_attn.o_proj.weight", .dtype = .bf16, .shape = &.{ 6, 8 }, .bytes = raw },
        });
        try s.write("base", "config.json", glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = "language_model.layers.3.self_attn.o_proj", .n = 6, .k = 8, .r = 1 }}, "1", "1");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, try s.path(&.{"base"}), adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "ambiguous"));
        try std.testing.expect(contains(r.err, "model.language_model.layers.3.self_attn.o_proj.weight"));
        try std.testing.expect(contains(r.err, "language_model.model.layers.3.self_attn.o_proj.weight"));
        try absent(&s, "merged");
    }
    // 1b. Exact match wins when dense checkpoint also holds an extra language_model.model. alias (--quantize)
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const a = s.arena.allocator();
        const exact = "model.language_model.layers.0.mlp.down_proj";
        const alias = "language_model.model.layers.0.mlp.down_proj";
        const base = try fx.makeNamed(&s, &.{.{ .dense = exact, .shipped = exact }});
        var f = try st.File.open(gpa, io, try s.path(&.{ "dense", "model.safetensors" }));
        const orig = try a.dupe(u8, f.get(exact ++ ".weight").?.bytes);
        f.close(io);
        const alt = try bf16Bytes(a, try fx.randomValues(a, 8 * 128, 99));
        try se.create(gpa, try s.path(&.{ "dense", "model.safetensors" }), &.{}, &.{
            .{ .name = exact ++ ".weight", .dtype = .bf16, .shape = &.{ 8, 128 }, .bytes = orig },
            .{ .name = alias ++ ".weight", .dtype = .bf16, .shape = &.{ 8, 128 }, .bytes = alt },
        });
        const adapter = try fx.makeAdapter(&s, .{ .specs = &.{.{ .module = exact }} });
        var buf: [4096]u8 = undefined;
        try std.testing.expectEqual(@as(u8, 0), (try fx.merge(&s, base, adapter, &buf)).code);
        var big: [16384]u8 = undefined;
        try std.testing.expect((try fx.gates(&s, base, adapter, &big)).ok);
        var qw = Io.Writer.fixed(&big);
        try std.testing.expect(try dir.gate.quantizerCheck(gpa, a, io, &qw, try s.path(&.{"dense"}), base, &.{exact}));
    }
    // 2. Two adapter modules resolving to one dense projection (language_model. + model.language_model.) are refused
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{
            .{ .module = "language_model.layers.0.mlp.down_proj", .n = 6, .k = 13, .r = 2 },
            .{ .module = "model.language_model.layers.0.mlp.down_proj", .n = 6, .k = 13, .r = 2 },
        }, "4", "2");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "one adapter module a projection"));
        try absent(&s, "merged");
    }
    // 3. Missing language_model.model. tries the three clean prefixes and never emits model.language_model.model.
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = "language_model.model.layers.9.self_attn.o_proj", .n = 6, .k = 13, .r = 1 }}, "1", "1");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "language_model.model.layers.9.self_attn.o_proj.weight"));
        try std.testing.expect(contains(r.err, "model.language_model.layers.9.self_attn.o_proj.weight"));
        try std.testing.expect(contains(r.err, "language_model.layers.9.self_attn.o_proj.weight"));
        try std.testing.expect(!contains(r.err, "model.language_model.model."));
        try absent(&s, "merged");
    }
    // 4. Three-way --quantize: language_model. -> model.language_model. (dense) + language_model.model. (shipped)
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try fx.makeNamed(&s, &.{.{
            .dense = "model.language_model.layers.3.self_attn.o_proj",
            .shipped = "language_model.model.layers.3.self_attn.o_proj",
        }});
        const adapter = try fx.makeAdapter(&s, .{ .specs = &.{.{ .module = "language_model.layers.3.self_attn.o_proj" }} });
        var buf: [4096]u8 = undefined;
        const r = try fx.merge(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 0), r.code);
        var big: [16384]u8 = undefined;
        try std.testing.expect((try fx.gates(&s, base, adapter, &big)).ok);
    }
}

test "Pass 3 edge cases: overflow ties, non-finite delta==0, sidecar/companion refusal, trailing-slash OUT, null quant alias, -0.0 alpha" {
    // 1. offDenseUlp rejects exact RN-even overflow ties (saturated max_finite) and non-finite shipped with delta == 0
    {
        const f16_max: [1]u16 = .{0x7bff}; // 65504.0; +16.0 hits exact tie 65520.0 -> overflows to +Inf
        const l16: lm.Lora = .{ .a = &.{16.0}, .b = &.{1.0}, .r = 1, .scale = 1 };
        try std.testing.expectEqual(@as(usize, 1), try lm.offDenseUlp(gpa, .f16, 1, 1, std.mem.sliceAsBytes(&f16_max), l16, std.mem.sliceAsBytes(&f16_max)));
        const bf_inf: [1]u16 = .{0x7f80};
        const l0: lm.Lora = .{ .a = &.{0.0}, .b = &.{0.0}, .r = 1, .scale = 1 };
        try std.testing.expectEqual(@as(usize, 1), try lm.offDenseUlp(gpa, .bf16, 1, 1, std.mem.sliceAsBytes(&bf_inf), l0, std.mem.sliceAsBytes(&bf_inf)));
    }
    // 2. Sidecar packed_quant_config.json and .weight_scale companions are refused in dense mode
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        try s.write("base", "packed_quant_config.json", "{\"bits\":4,\"group_size\":256}");
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 1 }}, "1", "1");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, base, adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "packed_quant_config.json"));
        try absent(&s, "merged");
    }
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const a = s.arena.allocator();
        try Io.Dir.cwd().createDirPath(io, try s.path(&.{"base"}));
        const raw = try bf16Bytes(a, try fx.randomValues(a, 4 * 4, 51));
        const sc: [4]u8 = @splat(0);
        try se.create(gpa, try s.path(&.{ "base", "model.safetensors" }), &.{}, &.{
            .{ .name = mod_q ++ ".weight", .dtype = .bf16, .shape = &.{ 4, 4 }, .bytes = raw },
            .{ .name = mod_q ++ ".weight_scale", .dtype = .f32, .shape = &.{1}, .bytes = &sc },
        });
        try s.write("base", "config.json", glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_q, .n = 4, .k = 4, .r = 1 }}, "1", "1");
        var buf: [4096]u8 = undefined;
        const r = try fx.fold(&s, try s.path(&.{"base"}), adapter, &buf);
        try std.testing.expectEqual(@as(u8, 1), r.code);
        try std.testing.expect(contains(r.err, "companion"));
        try absent(&s, "merged");
    }
    // 3. Trailing-slash OUT (merged/) succeeds when OUT does not exist yet, and -0.0 alpha prints canonical 0
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 1 }}, "-0.0", "1");
        const dest_slash = try std.fmt.allocPrint(s.arena.allocator(), "{s}/", .{try s.path(&.{"merged"})});
        var buf: [4096]u8 = undefined;
        var out = Io.Writer.fixed(buf[0 .. buf.len / 2]);
        var err = Io.Writer.fixed(buf[buf.len / 2 ..]);
        const code = try dir.run(gpa, io, &out, &err, null, adapter, dest_slash, base);
        try std.testing.expectEqual(@as(u8, 0), code);
        try std.testing.expect(!contains(out.buffered(), "alpha / r = -0"));
        var big: [16384]u8 = undefined;
        try std.testing.expect((try fx.foldGates(&s, base, adapter, &big)).ok);
    }
    // 4. quantConfig parity: {"quantization": null, "quantization_config": {...}} works in --quantize mode too
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const null_alias_cfg = "{\"model_type\":\"x\",\"quantization\":null,\"quantization_config\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}";
        const base = try fx.makeBase(&s, null_alias_cfg);
        const adapter = try fx.makeAdapter(&s, .{});
        var buf: [4096]u8 = undefined;
        try std.testing.expectEqual(@as(u8, 0), (try fx.merge(&s, base, adapter, &buf)).code);
        var big: [16384]u8 = undefined;
        try std.testing.expect((try fx.gates(&s, base, adapter, &big)).ok);
    }
    // 5. denseGates rejects tampered shape with identical byte length ([6, 13] -> [13, 6])
    {
        var s = try fx.Scratch.init();
        defer s.deinit();
        const base = try makeGlimmerDense(&s, glimmer_cfg);
        const adapter = try makeBf16Adapter(&s, &.{.{ .module = mod_down, .n = 6, .k = 13, .r = 1 }}, "1", "1");
        var buf: [4096]u8 = undefined;
        try std.testing.expectEqual(@as(u8, 0), (try fx.fold(&s, base, adapter, &buf)).code);
        var f = try st.File.open(gpa, io, try s.path(&.{ "merged", dense_shards[0] }));
        const down_bytes = try s.arena.allocator().dupe(u8, f.get(mod_down ++ ".weight").?.bytes);
        const norm_bytes = try s.arena.allocator().dupe(u8, f.get(mod_norm ++ ".weight").?.bytes);
        f.close(io);
        try se.create(gpa, try s.path(&.{ "merged", dense_shards[0] }), &.{.{ "format", "pt" }}, &.{
            .{ .name = mod_down ++ ".weight", .dtype = .bf16, .shape = &.{ 13, 6 }, .bytes = down_bytes },
            .{ .name = mod_norm ++ ".weight", .dtype = .bf16, .shape = &.{6}, .bytes = norm_bytes },
        });
        var big: [16384]u8 = undefined;
        try std.testing.expectError(error.UnexpectedTensor, fx.foldGates(&s, base, adapter, &big));
    }
}
