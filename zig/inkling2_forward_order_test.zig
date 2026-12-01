//! One-row recording-Metal producer/consumer ordering and synchronous GPU-draw controls.
const std = @import("std");
const mtl = @import("metal");
const fwd = @import("src/families/inkling2/metal/forward.zig");
const sample = @import("src/families/inkling2/metal/sample.zig");
const st = @import("src/families/inkling2/metal/state.zig");
const model_file = @import("src/families/inkling2/metal/model.zig");
const tfq3 = @import("src/families/inkling2/metal/tfq3.zig");
const base_ref = @import("src/families/inkling2/metal/v5_3_baseline_test.zig");
const norm_bf16 = 101;
const attn_partial = 102;
const gates_pipe = 103;
const final_partial_norm = 104;
const final_norm = 105;
const logits_pipe = 106;
const argmax_pipe = 107;
const dense_pipe = 108;

const baseline_partial = 109;
const tfq_fwht = 110;
const tfq3_gu = 111;
const tfq3_down = 112;
const tfq4_gu = 113;
const tfq4_down = 114;
const tfq4_dense = 115;
const expert_combine = 116;

fn initModel(m: *model_file.Model) void {
    m.weight_plan = std.mem.zeroes(@TypeOf(m.weight_plan));
    m.dense = @splat(0);
    m.weights.layers[0].attn.q_norm = std.mem.zeroes(@TypeOf(m.weights.layers[0].attn.q_norm));
    m.weights.layers[0].attn.wq = std.mem.zeroes(@TypeOf(m.weights.layers[0].attn.wq));
    m.weights.layers[6].mlp_norm = std.mem.zeroes(@TypeOf(m.weights.layers[6].mlp_norm));
    m.weights.norm = std.mem.zeroes(@TypeOf(m.weights.norm));
    m.weights.unembed = std.mem.zeroes(@TypeOf(m.weights.unembed));
    m.weights.output_query = std.mem.zeroes(@TypeOf(m.weights.output_query));
    m.weights.mlp_queries[6] = std.mem.zeroes(@TypeOf(m.weights.mlp_queries[6]));
    m.loop.gates_mma = null;
    m.glue.norm_bf16 = norm_bf16;
    m.glue.attn_partial_ar = attn_partial;
    m.glue.mlp_partial_ar = baseline_partial;
    m.glue.mlp_partial_ar_norm = final_partial_norm;
    m.glue.logits_r4 = logits_pipe;
    m.glue.logits_r8 = logits_pipe;
    m.glue.logits_r16 = logits_pipe;
    m.glue.logits_r32 = logits_pipe;
    m.glue.argmax = argmax_pipe;
    m.loop.gates = gates_pipe;
    m.norm = final_norm;
    m.dense[0] = dense_pipe;
    m.weight_plan.final_sources = 1;
    m.config.text.vocab = 64;
    m.config.text.unpadded_vocab = 64;
}

fn initScratch(s: *st.Scratch) void {
    s.p = ref(1).buf;
    s.ar = ref(2).buf;
    s.gated = ref(3).buf;
    s.attn_conv = ref(4).buf;
    s.blocks = ref(5).buf;
    s.block_inv_rms = ref(6).buf;
    s.partial = ref(7).buf;
    s.mlp_ar = ref(8).buf;
    s.mlp_gated = ref(9).buf;
    s.mlp_normed = ref(10).buf;
    s.mlp_conv = ref(11).buf;
    s.messages = ref(12).buf;
    s.logits_all = ref(13).buf;
}

fn ref(id: usize) fwd.Ref {
    return .{ .buf = .{ .id = id }, .off = id * 16 };
}

fn expectEvent(r: *const mtl.Record, index: usize, kind: mtl.EventKind, pipe: ?u32) !void {
    try std.testing.expect(index < r.event_count);
    try std.testing.expectEqual(kind, r.events[index].kind);
    if (pipe) |p| try std.testing.expectEqual(p, r.events[index].pass.pipe);
}

fn encodeFinalRow(m: *model_file.Model, s: *st.Scratch, cache: *st.Cache, r: *mtl.Record) void {
    const e = mtl.ComputeEncoder{ .r = r };
    var segments = [_]fwd.Segment{.{ .cache = cache, .rows = 1 }};
    const final = fwd.FinalPlan{ .work_rows = 1, .logits_rows = 1, .logits_row = 0, .capture_rows = 0 };
    const draw = fwd.Draw{ .how = .greedy, .out = ref(99) };
    fwd.finalMlp(m, e, s, 1, 1);
    fwd.encodeFinal(m, e, s, &segments, final, .{ .draw = draw }, true);
}

test "Inkling forward order: layer-zero norm finishes before its projection" {
    var m: model_file.Model = undefined;
    initModel(&m);
    var s: st.Scratch = undefined;
    initScratch(&s);
    var v = m.weight_plan.visits[0];
    v.layer = 0;
    var r: mtl.Record = .{};
    const e = mtl.ComputeEncoder{ .r = &r };
    try fwd.prepareAttentionInputs(&m, e, &s, &v, 1, false, false);
    m.weights.layers[0].attn.wq.rank = 2;
    m.weights.layers[0].attn.wq.shape[0] = 8;
    m.weights.layers[0].attn.wq.shape[1] = 16;
    fwd.project(&m, e, m.weights.layers[0].attn.wq, ref(1), ref(2), 1);
    try expectEvent(&r, 0, .pass, norm_bf16);
    try expectEvent(&r, 1, .barrier, null);
    try expectEvent(&r, 2, .pass, dense_pipe);
}

test "Inkling forward order: gated attention residual finishes before controller gates" {
    var m: model_file.Model = undefined;
    initModel(&m);
    m.weights.layers[6].controllers = @splat(std.mem.zeroes(model_file.Controller));
    var s: st.Scratch = undefined;
    initScratch(&s);
    var v = m.weight_plan.visits[0];
    v.layer = 6;
    v.pass = 2;
    var lp = m.weight_plan.layers[6];
    lp.mlp_sources = 1;
    var r: mtl.Record = .{};
    try fwd.gatedAttentionNorm(&m, .{ .r = &r }, &s, &v, &m.weights.layers[6], &lp, 1, 0);
    try expectEvent(&r, 0, .pass, attn_partial);
    try expectEvent(&r, 1, .barrier, null);
    try expectEvent(&r, 2, .pass, gates_pipe);
    try expectEvent(&r, 3, .barrier, null);
    try expectEvent(&r, 4, .pass, final_norm);
}

test "Inkling forward order: fused final norm runs once and keeps its consumer barrier" {
    var m: model_file.Model = undefined;
    initModel(&m);
    var s: st.Scratch = undefined;
    initScratch(&s);
    var cache: st.Cache = undefined;
    cache.logits = ref(44).buf;
    var r: mtl.Record = .{};
    encodeFinalRow(&m, &s, &cache, &r);
    var normalizations: usize = 0;
    for (r.passes[0..r.n]) |p| if (p.pipe == final_partial_norm or p.pipe == final_norm) {
        normalizations += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), normalizations);
    try expectEvent(&r, 0, .pass, final_partial_norm);
    try expectEvent(&r, 1, .barrier, null);
}

test "Inkling forward order: logits finish before the one-row GPU draw" {
    var m: model_file.Model = undefined;
    initModel(&m);
    var s: st.Scratch = undefined;
    initScratch(&s);
    var cache: st.Cache = undefined;
    cache.logits = ref(44).buf;
    var r: mtl.Record = .{};
    encodeFinalRow(&m, &s, &cache, &r);
    try expectEvent(&r, r.event_count - 3, .pass, logits_pipe);
    try expectEvent(&r, r.event_count - 2, .barrier, null);
    try expectEvent(&r, r.event_count - 1, .pass, argmax_pipe);
}

test "Inkling forward GPU draw matches the synchronous one-row GPU control encoding" {
    var m: model_file.Model = undefined;
    initModel(&m);
    var s: st.Scratch = undefined;
    initScratch(&s);
    var cache: st.Cache = undefined;
    cache.logits = ref(44).buf;
    var concurrent: mtl.Record = .{};
    encodeFinalRow(&m, &s, &cache, &concurrent);

    var synchronous: mtl.Record = .{};
    m.queue = .{ .r = &synchronous };
    const draw = fwd.Draw{ .how = .greedy, .out = ref(99) };
    try sample.drawOne(m.queue, &m.sample, &m.glue, &s, fwd.at(cache.logits, 0), draw, 64);
    try std.testing.expectEqual(@as(usize, 1), synchronous.n);
    try std.testing.expectEqualDeep(synchronous.passes[0], concurrent.passes[concurrent.n - 1]);
    try std.testing.expectEqual(@as(usize, 1), synchronous.commits);
    try std.testing.expectEqual(@as(usize, 1), synchronous.waits);
}

test "Inkling one-row serial baseline shares the optimized final output and logits encoding" {
    var m: model_file.Model = undefined;
    initModel(&m);
    var s: st.Scratch = undefined;
    initScratch(&s);
    var cache: st.Cache = undefined;
    cache.logits = ref(44).buf;

    var serial: mtl.Record = .{};
    base_ref.encodeBaselineFinalRow(&m, .{ .r = &serial }, &s, &cache);
    var optimized: mtl.Record = .{};
    encodeFinalRow(&m, &s, &cache, &optimized);
    try std.testing.expectEqual(@as(usize, 3), serial.n);
    try std.testing.expectEqualDeep(serial.passes[1].buffers[3], optimized.passes[0].buffers[8]);
    try std.testing.expectEqualDeep(serial.passes[2], optimized.passes[optimized.n - 2]);
}

fn tfqPipelines() tfq3.Pipelines {
    return .{
        .fwht_x = tfq_fwht,
        .moe_gu = tfq3_gu,
        .moe_down = tfq3_down,
        .moe4_gu = tfq4_gu,
        .moe4_down = tfq4_down,
        .dense4 = tfq4_dense,
        .xrot = ref(50).buf,
    };
}

fn tfqLayer(has_tfq4: bool) tfq3.Layer {
    return .{
        .layer_idx = 0,
        .num_experts = 128,
        .hidden = st.hidden,
        .inter = st.intermediate,
        .tables = ref(51).buf,
        .tables4 = if (has_tfq4) ref(52).buf else null,
        .has_tfq4 = has_tfq4,
        .meta = ref(53).buf,
        .scales = ref(54).buf,
        .weights = ref(55).buf,
        .has_5b = false,
        .bytes = 0,
    };
}

test "Inkling forward order: TFQ3 MoE separates FWHT, gate/up, down, and combine with barriers" {
    var m: model_file.Model = undefined;
    initModel(&m);
    m.weight_plan.layers[0].precision = .tfq3;
    m.weights.layers[0].tfq3 = tfqLayer(false);
    m.tfq3_pipes = tfqPipelines();
    m.experts.entries = @splat(0);
    m.experts.entries[@backingInt(@import("src/families/inkling2/metal/experts.zig").Operation.combine)] = expert_combine;
    var s: st.Scratch = undefined;
    initScratch(&s);
    s.route_ids = ref(60).buf;
    s.route_weights = ref(61).buf;
    s.gu = ref(62).buf;
    s.down = ref(63).buf;
    s.mlp_out = ref(64).buf;
    var r: mtl.Record = .{};
    try fwd.routedExperts(&m, .{ .r = &r }, &s, 0, 1);
    try std.testing.expectEqual(@as(usize, 8), r.event_count);
    try expectEvent(&r, 0, .pass, tfq_fwht);
    try expectEvent(&r, 1, .barrier, null);
    try expectEvent(&r, 2, .pass, tfq3_gu);
    try expectEvent(&r, 3, .barrier, null);
    try expectEvent(&r, 4, .pass, tfq3_down);
    try expectEvent(&r, 5, .barrier, null);
    try expectEvent(&r, 6, .pass, expert_combine);
    try expectEvent(&r, 7, .barrier, null);
}

test "Inkling forward order: TFQ4 MoE and dense separate FWHT, gate/up, and down with barriers" {
    const pipes = tfqPipelines();
    var r: mtl.Record = .{};
    try pipes.dispatch(.{ .r = &r }, tfqLayer(true), ref(60), ref(61), ref(62), ref(63), 1);
    try std.testing.expectEqual(@as(usize, 5), r.event_count);
    try expectEvent(&r, 0, .pass, tfq_fwht);
    try expectEvent(&r, 1, .barrier, null);
    try expectEvent(&r, 2, .pass, tfq4_gu);
    try expectEvent(&r, 3, .barrier, null);
    try expectEvent(&r, 4, .pass, tfq4_down);

    var rd: mtl.Record = .{};
    const args = tfq3.Dense4Args{ .rows = 1, .n = 128, .k = 128, .ldo = 128, .bits = 2, .table_kind = 0 };
    try pipes.dispatchDense4(.{ .r = &rd }, ref(70).buf, ref(71).buf, ref(72).buf, ref(73), ref(74), args);
    try std.testing.expectEqual(@as(usize, 3), rd.event_count);
    try expectEvent(&rd, 0, .pass, tfq_fwht);
    try expectEvent(&rd, 1, .barrier, null);
    try expectEvent(&rd, 2, .pass, tfq4_dense);
}

test "Inkling forward order: reusable relative bias is ready before cached partials" {
    const attn = @import("src/families/inkling2/metal/attention.zig");
    const ap = attn.planning;
    const ar = struct {
        fn make(id: usize) attn.Ref {
            const value = ref(id);
            return .{ .buf = value.buf, .off = value.off };
        }
    }.make;
    var k: attn.Kernels = undefined;
    k.rel_table = 201;
    k.decode_gqa_cached = 202;
    k.decode_cached = 203;
    k.decode_gqa = 204;
    k.decode = 205;
    k.prompt = 206;
    const rr: ap.Rows = .{ .rows = 1, .heads = 24, .kv_heads = 8, .last_pos = 245760, .streams = 1 };
    const layer: ap.Layer = .{ .window = 0, .ring = 262144, .chunk = 16384, .tau = true };
    const meta: attn.RowMeta = .{ .pos = ar(1), .seg_of = ar(2), .segs = ar(3) };
    const kv: attn.Cache = .{ .k = ar(4), .v = ar(5) };
    var rec: mtl.Record = .{};
    const launch = try attn.partialsReusable(&k, mtl.ComputeEncoder{ .r = &rec }, rr, layer, 16, 0, meta, ar(6), kv, ar(7), ar(8), ar(9), ar(10), 245761, 1, false, true, ar(11));
    try std.testing.expectEqual(ap.Path.decode_gqa, launch.path);
    try std.testing.expectEqual(@as(usize, 3), rec.event_count);
    try expectEvent(&rec, 0, .pass, 201);
    try expectEvent(&rec, 1, .barrier, null);
    try expectEvent(&rec, 2, .pass, 202);
    try std.testing.expectEqual(@as(usize, 11), rec.passes[1].buffers[10].id);
    rec = .{};
    _ = try attn.partialsReusable(&k, mtl.ComputeEncoder{ .r = &rec }, rr, layer, 16, 0, meta, ar(6), kv, ar(7), ar(8), ar(9), ar(10), 245761, 1, false, false, ar(11));
    try std.testing.expectEqual(@as(usize, 1), rec.event_count);
    try expectEvent(&rec, 0, .pass, 206);
    rec = .{};
    _ = try attn.partialsReusable(&k, mtl.ComputeEncoder{ .r = &rec }, rr, layer, 16, 0, meta, ar(6), kv, ar(7), ar(8), ar(9), ar(10), 245761, 2, false, true, ar(11));
    try std.testing.expectEqual(@as(usize, 1), rec.event_count);
    try expectEvent(&rec, 0, .pass, 206);
}
