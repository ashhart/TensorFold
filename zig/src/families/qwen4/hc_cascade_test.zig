//! Host unit tests for HC-Cascade v4.0 config, 200-tensor manifest, PhaseTracker, and strict-FP32 reference.
const std = @import("std");
const cascade_cfg = @import("hc_cascade_config.zig");
const cascade_adp = @import("hc_cascade_adapter.zig");
const ref = @import("hc_cascade_reference.zig");

const t = std.testing;
const a = t.allocator;

test "HC-Cascade v4.0 config: sidecar JSON matches published Qwen4-35B-A3B defaults and rejects malformed values" {
    const json =
        \\{
        \\  "version": "hc-cascade-v4.0",
        \\  "base_model_id": "Qwen/Qwen4-35B-A3B",
        \\  "num_hidden_layers": 40,
        \\  "hidden_size": 2048,
        \\  "hc_count": 4,
        \\  "num_experts": 256,
        \\  "top_k": 8,
        \\  "router_refine_start": 12,
        \\  "router_refine_end": 40,
        \\  "hop2_start": 12,
        \\  "hop2_end": 28,
        \\  "router_refine_rank": 16,
        \\  "router_max_logit_delta": 2.0,
        \\  "hop2_query_rank": 64,
        \\  "hop2_router_rank": 16,
        \\  "hop2_out_rank": 32,
        \\  "hop2_u_gate_bias": -2.5,
        \\  "hop2_gate_init": 0.55,
        \\  "hop2_target_lanes": [2, 3],
        \\  "teacher_top_k": 24,
        \\  "rms_eps": 1e-06
        \\}
    ;
    const adp = try cascade_cfg.parseSidecar(a, json);
    try t.expectEqual(@as(usize, 40), adp.num_hidden_layers);
    try t.expectEqual(@as(usize, 8192), adp.streamDim());
    try t.expectEqual(@as(usize, 28), adp.routerRefineCount());
    try t.expectEqual(@as(usize, 16), adp.hop2Count());
    try t.expectEqualSlices(u8, &.{ 2, 3 }, adp.targetLanes());
    try t.expect(adp.phase_gated);
    try t.expectEqual(@as(?usize, null), adp.routerRefineIndex(11));
    try t.expectEqual(@as(?usize, 0), adp.routerRefineIndex(12));
    try t.expectEqual(@as(?usize, 27), adp.routerRefineIndex(39));
    try t.expectEqual(@as(?usize, null), adp.hop2Index(28));
    try t.expectEqual(@as(?usize, 15), adp.hop2Index(27));

    try t.expectError(error.BadHcCascadeConfig, cascade_cfg.parseSidecar(a, "{\"version\":\"wrong\"}"));
    try t.expectError(error.BadHcCascadeRange, cascade_cfg.parseSidecar(a, "{\"version\":\"hc-cascade-v4.0\",\"hop2_start\":28,\"hop2_end\":28}"));
    try t.expectError(error.BadHcCascadeTargetLanes, cascade_cfg.parseSidecar(a, "{\"version\":\"hc-cascade-v4.0\",\"hop2_target_lanes\":[2,2]}"));
    try t.expectError(error.BadHcCascadeTargetLanes, cascade_cfg.parseSidecar(a, "{\"version\":\"hc-cascade-v4.0\",\"hop2_target_lanes\":[4]}"));
}

test "HC-Cascade v4.0 manifest: exact 200 tensors, 18.21M params, FP32/BF16-mixed payload sizes and validation" {
    const adp: cascade_cfg.Adapter = .{};
    try t.expectEqual(@as(usize, 200), cascade_adp.count(adp));
    try t.expectEqual(@as(usize, 18_202_640), try cascade_adp.paramCount(adp));
    try t.expectEqual(@as(usize, 72_810_560), try cascade_adp.payloadBytes(adp, .fp32));
    try t.expectEqual(@as(usize, 36_667_456), try cascade_adp.payloadBytes(adp, .bf16_mixed));

    var map: std.StringHashMapUnmanaged(cascade_adp.HeaderEntry) = .empty;
    defer {
        var it = map.keyIterator();
        while (it.next()) |k| a.free(k.*);
        map.deinit(a);
    }
    const Pop = struct {
        map: *std.StringHashMapUnmanaged(cascade_adp.HeaderEntry),
        pub fn visit(self: *@This(), name: []const u8, dt: cascade_adp.TensorDType, shape: []const usize) !void {
            var sh: [4]usize = @splat(0);
            for (shape, 0..) |d, i| sh[i] = d;
            try self.map.put(a, try a.dupe(u8, name), .{ .dtype = dt, .shape = sh, .rank = shape.len });
        }
    };
    var pop: Pop = .{ .map = &map };
    try cascade_adp.expected(adp, .bf16_mixed, &pop);
    try t.expectEqual(cascade_adp.Precision.bf16_mixed, try cascade_adp.check(adp, map.count(), map));
    try t.expectError(error.UnexpectedTensorCount, cascade_adp.check(adp, map.count() + 1, map));

    map.getPtr("router_refiners.12.down_proj.weight").?.dtype = .f32;
    try t.expectEqual(cascade_adp.Precision.mixed, try cascade_adp.check(adp, map.count(), map));
    map.getPtr("router_refiners.12.down_proj.weight").?.shape[0] = 32;
    try t.expectError(error.UnexpectedShape, cascade_adp.check(adp, map.count(), map));
}

test "HC-Cascade v4.0 PhaseTracker: prefill, think/answer transitions, multi-turn EOS, verify rollback and uniform" {
    const think: cascade_cfg.ThinkTokens = .{ .start_id = 10, .end_id = 11 };
    const eos = [_]u32{2};
    var tr: cascade_cfg.PhaseTracker = .{};
    var mask: [8]u32 = undefined;

    // 1. Thinking prompt ending inside `<think>` -> prefill runs Stock (0), decode inside think runs Cascade (1).
    try t.expect(!tr.stage(&.{ 1, 10, 5 }, true, true, think, &eos, mask[0..3]));
    try t.expectEqualSlices(u32, &.{ 0, 0, 0 }, mask[0..3]);
    tr.commit(3);
    try t.expect(tr.in_think);

    // 2. Normal thinking decode token -> active (1).
    try t.expect(tr.stage(&.{42}, false, true, think, &eos, mask[0..1]));
    try t.expectEqual(@as(u32, 1), mask[0]);
    tr.commit(1);
    try t.expect(tr.in_think);

    // 3. Speculative verify window crossing `</think>` with partial keep rollback and then full commit.
    try t.expect(tr.stage(&.{ 43, 44, 11, 50, 51 }, false, true, think, &eos, mask[0..5]));
    try t.expectEqualSlices(u32, &.{ 1, 1, 0, 0, 0 }, mask[0..5]);
    tr.commit(2);
    try t.expect(tr.in_think);
    try t.expect(tr.stage(&.{ 45, 11, 52 }, false, true, think, &eos, mask[0..3]));
    try t.expectEqualSlices(u32, &.{ 1, 0, 0 }, mask[0..3]);
    tr.commit(3);
    try t.expect(!tr.in_think);

    // 4. Post-`</think>` answer tokens -> all 0 (Stock fast-path).
    try t.expect(!tr.stage(&.{ 60, 61 }, false, true, think, &eos, mask[0..2]));
    try t.expectEqualSlices(u32, &.{ 0, 0 }, mask[0..2]);
    tr.commit(2);

    // 5. Non-thinking prompt `<think></think>` -> prefill 0, decode 0.
    tr.initFromPrefix(&.{ 1, 10, 11, 5 }, think, &eos);
    try t.expect(!tr.in_think);
    try t.expect(!tr.stage(&.{77}, false, true, think, &eos, mask[0..1]));
    try t.expectEqual(@as(u32, 0), mask[0]);

    // 6. Multi-turn chat: unclosed `<think>` reset by EOS token before a non-thinking turn.
    tr.initFromPrefix(&.{ 1, 10, 42, 2, 3, 4 }, think, &eos);
    try t.expect(!tr.in_think);

    // 7. Raw prompt opening `<think>` mid-decode, then rollback on commit(0), then commit(1).
    try t.expect(tr.stage(&.{10}, false, true, think, &eos, mask[0..1]));
    try t.expectEqual(@as(u32, 1), mask[0]);
    tr.commit(0);
    try t.expect(!tr.in_think);
    try t.expect(tr.stage(&.{10}, false, true, think, &eos, mask[0..1]));
    tr.commit(1);
    try t.expect(tr.in_think);

    // 8. Uniform override (`phase_gated = false`) forces all rows active even during prefill and after `</think>`.
    tr.reset();
    try t.expect(tr.stage(&.{ 1, 11, 2 }, true, false, think, &eos, mask[0..3]));
    try t.expectEqualSlices(u32, &.{ 1, 1, 1 }, mask[0..3]);
}

test "HC-Cascade v4.0 resolveThinkTokens: reads tokenizer JSON and falls back to Qwen4 canonical IDs" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    // Empty dir with Qwen4 vocab falls back to canonical (248068, 248069).
    const q4 = cascade_cfg.resolveThinkTokens(a, std.testing.io, dir_path, .{}, cascade_cfg.qwen4_vocab_size);
    try t.expectEqual(@as(?u32, 248068), q4.start_id);
    try t.expectEqual(@as(?u32, 248069), q4.end_id);

    // Explicit tokenizer_config.json overrides defaults.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "tokenizer_config.json",
        .data = "{\"added_tokens_decoder\":{\"12\":{\"content\":\"<think>\"},\"13\":{\"content\":\"</think>\"}}}",
    });
    const custom = cascade_cfg.resolveThinkTokens(a, std.testing.io, dir_path, .{}, 64);
    try t.expectEqual(@as(?u32, 12), custom.start_id);
    try t.expectEqual(@as(?u32, 13), custom.end_id);
}

test "HC-Cascade v4.0 strict-FP32 reference: Step-0 identity, bitwise inactive mask, and lane isolation" {
    const hc: usize = 4;
    const d: usize = 8;
    const s = hc * d;
    const e: usize = 16;
    const k_top: usize = 4;
    const rows: usize = 2;

    var hc_norm: [rows * s]u16 = undefined;
    for (0..hc_norm.len) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.25;
        hc_norm[i] = ref.f32ToBf16(v);
    }
    var base_logits: [rows * e]u16 = undefined;
    for (0..base_logits.len) |i| base_logits[i] = ref.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.3);
    base_logits[e] = 0x8000; // -0.0 on inactive row 1 must survive bit-exact.

    var rr_down: [4 * s]f32 = undefined;
    for (0..rr_down.len) |i| rr_down[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 11)) - 5)) * 0.1;
    var rr_up_zero: [e * 4]f32 = @splat(0.0);
    var out_logits: [rows * e]u16 = undefined;
    const mask = [_]u32{ 1, 0 };

    // Step-0 identity with zero up_proj preserves logits exactly on active and inactive rows.
    const rrp: ref.RouterRefineParams = .{ .stream_dim = s, .num_experts = e, .rank = 4, .max_logit_delta = 2.0 };
    try ref.routerRefine(a, rrp, .{ .down_proj = &rr_down, .up_proj = &rr_up_zero }, rows, &hc_norm, &base_logits, &mask, &out_logits);
    for (0..e) |i| try t.expectEqual(ref.bf16ToF32(base_logits[i]), ref.bf16ToF32(out_logits[i]));
    try t.expectEqualSlices(u16, base_logits[e..], out_logits[e..]);

    // Non-zero up_proj mutates active row 0 within [-2, 2] and keeps row 1 bitwise identical (including -0.0).
    var rr_up_nz: [e * 4]f32 = @splat(5.0);
    try ref.routerRefine(a, rrp, .{ .down_proj = &rr_down, .up_proj = &rr_up_nz }, rows, &hc_norm, &base_logits, &mask, &out_logits);
    try t.expectEqualSlices(u16, base_logits[e..], out_logits[e..]);
    var changed: usize = 0;
    for (0..e) |i| {
        const diff = @abs(ref.bf16ToF32(out_logits[i]) - ref.bf16ToF32(base_logits[i]));
        try t.expect(diff <= 2.05);
        if (out_logits[i] != base_logits[i]) changed += 1;
    }
    try t.expect(changed > 0);

    // Hop-2 orthogonal lane injection mutates strictly lanes (2, 3) on active row 0 and preserves lanes (0, 1) & row 1.
    const h2p: ref.Hop2Params = .{
        .hc_count = hc,
        .hidden_size = d,
        .num_experts = e,
        .top_k = k_top,
        .query_rank = 4,
        .router_rank = 4,
        .out_rank = 4,
        .max_logit_delta = 2.0,
        .eps = 1e-6,
        .target_lanes = &.{ 2, 3 },
    };
    var ugw: [s]f32 = @splat(0.1);
    const ugb = [_]f32{0.5};
    var qd: [4 * s]f32 = @splat(0.05);
    var qu: [d * 4]f32 = @splat(0.05);
    var rdd: [4 * d]f32 = @splat(0.05);
    var rdu: [e * 4]f32 = @splat(0.05);
    var gh: [2 * d]f32 = @splat(0.55);
    var od: [4 * d]f32 = @splat(0.2);
    var ou: [2 * d * 4]f32 = @splat(0.4);
    const h2w: ref.Hop2Weights = .{
        .u_gate_w = &ugw,
        .u_gate_b = &ugb,
        .query_down = &qd,
        .query_up = &qu,
        .router_delta_down = &rdd,
        .router_delta_up = &rdu,
        .g_hop2 = &gh,
        .out_down = &od,
        .out_up = &ou,
    };
    var u_t: [rows]f32 = undefined;
    var q_hop2: [rows * d]u16 = undefined;
    try ref.hop2QueryAndGate(a, h2p, h2w, rows, &hc_norm, &mask, &u_t, &q_hop2);
    try t.expect(u_t[0] > 0.0 and u_t[0] < 1.0);
    try t.expectEqual(@as(f32, 0.0), u_t[1]);

    var picks: [rows * k_top]i32 = undefined;
    var wts: [rows * k_top]u16 = undefined;
    try ref.hop2Route(a, h2p, h2w, rows, &q_hop2, &base_logits, &picks, &wts);
    for (0..rows) |r| {
        var wsum: f32 = 0.0;
        for (0..k_top) |j| wsum += ref.bf16ToF32(wts[r * k_top + j]);
        try t.expectApproxEqAbs(@as(f32, 1.0), wsum, 0.02);
    }

    var h_out: [rows * s]u16 = undefined;
    try ref.hop2Inject(a, h2p, h2w, rows, &hc_norm, &q_hop2, &u_t, &mask, &h_out);
    // Inactive row 1 is bitwise identical across all 4 lanes.
    try t.expectEqualSlices(u16, hc_norm[s..], h_out[s..]);
    // Active row 0 lanes (0, 1) are bitwise identical; lanes (2, 3) are updated.
    try t.expectEqualSlices(u16, hc_norm[0 .. 2 * d], h_out[0 .. 2 * d]);
    var lane23_changed: usize = 0;
    for (2 * d..4 * d) |i| if (h_out[i] != hc_norm[i]) {
        lane23_changed += 1;
    };
    try t.expect(lane23_changed > 0);

    // Invalid top_k bounds in hop2Route are cleanly refused.
    for ([_]usize{ 0, 17, e + 1 }) |bad_k| {
        var bad_p = h2p;
        bad_p.top_k = bad_k;
        try t.expectError(error.BadCascadeReferenceShape, ref.hop2Route(a, bad_p, h2w, rows, &q_hop2, &base_logits, &picks, &wts));
    }

    // Sidecar fallback merge preserves omitted keys and distinguishes base model config.json.
    try t.expect(!cascade_cfg.isSidecarJson(a, "{\"model_type\":\"qwen4_moe\",\"hidden_size\":2048}"));
    try t.expect(cascade_cfg.isSidecarJson(a, "{\"version\":\"hc-cascade-v4.0\"}"));
    const fb: cascade_cfg.Adapter = .{ .phase_gated = false, .think_start_id = 10, .think_end_id = 11 };
    const merged = try cascade_cfg.parseSidecarWithFallback(a, "{\"version\":\"hc-cascade-v4.0\",\"router_refine_rank\":8}", fb);
    try t.expectEqual(@as(usize, 8), merged.router_refine_rank);
    try t.expectEqual(false, merged.phase_gated);
    try t.expectEqual(@as(?u32, 10), merged.think_start_id);
    try t.expectEqual(@as(?u32, 11), merged.think_end_id);
}
