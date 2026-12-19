//! Tests for PEFT regex matching, BF16 finite-value packing bounds, and nonzero 17-tensor LiteTree scoring.
const std = @import("std");
const st = @import("../safetensors.zig");
const bf16 = @import("bf16_round");
const cfg = @import("config.zig");
const pattern = @import("pattern.zig");
const weights = @import("weights.zig");
const schedule = @import("schedule.zig");
const tree_head = @import("tree_head.zig");
const t = std.testing;

fn makeZeroHead(gpa: std.mem.Allocator) !weights.LoadedTreeHead {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const c: cfg.TreeHeadConfig = .{ .k = 4, .d_embed = 4, .d_h = 4, .depth = 4, .hid = 6, .m_h = 2, .r = 2 };
    const allocZ = struct {
        fn call(alloc: std.mem.Allocator, n: usize) ![]f32 {
            const buf = try alloc.alloc(f32, n);
            @memset(buf, 0.0);
            return buf;
        }
    }.call;
    const m_w = try allocZ(a, 4);
    const t_tab = try allocZ(a, 4 * 5 * 4);
    const wh_w = try allocZ(a, 8);
    const wm_w = try allocZ(a, 4);
    const wu_w = try allocZ(a, 8);
    const wv_w = try allocZ(a, 8);
    const bn = try allocZ(a, 4);
    const eq = try allocZ(a, 4);
    const g = try allocZ(a, 8);
    const gh = try allocZ(a, 8);
    const log_a = try allocZ(a, 4);
    const mlp0_b = try allocZ(a, 6);
    const mlp0_w = try allocZ(a, 6 * c.mlpIn());
    const mlp2_b = try allocZ(a, c.mlpOut());
    const mlp2_w = try allocZ(a, c.mlpOut() * 6);
    const q_w = try allocZ(a, c.qWidth());
    const w_w = try allocZ(a, 4);
    return .{
        .arena = arena,
        .config = c,
        .m_weight = m_w,
        .t_table = t_tab,
        .wh_weight = wh_w,
        .wm_weight = wm_w,
        .wu_weight = wu_w,
        .wv_weight = wv_w,
        .bn = bn,
        .eq = eq,
        .g = g,
        .gh = gh,
        .log_a = log_a,
        .mlp0_bias = mlp0_b,
        .mlp0_weight = mlp0_w,
        .mlp2_bias = mlp2_b,
        .mlp2_weight = mlp2_w,
        .q_weight = q_w,
        .w_weight = w_w,
    };
}

fn basisEmbed(_: *const anyopaque, tok: u32, out: []f32) bool {
    @memset(out, 0.0);
    out[tok % out.len] = 1.0;
    return true;
}

test "SoloSpec PEFT target_modules: strict regex, layer restriction, qualified lists, and unsupported rejection" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const neg_json =
        \\{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":"^not_o_proj$"}
    ;
    const neg_cfg = try cfg.parseAdapterConfig(a, neg_json);
    try t.expect(!(try neg_cfg.admitsModule("model.layers.3.self_attn.o_proj")));
    try t.expect(try neg_cfg.admitsModule("not_o_proj"));
    const wild_json =
        \\{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none","target_modules":".*self_attn\\..*_proj$"}
    ;
    const wild_cfg = try cfg.parseAdapterConfig(a, wild_json);
    try t.expect(try wild_cfg.admitsModule("model.layers.3.self_attn.o_proj"));
    try t.expect(!(try wild_cfg.admitsModule("model.layers.0.linear_attn.out_proj")));
    const layer_json =
        \\{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none",
        \\"target_modules":"^model\\.layers\\.(0|2)\\.self_attn\\.(q_proj|o_proj)$"}
    ;
    const layer_cfg = try cfg.parseAdapterConfig(a, layer_json);
    try t.expect(try layer_cfg.admitsModule("model.layers.0.self_attn.o_proj"));
    try t.expect(try layer_cfg.admitsModule("model.layers.2.self_attn.o_proj"));
    try t.expect(!(try layer_cfg.admitsModule("model.layers.1.self_attn.o_proj")));
    try t.expect(!(try layer_cfg.admitsModule("model.layers.0.linear_attn.out_proj")));
    const gemma_json =
        \\{"peft_type":"LORA","r":512,"lora_alpha":1024,"bias":"none",
        \\"target_modules":"^model\\.language_model\\.layers\\.[0-9]+\\.self_attn\\.(q_proj|k_proj|v_proj|o_proj)$"}
    ;
    const gemma_cfg = try cfg.parseAdapterConfig(a, gemma_json);
    const parsed_gemma = cfg.parseTensorName("base_model.model.model.language_model.layers.12.self_attn.o_proj.lora_A.weight").?;
    try t.expectEqualStrings("model.language_model.layers.12.self_attn.o_proj", parsed_gemma.full_module);
    try t.expect(try gemma_cfg.admitsModule(parsed_gemma.full_module));
    try t.expect(!(try gemma_cfg.admitsModule("model.layers.12.self_attn.o_proj")));
    const qual_json =
        \\{"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none",
        \\"target_modules":["layers.0.self_attn.o_proj"]}
    ;
    const qual_cfg = try cfg.parseAdapterConfig(a, qual_json);
    try t.expect(try qual_cfg.admitsModule("model.layers.0.self_attn.o_proj"));
    try t.expect(!(try qual_cfg.admitsModule("model.layers.1.self_attn.o_proj")));
    try t.expect(!(try qual_cfg.admitsModule("model.xlayers.0.self_attn.o_proj")));
    const unsupported = [_]struct { raw: []const u8, json: []const u8 }{
        .{ .raw = "(?=o_proj)o_proj", .json = "(?=o_proj)o_proj" },
        .{ .raw = "o_proj\\1", .json = "o_proj\\\\1" },
        .{ .raw = "layers.[0-9", .json = "layers.[0-9" },
        .{ .raw = "layers.(0|1", .json = "layers.(0|1" },
        .{ .raw = "layers.{1,2}", .json = "layers.{1,2}" },
        .{ .raw = "*o_proj", .json = "*o_proj" },
    };
    for (unsupported) |bad| {
        try t.expectError(error.UnsupportedTargetPattern, pattern.validate(bad.raw));
        const body = try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":\"{s}\"}}", .{bad.json});
        try t.expectError(error.UnsupportedTargetPattern, cfg.parseAdapterConfig(a, body));
    }
    const specs = [_]weights.LayerSpec{
        .{ .is_linear = false, .in_dim = 4, .out_dim = 4 },
        .{ .is_linear = false, .in_dim = 4, .out_dim = 4 },
    };
    var hdr: st.Header = .empty;
    try hdr.put(a, "base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight", .{ .dtype = .f32, .rank = 2, .shape = .{ 8, 4, 1, 1, 1 }, .begin = 0, .end = 128 });
    try hdr.put(a, "base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight", .{ .dtype = .f32, .rank = 2, .shape = .{ 4, 8, 1, 1, 1 }, .begin = 128, .end = 256 });
    try t.expectError(error.UntargetedAdapterModule, weights.validateAdapterHeader(t.allocator, layer_cfg, hdr, &specs));
}

test "SoloSpec BF16 packing: accepts max finite BF16 boundary and rejects FP32 values rounding to infinity" {
    const max_finite_exact: f32 = @bitCast(@as(u32, 0x7f7f_0000));
    const neg_max_exact: f32 = @bitCast(@as(u32, 0xff7f_0000));
    const max_round_down: f32 = @bitCast(@as(u32, 0x7f7f_7fff));
    const pos_round_inf: f32 = @bitCast(@as(u32, 0x7f7f_ffff));
    const neg_round_inf: f32 = @bitCast(@as(u32, 0xff7f_ffff));
    const tie_to_inf: f32 = @bitCast(@as(u32, 0x7f7f_8000));
    try t.expectEqual(@as(u16, 0x7f80), bf16.bits(pos_round_inf));
    try t.expectEqual(@as(u16, 0xff80), bf16.bits(neg_round_inf));
    var a_ok = [_]f32{ max_finite_exact, neg_max_exact, max_round_down, -max_round_down };
    var b_ok = [_]f32{ max_finite_exact, neg_max_exact, max_round_down, -max_round_down };
    const lw_ok: weights.LayerWeights = .{ .slot = .attn_o, .in_dim = 2, .out_dim = 2, .rank = 2, .a = &a_ok, .b = &b_ok };
    var dst: [4]u16 = undefined;
    try weights.LoadedAdapter.packTransposedABf16(lw_ok, &dst);
    try t.expectEqual(@as(u16, 0x7f7f), dst[0]);
    try t.expectEqual(@as(u16, 0xff7f), dst[2]);
    try weights.LoadedAdapter.packScaledTransposedBBf16(lw_ok, 1.0, &dst);
    try t.expectEqual(@as(u16, 0x7f7f), dst[0]);
    for ([_]f32{ pos_round_inf, neg_round_inf, tie_to_inf }) |bad| {
        var a_bad = [_]f32{ bad, 0.0, 0.0, 0.0 };
        var lw_a = lw_ok;
        lw_a.a = &a_bad;
        try t.expectError(error.NonFiniteAdapter, weights.LoadedAdapter.packTransposedABf16(lw_a, &dst));
        var b_bad = [_]f32{ 0.0, bad, 0.0, 0.0 };
        var lw_b = lw_ok;
        lw_b.b = &b_bad;
        try t.expectError(error.NonFiniteAdapter, weights.LoadedAdapter.packScaledTransposedBBf16(lw_b, 1.0, &dst));
    }
    try t.expectError(error.NonFiniteAdapter, weights.LoadedAdapter.packScaledTransposedBBf16(lw_ok, 2.0, &dst));
}

test "SoloSpec LiteTree: nonzero 17-tensor groups measurably steer rankings, temperature, and tree topology" {
    const ids = [_]u32{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
    const logits = [_]f32{ 3.0, 1.0, 0.5, 0.0, 3.0, 1.0, 0.5, 0.0, 3.0, 1.0, 0.5, 0.0 };
    const hidden = [_]f32{ 1.0, 0.5, -0.5, 0.25, 0.2, 0.9, -0.1, 0.3, 0.4, -0.3, 0.8, 0.1 };
    const dummy: u8 = 0;
    const cands: tree_head.Candidates = .{
        .rows = 3,
        .topk = 4,
        .ids = &ids,
        .logits = &logits,
        .hidden = &hidden,
        .d_h = 4,
        .embed_ctx = &dummy,
        .embed_fn = basisEmbed,
    };
    const headless = try tree_head.selectTree(t.allocator, null, cands, null, 0, 5, 2);
    var head = try makeZeroHead(t.allocator);
    defer head.deinit();
    const zero_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 5, 2);
    try t.expectEqual(headless.tokens[0], zero_prop.tokens[0]);
    try t.expectApproxEqAbs(headless.own_logp[0] - @log(@as(f64, 2.0)), zero_prop.own_logp[0], 1e-9);
    // T table flips top candidate at row 0 from rank 0 (token 0) to rank 2 (token 2).
    head.t_table[(0 * 5 + 4) * 4 + 2] = 6.0;
    const t_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expectEqual(@as(u32, 2), t_prop.tokens[0]);
    @memset(head.t_table, 0.0);
    // Bilinear path (M, Wu, Wv, g) promotes token 3 given parent token 0.
    head.wu_weight[0] = 2.0;
    head.m_weight[0] = 2.0;
    head.g[0] = 2.0;
    head.wv_weight[3] = 1.5;
    const bil_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expectEqual(@as(u32, 3), bil_prop.tokens[0]);
    @memset(head.wu_weight, 0.0);
    @memset(head.m_weight, 0.0);
    @memset(head.g, 0.0);
    @memset(head.wv_weight, 0.0);
    // Unary w.weight promotes token 1.
    head.w_weight[1] = 4.0;
    const w_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expectEqual(@as(u32, 1), w_prop.tokens[0]);
    @memset(head.w_weight, 0.0);
    // Repeat eq bonus promotes parent token 3 when parent_token == 3.
    head.eq[0] = 6.0;
    const eq_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 3, 4, 2);
    try t.expectEqual(@as(u32, 3), eq_prop.tokens[0]);
    @memset(head.eq, 0.0);
    // Hidden + MLP path (Wh, gh, Wm, mlp.0, mlp.2[0..K)) promotes token 2 via hidden summary.
    head.wh_weight[0] = 2.0;
    head.gh[0] = 1.5;
    head.wm_weight[0] = 1.0;
    head.mlp0_weight[0] = 2.0;
    head.mlp2_weight[2 * 6 + 0] = 2.0;
    const mlp_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expectEqual(@as(u32, 2), mlp_prop.tokens[0]);
    // MLP output K+1 sharpens temperature (raises top-1 log-prob relative to zero head).
    head.mlp2_weight[2 * 6 + 0] = 0.0;
    head.mlp2_weight[5 * 6 + 0] = 0.5;
    const sharp_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expect(sharp_prop.own_logp[0] > zero_prop.own_logp[0] + 0.1);
    // MLP output K + bn + q.weight control continuation logSigmoid and depth-vs-breadth topology.
    head.mlp2_weight[5 * 6 + 0] = 0.0;
    head.mlp2_weight[4 * 6 + 0] = 2.0;
    const cont_mlp = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expect(cont_mlp.own_logp[0] > zero_prop.own_logp[0] + 0.5);
    @memset(head.wh_weight, 0.0);
    @memset(head.gh, 0.0);
    @memset(head.wm_weight, 0.0);
    @memset(head.mlp0_weight, 0.0);
    @memset(head.mlp2_weight, 0.0);
    // Positive bn[1] favors deeper child expansion over a broader depth-0 sibling; negative bn[1] flips it.
    head.bn[0] = 0.0;
    head.bn[1] = 6.0;
    const deep_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 3, 2);
    try t.expectEqual(@as(i32, 0), deep_prop.parents[1]);
    head.bn[1] = -6.0;
    const wide_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 3, 2);
    try t.expectEqual(@as(i32, -1), wide_prop.parents[1]);
    @memset(head.bn, 0.0);
    // log_a sharpens row-0 distribution directly.
    head.log_a[0] = 1.5;
    const loga_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expect(loga_prop.own_logp[0] > zero_prop.own_logp[0] + 0.1);
    head.log_a[0] = 0.0;
    // q.weight reacts to top-2 margin and shifts continuation score.
    head.q_weight[2 * 4 + 1] = 4.0;
    const q_prop = try tree_head.selectTree(t.allocator, &head, cands, null, 0, 4, 2);
    try t.expect(q_prop.own_logp[0] > zero_prop.own_logp[0] + 0.4);
}

test "SoloSpec R1: PEFT full match and continuation backtracking" {
    try t.expect(!try pattern.match("o_proj", "model.layers.3.self_attn.o_proj"));
    try t.expect(!try pattern.match("^model", "model.layers.3"));
    try t.expect(!try pattern.match("o_proj$", "model.o_proj"));
    try t.expect(try pattern.match("o_proj", "o_proj"));
    try t.expect(try pattern.match("^model\\.layers\\.(1|12)\\.self_attn\\.o_proj$", "model.layers.12.self_attn.o_proj"));
    try t.expect(try pattern.match("(ab|a)b", "ab"));
    try t.expect(try pattern.match("(a*)a", "aaa"));
    try t.expect(try pattern.match("((a|ab)+)c", "abac"));
    try t.expect(try pattern.match("(a?)*b", "b"));
    const list: cfg.AdapterConfig = .{ .rank = 1, .alpha = 1, .scale = 1, .target_modules = &.{"o_proj"} };
    try t.expect(try list.admitsModule("model.layers.3.self_attn.o_proj"));
}
