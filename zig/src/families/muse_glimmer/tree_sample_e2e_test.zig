//! End-to-end live Metal.verify (linear + branching tree) vs firstMasked/queueOne parity tests with negative controls.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const lanes = @import("lanes");
const be = lanes.backend;
const metallib_mod = @import("muse_glimmer_metallib");

const H: u32 = 256;
const I: u32 = 512;
const NH: u32 = 4;
const NKV: u32 = 2;
const HD: u32 = 128;
const QDIM: u32 = NH * HD;
const KVDIM: u32 = NKV * HD;
const V: u32 = 256;
const NL: u32 = 2;
const WORDS: usize = (V + 31) / 32;
const STEPS: usize = 6; // t0 (firstMasked) + t1..t4 (verify window) + t5 (post-keep continuation)

const SynthModel = struct {
    buf: mtl.Buffer,
    model: mg.weights.Model,

    fn init(a: std.mem.Allocator, dev: mtl.Device) !SynthModel {
        var cfg = mg.config.Config{
            .layers = NL,
            .hidden = H,
            .intermediate = I,
            .n_heads = NH,
            .n_kv = NKV,
            .head_dim = HD,
            .vocab = V,
            .max_pos = 64,
            .sliding_window = 16,
            .rms_norm_eps = 1e-6,
            .post_norm_eps = 1e-5,
            .qk_scale_factor = 3.87,
            .output_multiplier = 2.0,
            .final_logit_softcapping = 20.0,
            .full_count = 1,
            .sliding_count = 1,
        };
        cfg.is_full[0] = false;
        cfg.is_full[1] = true;
        cfg.layer_kv_idx[0] = 0;
        cfg.layer_kv_idx[1] = 0;
        cfg.rope_theta[0] = 500000.0;
        cfg.rope_theta[1] = 0.0;

        var cur: usize = 0;
        const take = struct {
            fn f(p: *usize, n: usize) usize {
                const off = p.*;
                p.* = (off + n + 15) & ~@as(usize, 15);
                return off;
            }
        }.f;

        const embed_off = take(&cur, V * H);
        const final_off = take(&cur, H);
        const lm_off = take(&cur, V * H);
        var loffs: [NL][12]usize = undefined;
        for (0..NL) |li| {
            loffs[li] = .{
                take(&cur, H),
                take(&cur, QDIM * H),
                take(&cur, KVDIM * H),
                take(&cur, KVDIM * H),
                take(&cur, QDIM * H),
                take(&cur, H * QDIM),
                take(&cur, H),
                take(&cur, H),
                take(&cur, I * H),
                take(&cur, I * H),
                take(&cur, H * I),
                take(&cur, H),
            };
        }

        const buf = try dev.buffer(cur * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        const data = buf.slice(u16, cur);
        var prng = std.Random.DefaultPrng.init(0xE2E5_A19E_1096);
        const rng = prng.random();
        for (data) |*cell| {
            cell.* = mg.exl3_weights.f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.08);
        }
        for (0..V * H) |idx| {
            data[embed_off + idx] = mg.exl3_weights.f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.45);
        }
        for (0..H) |d| {
            data[final_off + d] = mg.exl3_weights.f32ToBf16(0.9 + 0.2 * rng.float(f32));
        }

        const layers = try a.alloc(mg.weights.Layer, NL);
        errdefer a.free(layers);
        const refAt = struct {
            fn f(b: mtl.Buffer, off: usize) mg.store.Ref {
                return .{ .buf = b, .off = off * 2 };
            }
        }.f;
        const linAt = struct {
            fn f(b: mtl.Buffer, off: usize) mg.weights.Linear {
                return .{ .bf16 = .{ .buf = b, .off = off * 2 } };
            }
        }.f;
        for (0..NL) |li| {
            layers[li] = .{
                .input_norm = refAt(buf, loffs[li][0]),
                .q_proj = linAt(buf, loffs[li][1]),
                .k_proj = linAt(buf, loffs[li][2]),
                .v_proj = linAt(buf, loffs[li][3]),
                .gate_proj = linAt(buf, loffs[li][4]),
                .o_proj = linAt(buf, loffs[li][5]),
                .post_attn_norm = refAt(buf, loffs[li][6]),
                .pre_ffn_norm = refAt(buf, loffs[li][7]),
                .mlp_gate = linAt(buf, loffs[li][8]),
                .mlp_up = linAt(buf, loffs[li][9]),
                .mlp_down = linAt(buf, loffs[li][10]),
                .post_ffn_norm = refAt(buf, loffs[li][11]),
            };
        }

        return .{
            .buf = buf,
            .model = .{
                .a = a,
                .c = cfg,
                .embed = refAt(buf, embed_off),
                .final_norm = refAt(buf, final_off),
                .lm_head = linAt(buf, lm_off),
                .layers = layers,
            },
        };
    }

    fn deinit(self: *SynthModel) void {
        self.model.deinit();
        self.buf.deinit();
    }
};

fn buildStepMasks() [STEPS][WORDS]u32 {
    var out: [STEPS][WORDS]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x6A44_A8E1);
    const rng = prng.random();
    for (&out) |*row| {
        for (row) |*w| {
            // Keep ~50% of tokens allowed per word, never all-zero or all-ones.
            const raw = rng.int(u32);
            w.* = (raw & 0xAAAA_AAAA) | 0x0505_0505;
        }
    }
    return out;
}

fn firstMasked(b: be.Backend, s: *lanes.Stream, pos: u64, mask: []const u32) !u32 {
    const f = b.vtable.first_masked orelse return error.MissingFirstMasked;
    return b.read(try f(b.ptr, s, pos, mask));
}

fn plainStep(b: be.Backend, s: *lanes.Stream, feed_tok: u32, pos: u64, mask: []const u32) !u32 {
    const q_tok = try b.read(try b.queue(s, .{ .value = feed_tok }, pos));
    if (mask.len == 0) return q_tok;
    const m_tok = try firstMasked(b, s, pos, mask);
    try std.testing.expect(lanes.grammar.allows(mask, @as(usize, m_tok)));
    return m_tok;
}

fn runPlain(
    a: std.mem.Allocator,
    b: be.Backend,
    prompt: []const u32,
    sampling: ?lanes.Sampling,
    masked: bool,
    step_masks: *const [STEPS][WORDS]u32,
) ![STEPS]u32 {
    var s = try lanes.Stream.init(a, .{ .id = "plain", .prompt = prompt, .max_new = 16, .sampling = sampling });
    defer s.deinit(a);
    try b.prefill(&s);
    defer b.release(&s);

    var toks: [STEPS]u32 = undefined;
    const p: u64 = prompt.len;
    const m0: []const u32 = if (masked) &step_masks[0] else &.{};
    toks[0] = try firstMasked(b, &s, p, m0);
    if (masked) try std.testing.expect(lanes.grammar.allows(m0, @as(usize, toks[0])));
    for (0..STEPS - 1) |k| {
        const mk: []const u32 = if (masked) &step_masks[k + 1] else &.{};
        toks[k + 1] = try plainStep(b, &s, toks[k], p + k + 1, mk);
    }
    return toks;
}

fn checkLinearVerify(
    a: std.mem.Allocator,
    b: be.Backend,
    prompt: []const u32,
    sampling: ?lanes.Sampling,
    masked: bool,
    step_masks: *const [STEPS][WORDS]u32,
    plain: *const [STEPS]u32,
) !void {
    var s = try lanes.Stream.init(a, .{ .id = "lin", .prompt = prompt, .max_new = 16, .sampling = sampling });
    defer s.deinit(a);
    try b.prefill(&s);
    defer b.release(&s);

    const p: u64 = prompt.len;
    const m0: []const u32 = if (masked) &step_masks[0] else &.{};
    const t0 = try firstMasked(b, &s, p, m0);
    try std.testing.expectEqual(plain[0], t0);

    var lin_masks: [4 * WORDS]u32 = undefined;
    if (masked) {
        for (0..4) |r| @memcpy(lin_masks[r * WORDS ..][0..WORDS], &step_masks[r + 1]);
    }
    const drafts = [_]u32{ plain[1], plain[2], plain[3] };
    const positions = [_]u64{ p + 1, p + 2, p + 3, p + 4 };
    const win = be.Window{
        .stream = &s,
        .pending = plain[0],
        .held = 0,
        .tokens = &drafts,
        .parents = null,
        .positions = &positions,
        .masks = if (masked) &lin_masks else &.{},
    };
    var sampled: [4]u32 = @splat(0);
    var out_drafts: [3]u32 = @splat(0);
    var out = [_]be.Verified{.{ .sampled = &sampled, .drafts = &out_drafts }};
    try b.verify(&.{win}, &out);
    for (0..4) |r| {
        try std.testing.expectEqual(plain[r + 1], sampled[r]);
    }

    const keep_path = [_]u32{ 0, 1, 2, 3 };
    const keep_paths = [_][]const u32{&keep_path};
    try b.keep(&.{win}, &keep_paths);
    const m5: []const u32 = if (masked) &step_masks[5] else &.{};
    const t5 = try plainStep(b, &s, plain[4], p + 5, m5);
    try std.testing.expectEqual(plain[5], t5);
}

fn checkTreeVerify(
    a: std.mem.Allocator,
    b: be.Backend,
    prompt: []const u32,
    sampling: ?lanes.Sampling,
    masked: bool,
    step_masks: *const [STEPS][WORDS]u32,
    plain: *const [STEPS]u32,
) !void {
    var s = try lanes.Stream.init(a, .{ .id = "tree", .prompt = prompt, .max_new = 16, .sampling = sampling });
    defer s.deinit(a);
    try b.prefill(&s);
    defer b.release(&s);

    const p: u64 = prompt.len;
    const m0: []const u32 = if (masked) &step_masks[0] else &.{};
    const t0 = try firstMasked(b, &s, p, m0);
    try std.testing.expectEqual(plain[0], t0);

    // Branching tree (0->{1,2}, 1->{3}, 2->{4,5}, 4->{6}, 5->{7}) with non-linear winning path [0, 2, 5, 7].
    const parents = [_]i32{ -1, 0, 0, 1, 2, 2, 4, 5 };
    const depths = [_]usize{ 0, 1, 1, 2, 2, 2, 3, 3 };
    const tree_tokens = [_]u32{
        (plain[1] + 1) % V, // row 1 (decoy sibling)
        plain[1], // row 2 (winning depth 1)
        (plain[2] + 3) % V, // row 3 (decoy under row 1)
        (plain[2] + 5) % V, // row 4 (decoy sibling under row 2)
        plain[2], // row 5 (winning depth 2)
        (plain[3] + 7) % V, // row 6 (decoy under row 4)
        plain[3], // row 7 (winning depth 3)
    };
    const positions = [_]u64{ p + 1, p + 2, p + 2, p + 3, p + 3, p + 3, p + 4, p + 4 };
    var tree_masks: [8 * WORDS]u32 = undefined;
    if (masked) {
        for (depths, 0..) |d, r| @memcpy(tree_masks[r * WORDS ..][0..WORDS], &step_masks[d + 1]);
    }
    const win = be.Window{
        .stream = &s,
        .pending = plain[0],
        .held = 0,
        .tokens = &tree_tokens,
        .parents = &parents,
        .positions = &positions,
        .masks = if (masked) &tree_masks else &.{},
    };
    var sampled: [8]u32 = @splat(0);
    var out_drafts: [7]u32 = @splat(0);
    var out = [_]be.Verified{.{ .sampled = &sampled, .drafts = &out_drafts }};
    try b.verify(&.{win}, &out);

    const win_path = [_]u32{ 0, 2, 5, 7 };
    for (win_path, 0..) |row_idx, step_i| {
        try std.testing.expectEqual(plain[step_i + 1], sampled[row_idx]);
    }

    // Non-linear keep schedules deferred KV compaction, executed inside the follow-up step.
    const keep_paths = [_][]const u32{&win_path};
    try b.keep(&.{win}, &keep_paths);
    const m5: []const u32 = if (masked) &step_masks[5] else &.{};
    const t5 = try plainStep(b, &s, plain[4], p + 5, m5);
    try std.testing.expectEqual(plain[5], t5);
}

fn checkMaskNegativeControl(
    a: std.mem.Allocator,
    b: be.Backend,
    prompt: []const u32,
    sampling: ?lanes.Sampling,
    base_mask: ?*const [WORDS]u32,
    plain: *const [STEPS]u32,
) !void {
    var bad_mask: [WORDS]u32 = if (base_mask) |bm| bm.* else @splat(std.math.maxInt(u32));
    const win_tok = plain[1];
    bad_mask[win_tok / 32] &= ~(@as(u32, 1) << @intCast(win_tok % 32));
    const p: u64 = prompt.len;

    // 1. Linear Metal.verify with cleared winning bit must deterministically diverge.
    {
        var s = try lanes.Stream.init(a, .{ .id = "neg-lin-mask", .prompt = prompt, .max_new = 8, .sampling = sampling });
        defer s.deinit(a);
        try b.prefill(&s);
        defer b.release(&s);

        const pos1 = [_]u64{p + 1};
        const win = be.Window{
            .stream = &s,
            .pending = plain[0],
            .held = 0,
            .tokens = &.{},
            .parents = null,
            .positions = &pos1,
            .masks = &bad_mask,
        };
        var sampled: [1]u32 = @splat(0);
        var out_drafts: [0]u32 = .{};
        var out = [_]be.Verified{.{ .sampled = &sampled, .drafts = &out_drafts }};
        try b.verify(&.{win}, &out);
        const bad_tok = sampled[0];
        try std.testing.expect(plain[1] != bad_tok);
        try std.testing.expect(lanes.grammar.allows(&bad_mask, @as(usize, bad_tok)));
    }

    // 2. Branching tree Metal.verify with cleared winning bit on row 0 must also diverge.
    {
        var s = try lanes.Stream.init(a, .{ .id = "neg-tree-mask", .prompt = prompt, .max_new = 8, .sampling = sampling });
        defer s.deinit(a);
        try b.prefill(&s);
        defer b.release(&s);

        const parents = [_]i32{ -1, 0, 0 };
        const toks = [_]u32{ plain[1], (plain[1] + 1) % V };
        const pos3 = [_]u64{ p + 1, p + 2, p + 2 };
        var masks3: [3 * WORDS]u32 = @splat(std.math.maxInt(u32));
        @memcpy(masks3[0..WORDS], &bad_mask);
        const win = be.Window{
            .stream = &s,
            .pending = plain[0],
            .held = 0,
            .tokens = &toks,
            .parents = &parents,
            .positions = &pos3,
            .masks = &masks3,
        };
        var sampled: [3]u32 = @splat(0);
        var out_drafts: [2]u32 = @splat(0);
        var out = [_]be.Verified{.{ .sampled = &sampled, .drafts = &out_drafts }};
        try b.verify(&.{win}, &out);
        const bad_tok = sampled[0];
        try std.testing.expect(plain[1] != bad_tok);
        try std.testing.expect(lanes.grammar.allows(&bad_mask, @as(usize, bad_tok)));
    }
}

fn checkSeedNegativeControl(
    a: std.mem.Allocator,
    b: be.Backend,
    prompt: []const u32,
    sampling: lanes.Sampling,
    masked: bool,
    step_masks: *const [STEPS][WORDS]u32,
    plain: *const [STEPS]u32,
) !void {
    var bad_sp = sampling;
    bad_sp.seed ^= 0x9E37_79B9_7F4A_7C15;
    const p: u64 = prompt.len;

    var s = try lanes.Stream.init(a, .{ .id = "neg-seed", .prompt = prompt, .max_new = 8, .sampling = bad_sp });
    defer s.deinit(a);
    try b.prefill(&s);
    defer b.release(&s);

    var lin_masks: [4 * WORDS]u32 = undefined;
    if (masked) {
        for (0..4) |r| @memcpy(lin_masks[r * WORDS ..][0..WORDS], &step_masks[r + 1]);
    }
    const drafts = [_]u32{ plain[1], plain[2], plain[3] };
    const positions = [_]u64{ p + 1, p + 2, p + 3, p + 4 };
    const win = be.Window{
        .stream = &s,
        .pending = plain[0],
        .held = 0,
        .tokens = &drafts,
        .parents = null,
        .positions = &positions,
        .masks = if (masked) &lin_masks else &.{},
    };
    var sampled: [4]u32 = @splat(0);
    var out_drafts: [3]u32 = @splat(0);
    var out = [_]be.Verified{.{ .sampled = &sampled, .drafts = &out_drafts }};
    try b.verify(&.{win}, &out);

    var first_mismatch: ?struct { plain_tok: u32, bad_tok: u32 } = null;
    for (0..4) |r| {
        if (plain[r + 1] != sampled[r]) {
            first_mismatch = .{ .plain_tok = plain[r + 1], .bad_tok = sampled[r] };
            break;
        }
    }
    try std.testing.expect(first_mismatch != null);
    try std.testing.expect(first_mismatch.?.plain_tok != first_mismatch.?.bad_tok);
}

test "Muse Glimmer E2E Metal.verify (linear + tree) == firstMasked/queue across greedy, masked, and host-sampled + controls" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    var synth = try SynthModel.init(a, dev);
    defer synth.deinit();

    const metal = try mg.backend.Metal.init(a, &synth.model, null, null, dev, q, &k, 2, 64, &.{synth.buf});
    defer metal.deinit();
    const b = metal.backend();

    const prompt = [_]u32{ 3, 17, 42, 7, 55, 11 };
    try checkWarmYield(a, b, &prompt);
    const step_masks = buildStepMasks();

    const ModeCase = struct {
        sampling: ?lanes.Sampling,
        masked: bool,
        want_mode: mg.backend_tree.DrawMode,
    };
    const cases = [_]ModeCase{
        // 1. Greedy unmasked (GPU argmax)
        .{ .sampling = null, .masked = false, .want_mode = .greedy_unmasked },
        // 2. Greedy + grammar mask (in-CB GPU grammar mask + GPU argmax)
        .{ .sampling = null, .masked = true, .want_mode = .greedy_masked },
        // 3. Host-sampled top_k (unmasked + grammar-masked)
        .{ .sampling = .{ .seed = 0x5EED_0001, .temperature = 0.8, .top_k = 20, .top_p = 0.90, .min_p = 0.02 }, .masked = false, .want_mode = .sampled_host },
        .{ .sampling = .{ .seed = 0x5EED_0002, .temperature = 0.8, .top_k = 20, .top_p = 0.90, .min_p = 0.02 }, .masked = true, .want_mode = .sampled_host },
        // 4. Host-sampled full-vocab (unmasked + grammar-masked)
        .{ .sampling = .{ .seed = 0x5EED_0003, .temperature = 0.8, .top_k = 0, .top_p = 0.95, .min_p = 0.02 }, .masked = false, .want_mode = .sampled_host },
        .{ .sampling = .{ .seed = 0x5EED_0004, .temperature = 0.8, .top_k = 0, .top_p = 0.95, .min_p = 0.02 }, .masked = true, .want_mode = .sampled_host },
    };

    for (cases) |cs| {
        try std.testing.expectEqual(cs.want_mode, mg.backend_tree.selectMode(cs.sampling, cs.masked));
        const plain = try runPlain(a, b, &prompt, cs.sampling, cs.masked, &step_masks);
        try checkLinearVerify(a, b, &prompt, cs.sampling, cs.masked, &step_masks, &plain);
        try checkTreeVerify(a, b, &prompt, cs.sampling, cs.masked, &step_masks, &plain);
        try checkMaskNegativeControl(a, b, &prompt, cs.sampling, if (cs.masked) &step_masks[1] else null, &plain);
        if (cs.sampling) |sp| {
            try checkSeedNegativeControl(a, b, &prompt, sp, cs.masked, &step_masks, &plain);
        }
    }
}

fn checkWarmYield(a: std.mem.Allocator, b: be.Backend, prompt: []const u32) !void {
    const Probe = struct {
        saved: u32 = 0,
        fn waiting(ptr: *anyopaque) bool {
            const stream: *lanes.Stream = @ptrCast(@alignCast(ptr));
            return stream.fill_at.load(.acquire) >= 2;
        }
        fn keep(ptr: *anyopaque, _: *lanes.Stream, at: u32) void {
            const probe: *@This() = @ptrCast(@alignCast(ptr));
            probe.saved = at;
        }
    };
    var probe = Probe{};
    var s = try lanes.Stream.init(a, .{ .id = "warm", .prompt = prompt, .chunks = &.{2}, .max_new = 0 });
    defer s.deinit(a);
    s.yield_check = .{ .ptr = &s, .check = Probe.waiting };
    s.reuse.hook = .{ .ptr = &probe, .at = Probe.keep };
    defer b.release(&s);
    try std.testing.expectError(error.Yielded, b.prefill(&s));
    try std.testing.expectEqual(2, probe.saved);
    try std.testing.expectEqual(2, s.fill_at.load(.acquire));
    s.cancel_check = s.yield_check;
    try std.testing.expectError(error.Cancelled, b.prefill(&s));
}
