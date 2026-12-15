//! Real Metal kernels and seeded Inkling2 models for one forced-path arm.
const std = @import("std");
const generated = @import("forced_path_switches");
const mtl = @import("metal");
const core = @import("core");
const lanes = @import("lanes");
const ck = @import("../../../core/checkpoint_metal.zig");
const cfg = @import("../config.zig");
const plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const dense = @import("dense.zig");
const sample = @import("sample.zig");
const draws = @import("draw.zig");
const fwd = @import("forward.zig");
const st = @import("state.zig");
const backend = @import("backend.zig");
const small_model = @import("small_model.zig");
const small_fwd = @import("small_forward.zig");
const ss = @import("small_state.zig");
const sources = @import("inkling2_metal");
const tree_seed = @import("synthetic_fixture.zig");
const draft_q4 = @import("draft_head_q4.zig");
const exl3 = core.exl3_projection;
const preflight = @import("forced_path_preflight.zig");

pub const Outcome = struct { ids: []u32, dispatch: []u8, witness: ?[64]u8 = null };
fn bf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}
fn tensor(device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, rng: std.Random, comptime T: type, dims: []const usize, scale: f32) !ck.Tensor {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const buf = try device.buffer(@max(n * @sizeOf(T), 16), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    for (buf.slice(T, n)) |*v| v.* = if (T == u16) bf((rng.float(f32) * 2 - 1) * scale) else @floatCast((rng.float(f32) * 2 - 1) * scale);
    try owned.append(gpa, buf);
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    for (dims, 0..) |d, i| shape[i] = d;
    const dtype: ck.DType = if (T == u16) .bf16 else .f32;
    return .{ .buffer = buf, .offset = 0, .bytes = n * @sizeOf(T), .dtype = dtype, .shape = shape, .rank = dims.len };
}
fn exl3Matrix(device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, rng: std.Random, k: usize, n: usize, bits: u16) !exl3.ExpertDescriptor {
    const halves: u16 = bits * 2;
    const words = (k / 16) * (n / 16) * @as(usize, halves) * 8;
    const tb = try device.buffer(words * 2, mtl.ResourceOptions.shared);
    errdefer tb.deinit();
    for (tb.slice(u16, words)) |*v| v.* = rng.int(u16);
    try owned.append(gpa, tb);
    const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
    errdefer su.deinit();
    for (su.slice(f16, k)) |*v| v.* = @floatCast(rng.float(f32) * 0.2 - 0.1);
    try owned.append(gpa, su);
    const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    errdefer sv.deinit();
    for (sv.slice(f16, n)) |*v| v.* = @floatCast(rng.float(f32) * 0.2 - 0.1);
    try owned.append(gpa, sv);
    return exl3.descriptor(.{ .trellis = .{ .buffer = tb }, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = k, .n = n, .width = .{ .halves = halves }, .codebook = .mul1, .suh_format = .f16, .svh_format = .f16 });
}
fn smallConfig() cfg.Config {
    return .{ .quant = .exl3_kortexa_v1, .text = .{ .hidden = ss.hidden, .layers = 6, .vocab = 64, .unpadded_vocab = 64, .local = .{ .q = ss.heads, .kv = ss.kv_heads, .dim = 128 }, .global = .{ .q = ss.heads, .kv = ss.kv_heads, .dim = 128 }, .window = 1024, .d_rel = 16, .rel_extent = 1024, .log_floor = 8192, .log_alpha = 0.1, .eps = 1e-6, .qk_clip = 22.627416997969522, .rel_clip = 8, .block = 6, .experts = ss.expert_count, .topk = ss.experts_per_token, .expert_inter = ss.intermediate, .route_scale = 8, .gate_cap = 4, .up_cap = 25, .logit_cap = 30, .max_context = 4096, .loop = null }, .vision = .{ .hidden = 1, .layers = 0, .heads = 1, .mlp_ratio = 1, .patch = 1, .grid = 1, .merge = 1, .proj_hidden = 1, .text_hidden = 1, .eps = 1e-6 }, .mtp = null, .eos = 0, .image_token = 1 };
}
fn smallModel(gpa: std.mem.Allocator) !*small_model.Model {
    const device = try mtl.Device.init();
    errdefer device.deinit();
    const queue = try device.queue();
    errdefer queue.deinit();
    var prng = std.Random.DefaultPrng.init(0x5094_2026);
    const rng = prng.random();
    const m = try gpa.create(small_model.Model);
    errdefer gpa.destroy(m);
    m.* = undefined;
    m.gpa = gpa;
    m.device = device;
    m.queue = queue;
    m.checkpoint = ck.Checkpoint.init(gpa);
    errdefer m.checkpoint.deinit();
    m.expert_buffers = .empty;
    m.config = smallConfig();
    var precs: [6]plan.Precision = @splat(.exl3);
    m.weight_plan = try plan.build(&m.config.text, &precs);
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (owned.items) |b| b.deinit();
        owned.deinit(gpa);
    }
    const h = ss.hidden;
    const vocab = 64;
    const embed = try tensor(device, &owned, gpa, rng, u16, &.{ vocab, h }, 0.2);
    const en = try tensor(device, &owned, gpa, rng, u16, &.{h}, 0.5);
    const norm = try tensor(device, &owned, gpa, rng, u16, &.{h}, 0.5);
    const unembed = try tensor(device, &owned, gpa, rng, u16, &.{ vocab, h }, 0.05);
    const oq = try tensor(device, &owned, gpa, rng, f32, &.{h}, 0.1);
    const aq1 = try tensor(device, &owned, gpa, rng, f32, &.{h}, 0.1);
    const aq3 = try tensor(device, &owned, gpa, rng, f32, &.{ 3, h }, 0.1);
    const mq = try tensor(device, &owned, gpa, rng, f32, &.{h}, 0.1);
    const wq = try tensor(device, &owned, gpa, rng, u16, &.{ ss.query_width, h }, 0.02);
    const wk = try tensor(device, &owned, gpa, rng, u16, &.{ ss.kv_width, h }, 0.02);
    const wv = try tensor(device, &owned, gpa, rng, u16, &.{ ss.kv_width, h }, 0.02);
    const wr = try tensor(device, &owned, gpa, rng, u16, &.{ ss.rel_width, h }, 0.02);
    const wo = try tensor(device, &owned, gpa, rng, u16, &.{ h, ss.query_width }, 0.02);
    const gate = try tensor(device, &owned, gpa, rng, u16, &.{ ss.query_width, h }, 0.02);
    const sink = try tensor(device, &owned, gpa, rng, u16, &.{ ss.heads, h }, 0.02);
    const qs = try tensor(device, &owned, gpa, rng, u16, &.{ ss.heads, 128 }, 0.5);
    const rs = try tensor(device, &owned, gpa, rng, u16, &.{ ss.heads, 16 }, 0.5);
    const rp = try tensor(device, &owned, gpa, rng, u16, &.{ 16, 1024 }, 0.05);
    const cs = try tensor(device, &owned, gpa, rng, u16, &.{ ss.kv_width, 1, 4 }, 0.1);
    const cd = try tensor(device, &owned, gpa, rng, u16, &.{ 4, ss.kv_width }, 0.1);
    const cp = try tensor(device, &owned, gpa, rng, u16, &.{ 32, h }, 0.02);
    const hn = try tensor(device, &owned, gpa, rng, u16, &.{h}, 0.5);
    const hc = try tensor(device, &owned, gpa, rng, u16, &.{ h, 1, 4 }, 0.1);
    const rw = try tensor(device, &owned, gpa, rng, u16, &.{ ss.expert_count, h }, 0.02);
    const rb = try tensor(device, &owned, gpa, rng, f32, &.{ss.expert_count}, 0.1);
    var w13: [3]exl3.ExpertDescriptor = undefined;
    var w2: [3]exl3.ExpertDescriptor = undefined;
    const first_expert = owned.items.len;
    for ([_]u16{ 2, 3, 4 }, 0..) |bits, i| {
        w13[i] = try exl3Matrix(device, &owned, gpa, rng, h, 2 * ss.intermediate, bits);
        w2[i] = try exl3Matrix(device, &owned, gpa, rng, ss.intermediate, h, bits);
    }
    const last_expert = owned.items.len;
    const aqs = try gpa.alloc(ck.Tensor, 5);
    errdefer gpa.free(aqs);
    for (aqs, 0..) |*q, i| q.* = if (cfg.isGlobal(@intCast(i + 1))) aq3 else aq1;
    const mqs = try gpa.alloc(ck.Tensor, 6);
    errdefer gpa.free(mqs);
    @memset(mqs, mq);
    const layers = try gpa.alloc(small_model.LayerWeights, 6);
    errdefer gpa.free(layers);
    for (layers, 0..) |*l, i| {
        const d13 = try device.buffer(ss.expert_count * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
        const d2 = try device.buffer(ss.expert_count * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
        for (0..ss.expert_count) |e| {
            d13.slice(exl3.ExpertDescriptor, ss.expert_count)[e] = w13[(e + i) % 3];
            d2.slice(exl3.ExpertDescriptor, ss.expert_count)[e] = w2[(e + i) % 3];
        }
        const ids = try gpa.alloc(mtl.objc.Id, last_expert - first_expert);
        for (owned.items[first_expert..last_expert], 0..) |b, j| ids[j] = b.id;
        const conv: small_model.Conv = if (cfg.isGlobal(@intCast(i))) .{ .dynamic = .{ .static_w = cd, .projection = cp } } else .{ .static = cs };
        l.* = .{ .attn = .{ .wq = wq, .wk = wk, .wv = wv, .wr = wr, .wo = wo, .gate = gate, .sink = sink, .q_scale = qs, .rel_scale = rs, .rel_projection = rp, .k_conv = conv, .v_conv = conv, .q_norm = hn, .k_norm = hn, .v_norm = hn }, .attn_conv = hc, .mlp_norm = hn, .mlp_conv = hc, .router_weight = rw, .router_bias = rb, .experts = .{ .w13_descs = d13, .w2_descs = d2, .shard_ids = ids, .count = ss.expert_count } };
    }
    m.expert_buffers = owned;
    m.weights = .{ .embed = embed, .embed_norm = en, .norm = norm, .unembed = unembed, .output_query = oq, .attn_queries = aqs, .mlp_queries = mqs, .layers = layers };
    m.pipes = try small_model.Pipelines.load(gpa, device);
    return m;
}
fn promptIds(gpa: std.mem.Allocator, text: []const u8, minimum: usize, vocab: u32) ![]u32 {
    if (text.len == 0) return error.EmptyPrompt;
    const ids = try gpa.alloc(u32, @max(minimum, text.len));
    for (ids, 0..) |*id, i| id.* = 2 + @as(u32, @intCast((@as(usize, text[i % text.len]) + i * 17) % @min(@as(usize, vocab) - 3, 1000)));
    return ids;
}
fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits[1..], 1..) |v, i| {
        if (v > logits[best]) best = i;
    }
    return @intCast(best);
}
fn smallRun(gpa: std.mem.Allocator, m: *small_model.Model, text: []const u8, max_new: usize, chunk: usize) ![]u32 {
    const vocab = m.config.text.unpadded_vocab;
    const ids = try promptIds(gpa, text, 32, vocab);
    defer gpa.free(ids);
    var s = try ss.Scratch.initFor(m.device, ss.max_rows, vocab);
    defer s.deinit();
    var cache = try ss.Cache.initFor(m.device, ids.len + max_new + 2, &m.weight_plan, ss.max_rows, vocab);
    defer cache.deinit();
    var at: usize = 0;
    while (at < ids.len) {
        const take = @min(chunk, ids.len - at);
        try small_fwd.run(m, &s, &cache, ids[at .. at + take], .{});
        cache.len += take;
        at += take;
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    for (0..max_new) |step| {
        const next = argmax(cache.logits.slice(f32, vocab));
        try out.append(gpa, next);
        if (step + 1 < max_new) {
            try small_fwd.run(m, &s, &cache, &.{next}, .{});
            cache.len += 1;
        }
    }
    return out.toOwnedSlice(gpa);
}
const Mode = enum { ordinary, batched, tree };
const Choice = struct { gpu: bool = false, sampling: ?lanes.Sampling = null };
fn miniNext(gpa: std.mem.Allocator, m: *@import("model.zig").Model, s: *st.Scratch, ref: st.Ref, position: u64, choice: Choice, values: []f32, out: mtl.Buffer) !u32 {
    if (choice.gpu) {
        try sample.drawOne(m.queue, &m.sample, &m.glue, s, ref, .{ .how = sample.drawHow(choice.sampling, position), .out = .{ .buf = out } }, m.config.text.unpadded_vocab);
        return out.slice(u32, 1)[0];
    }
    return draws.draw(gpa, ref.buf.slice(f32, m.config.text.unpadded_vocab)[ref.off / 4 ..][0..m.config.text.unpadded_vocab], values, choice.sampling, position, &.{});
}
fn miniRun(gpa: std.mem.Allocator, m: *@import("model.zig").Model, text: []const u8, max_new: usize, chunk: usize, mode: Mode, choice: Choice) ![]u32 {
    const vocab = m.config.text.unpadded_vocab;
    const ids = try promptIds(gpa, text, 32, vocab);
    defer gpa.free(ids);
    var s = try st.Scratch.init(m.device, st.max_rows);
    defer s.deinit();
    const out_buf = try m.device.buffer(4, mtl.ResourceOptions.shared);
    defer out_buf.deinit();
    const values = try gpa.alloc(f32, vocab);
    defer gpa.free(values);
    var c0 = try st.Cache.init(m.device, ids.len + max_new + 2, &m.weight_plan);
    defer c0.deinit();
    var c1 = try st.Cache.init(m.device, ids.len + max_new + 2, &m.weight_plan);
    defer c1.deinit();
    if (mode == .batched) {
        var pair = try gpa.alloc(u32, ids.len * 2);
        defer gpa.free(pair);
        @memcpy(pair[0..ids.len], ids);
        @memcpy(pair[ids.len..], ids);
        try fwd.runShared(m, &s, &.{ .{ .cache = &c0, .rows = ids.len }, .{ .cache = &c1, .rows = ids.len } }, pair, .{ .all = true });
        c0.len = ids.len;
        c1.len = ids.len;
    } else {
        var at: usize = 0;
        while (at < ids.len) {
            const take = @min(chunk, ids.len - at);
            try fwd.run(m, &s, &c0, ids[at .. at + take], .{});
            c0.len += take;
            at += take;
        }
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    for (0..max_new) |step| {
        const ref: st.Ref = if (mode == .batched) .{ .buf = s.logits_all, .off = (if (step == 0) ids.len - 1 else 0) * vocab * 4 } else if (mode == .tree and step > 0) .{ .buf = s.logits_all } else .{ .buf = c0.logits };
        const next = try miniNext(gpa, m, &s, ref, ids.len + step, choice, values, out_buf);
        try out.append(gpa, next);
        if (step + 1 == max_new) continue;
        switch (mode) {
            .ordinary => {
                try fwd.run(m, &s, &c0, &.{next}, .{});
                c0.len += 1;
            },
            .tree => {
                try c0.beginTree(m.queue, 1, &.{-1});
                try fwd.runShared(m, &s, &.{.{ .cache = &c0, .rows = 1, .parents = &.{-1} }}, &.{next}, .{ .all = true });
                try c0.commitPath(m.queue, &.{0}, &m.tree);
            },
            .batched => {
                try fwd.runShared(m, &s, &.{ .{ .cache = &c0, .rows = 1 }, .{ .cache = &c1, .rows = 1 } }, &.{ next, next }, .{ .all = true });
                c0.len += 1;
                c1.len += 1;
            },
        }
    }
    return out.toOwnedSlice(gpa);
}
fn backendRun(gpa: std.mem.Allocator, m: *@import("model.zig").Model, text: []const u8, max_new: usize, gpu: bool, sampling: ?lanes.Sampling) ![]u32 {
    const be = try backend.Metal.init(gpa, m, .{ .capacity = 512, .streams = 2, .budget = 4 * st.cacheBytes(512), .gpu_tokens = gpu });
    defer be.deinit();
    const ids = try promptIds(gpa, text, 17, m.config.text.unpadded_vocab);
    defer gpa.free(ids);
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 1.0 + 0.01 * @as(f64, @floatFromInt(w)) };
    var facts = be.facts();
    facts.window_costs = &costs;
    var config = try lanes.Config.init(gpa, facts, 16, 16);
    defer config.deinit(gpa);
    var clk: lanes.fake.FixedClock = .{};
    var eng = lanes.Engine.init(gpa, &config, be.backend(), clk.clock());
    defer eng.deinit();
    var stream = try lanes.Stream.init(gpa, .{ .id = "forced", .prompt = ids, .max_new = @intCast(max_new), .sampling = sampling });
    defer stream.deinit(gpa);
    try eng.addStream(&stream);
    while (eng.activeCount() > 0) try eng.step();
    return gpa.dupe(u32, stream.emitted());
}
fn denseOverride(m: *@import("model.zig").Model, value: []const u8) !void {
    if (m.dense_mma) |p| p.deinit();
    if (m.dense_tiled) |p| p.deinit();
    m.dense_mma = null;
    m.dense_tiled = null;
    if (std.mem.eql(u8, value, "mma")) m.dense_mma = try dense.Mma.loadSource(m.device, sources.dense_mma);
    if (std.mem.eql(u8, value, "tiled")) m.dense_tiled = try dense.Tiled.loadSource(m.device, sources.dense_tiled);
}
fn finish(gpa: std.mem.Allocator, ids: []u32, dispatch: []const u8) !Outcome {
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, dispatch), .witness = preflight.witness };
}
fn denseDispatch(value: []const u8) []const u8 {
    if (std.mem.eql(u8, value, "matvec1")) return "sp_matvec_1";
    if (std.mem.eql(u8, value, "matvec2")) return "sp_matvec_2";
    if (std.mem.eql(u8, value, "matvec4")) return "sp_matvec_4";
    if (std.mem.eql(u8, value, "matvec8")) return "sp_matvec_8";
    if (std.mem.eql(u8, value, "matvec16")) return "sp_matvec_16";
    if (std.mem.eql(u8, value, "matvec32")) return "sp_matvec_32";
    if (std.mem.eql(u8, value, "mma")) return "tf_ink2_dense_mma";
    return "tf_ink2_dense_tiled";
}
fn runMetal(gpa: std.mem.Allocator, io: std.Io, checkpoint: []const u8, name: []const u8, value: []const u8, prompt: []const u8, max_new: usize, reference: bool) !Outcome {
    preflight.reset();
    if (std.mem.eql(u8, name, "INKLING2_SMALL_LAYOUT")) {
        const dir = try std.fs.path.join(gpa, &.{ checkpoint, value });
        defer gpa.free(dir);
        const m = try small_model.Model.load(gpa, io, dir);
        defer m.deinit();
        return finish(gpa, try smallRun(gpa, m, prompt, max_new, 1), value);
    }
    if (std.mem.eql(u8, name, "INKLING2_CUDA_ATTENTION_PARTIALS")) return error.RealBackendUnavailableOnMetalRunner;
    const small = std.mem.eql(u8, name, "INKLING2_MODEL_FAMILY") and std.mem.eql(u8, value, "small") or std.mem.eql(u8, name, "INKLING2_EXPERT_PRECISION") and std.mem.eql(u8, value, "exl3");
    if (small) {
        const m = try smallModel(gpa);
        defer m.deinit();
        return finish(gpa, try smallRun(gpa, m, prompt, max_new, 1), "small_forward.exl3_indexed");
    }
    if (std.mem.eql(u8, name, "INKLING2_SMALL_EXL3_ROWS")) {
        const count: usize = if (std.mem.eql(u8, value, "rows1x2")) 2 else if (std.mem.eql(u8, value, "rows1x4")) 4 else if (std.mem.eql(u8, value, "rows1x8")) 8 else if (std.mem.eql(u8, value, "rows2x8")) 16 else return error.UnknownExl3Rows;
        const m = try smallModel(gpa);
        defer m.deinit();
        m.pipes.exl3.gpu_cores = std.math.maxInt(u32);
        return finish(gpa, try smallRun(gpa, m, prompt, max_new, count), "small_forward.exl3: forced row batch");
    }
    if (std.mem.eql(u8, name, "INKLING2_SMALL_EXL3_SUM_WIDTH")) {
        const count: usize = if (std.mem.eql(u8, value, "combine1")) 1 else if (std.mem.eql(u8, value, "sum2")) 2 else if (std.mem.eql(u8, value, "sum3")) 4 else if (std.mem.eql(u8, value, "sum8")) 8 else 0;
        const m = try smallModel(gpa);
        defer m.deinit();
        m.pipes.exl3.gpu_cores = if (count == 0) 0 else std.math.maxInt(u32);
        return finish(gpa, try smallRun(gpa, m, prompt, max_new, @max(count, 1)), "small_forward.exl3: selected expert batch");
    }
    const m = try tree_seed.build(gpa);
    defer m.deinit();
    // The fixture initializes 256 tied-vocabulary rows; never read its unused backing capacity.
    m.config.text.vocab = 256;
    m.config.text.unpadded_vocab = 256;
    m.weights.embed.bf16.shape[0] = 256;
    m.weights.unembed.bf16.shape[0] = 256;
    var chunk: usize = 1;
    var mode: Mode = .ordinary;
    var choice: Choice = .{};
    var dispatch: ?[]const u8 = null;
    if (std.mem.eql(u8, name, "TF_INKLING2_DRAFT_HEAD_Q4")) {
        if (std.mem.eql(u8, value, "1")) {
            try preflight.q4Preflight(m);
            dispatch = draft_q4.symbol;
        } else dispatch = try preflight.drafterPreflight(m, "dspark");
    }
    if (std.mem.eql(u8, name, "INKLING2_METAL_DENSE_PATH") or std.mem.eql(u8, name, "INKLING2_METAL_DENSE_MMA")) {
        try denseOverride(m, value);
        chunk = if (std.mem.startsWith(u8, value, "matvec")) try std.fmt.parseUnsigned(usize, value[6..], 10) else if (std.mem.eql(u8, value, "mma")) 16 else 8;
        dispatch = denseDispatch(value);
    }
    if (std.mem.eql(u8, name, "INKLING2_ATTENTION_PATH")) {
        try preflight.attentionPreflight(m, value);
        chunk = if (std.mem.eql(u8, value, "prompt")) 32 else if (std.mem.eql(u8, value, "sliding_prompt")) 2 else 1;
        dispatch = value;
    }
    if (std.mem.eql(u8, name, "INKLING2_ATTENTION_SEGMENT_PATH")) {
        mode = if (std.mem.eql(u8, value, "batched")) .batched else if (std.mem.eql(u8, value, "tree")) .tree else .ordinary;
        dispatch = if (mode == .batched) "attention.prepBatched+attendBatched" else if (mode == .tree) "attention.prepTree+attendTree" else "attention.prep+attend";
    }
    if (std.mem.eql(u8, name, "INKLING2_ROUTER_PATH")) {
        chunk = if (std.mem.eql(u8, value, "split")) 2 else 1;
        dispatch = if (chunk == 2) "glue.routerSplit" else "glue.router";
    }
    if (std.mem.eql(u8, name, "INKLING2_EXPERT_OPERATION")) {
        chunk = if (std.mem.eql(u8, value, "grouped")) 2 else if (std.mem.eql(u8, value, "mma")) 16 else 1;
        if (chunk == 16 and m.experts.mma == null) return error.ExpertMmaUnavailable;
        dispatch = if (chunk == 16) "experts.group+experts.mma" else if (chunk == 2) "experts.groupBuckets+grouped" else "experts.gu+down+combine";
    }
    if (std.mem.eql(u8, name, "INKLING2_EXPERT_KERNEL")) dispatch = try preflight.expertPreflight(m, value);
    if (std.mem.eql(u8, name, "INKLING2_CONVOLUTION_STATE")) {
        if (std.mem.eql(u8, value, "static_tree")) mode = .tree;
        if (std.mem.eql(u8, value, "static_wide")) chunk = 32;
        dispatch = if (mode == .tree) "tree.convStatic" else if (chunk == 32) "glue.convStatic" else "glue.convDynamicKv";
    }
    if (std.mem.eql(u8, name, "INKLING2_CONVOLUTION_HISTORY")) {
        if (std.mem.eql(u8, value, "tree_replay")) mode = .tree;
        if (std.mem.eql(u8, value, "batched_segments")) mode = .batched;
        if (std.mem.eql(u8, value, "post_conv_static")) chunk = 32;
        dispatch = if (mode == .tree) "tree.convStatic+commitPath" else if (mode == .batched) "attention.prepBatched+commitHistories" else if (chunk == 32) "glue.convStatic" else "runtime.commit_histories";
    }
    if (std.mem.eql(u8, name, "INKLING2_INPUT_FUSION")) dispatch = try preflight.fusionPreflight(m, value);
    if (std.mem.eql(u8, name, "INKLING2_EXPERT_PRECISION")) {
        if (std.mem.eql(u8, value, "tfq3")) {
            try preflight.tfq3Preflight(m);
            dispatch = "tf_ink2_tfq3_fwht_x+moe_gu+moe_down";
        } else if (std.mem.eql(u8, value, "tfq6")) {
            if (m.tfq6 == null) return error.Tfq6CheckpointRequired;
            dispatch = "tf_ink2_tfq6_gu_softcap_a8+tfq6_moe_down_batched_a8_bf16";
        } else if (std.mem.eql(u8, value, "tfq5")) {
            try preflight.tfq5Preflight(m);
            dispatch = "tf_tfq5_moe_gu_swiglu+moe_down";
        } else {
            const mx = std.mem.eql(u8, value, "mxfp8");
            if (!mx and !std.mem.eql(u8, value, "nvfp4")) return error.UnknownExpertPrecision;
            const source = m.weights.layers[if (mx) 20 else 0];
            for (&m.weights.layers) |*layer| {
                layer.gu = source.gu;
                layer.down = source.down;
            }
            var precisions: [24]plan.Precision = @splat(if (mx) .mxfp8 else .nvfp4);
            m.weight_plan = try plan.build(&m.config.text, &precisions);
            dispatch = if (mx) "forward.all_layers.mxfp8" else "forward.all_layers.nvfp4";
        }
    }
    if (std.mem.eql(u8, name, "INKLING2_GPU_TOKENS")) return finish(gpa, try backendRun(gpa, m, prompt, max_new, std.mem.eql(u8, value, "true"), null), if (std.mem.eql(u8, value, "true")) "backend.gpu_tokens=true" else "backend.gpu_tokens=false");
    if (std.mem.eql(u8, name, "INKLING2_DRAW_BACKEND")) {
        const samp: lanes.Sampling = .{ .seed = 18508, .temperature = 0.8, .top_k = 20, .top_p = 0.9 };
        return finish(gpa, try backendRun(gpa, m, prompt, max_new, std.mem.eql(u8, value, "gpu"), samp), if (std.mem.eql(u8, value, "gpu")) "sample.drawOne(topk)" else "draw.host(topk)");
    }
    if (std.mem.eql(u8, name, "INKLING2_DRAFTER_KIND")) dispatch = if (std.mem.eql(u8, value, "none")) "target-only,no-drafter" else try preflight.drafterPreflight(m, value);
    if (std.mem.eql(u8, name, "INKLING2_DRAW_MODE")) {
        if (!std.mem.eql(u8, value, "greedy")) choice = .{ .gpu = !reference, .sampling = .{ .seed = 18508, .temperature = 0.8, .top_k = if (std.mem.eql(u8, value, "topk")) 20 else if (std.mem.eql(u8, value, "rule_1024")) 100 else 0, .top_p = if (std.mem.eql(u8, value, "full")) 1.0 else 0.9 } };
        dispatch = if (std.mem.eql(u8, value, "greedy")) "glue.argmax" else if (std.mem.eql(u8, value, "full")) "sample.full" else if (std.mem.eql(u8, value, "topk")) "sample.topk_rule" else "sample.rule_1024";
    }
    if (std.mem.eql(u8, name, "INKLING2_VISION_GEMM_KIND")) dispatch = try preflight.visionPreflight(gpa, m, value, value);
    if (std.mem.eql(u8, name, "INKLING2_VISION_TILE_LAYOUT") or std.mem.eql(u8, name, "INKLING2_VISION_SMALL_ROWS")) dispatch = try preflight.visionPreflight(gpa, m, value, null);
    if (std.mem.eql(u8, name, "INKLING2_MODEL_FAMILY") and std.mem.eql(u8, value, "mini_loop")) dispatch = "mini.forward.nvfp4+mxfp8";
    const evidence = dispatch orelse return error.UnknownFamilySwitch;
    const checked_prompt = try preflight.bind(gpa, prompt);
    defer gpa.free(checked_prompt);
    return finish(gpa, try miniRun(gpa, m, checked_prompt, max_new, chunk, mode, choice), evidence);
}
pub fn run(gpa: std.mem.Allocator, io: std.Io, selected_backend: generated.Backend, name: []const u8, value: ?[]const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize, reference: bool) !Outcome {
    if (selected_backend != .metal) return error.RealBackendUnavailableOnMetalRunner;
    const raw = value orelse if (std.mem.eql(u8, name, "TF_INKLING2_DRAFT_HEAD_Q4")) "0" else return error.NullFamilyValue;
    return runMetal(gpa, io, checkpoint, name, raw, prompt, max_new, reference);
}
