//! A seeded Kolibri-1 or 1.1 checkpoint in the released layout: real attention geometry, fewer layers, experts, tokens.
const std = @import("std");
const core = @import("core");

const fixture = core.checkpoint_fixture;
const fp8 = core.quant.fp8;

/// What the file shrinks; heads, head dim, hidden, expert width and window stay the released model's.
pub const Shape = struct {
    full: []const bool = &.{ false, false, true }, // a layer's kind: sliding (false) or full attention
    experts: usize = 8,
    top_k: usize = 6,
    vocab: usize = 1024,
    hidden: usize = 2560,
    heads: usize = 48,
    kv_heads: usize = 4,
    head_dim: usize = 128,
    width: usize = 512, // routed and shared experts alike
    window: usize = 513,
    seed: u64 = 0x6b6f6c,
    eos: u32 = 1023,
    split: bool = false, // two shards, layer 1's expert 0 gate in the first and its up and down in the second
    decisive: bool = false, // routes set by the bias (keys 1 apart), the head the embedding: margins far past noise
    v11: bool = false, // Kolibri 1.1: bf16 attention, `full` layers indexed (K and V NVFP4), the fields below
    dense: []const bool = &.{}, // 1.1: a layer's MLP alone, `dense_width` wide (mlp_only_layers)
    kv_from: []const ?u8 = &.{}, // 1.1: a layer reading an earlier indexed layer's cache (kv_source_layers)
    dense_width: usize = 1024,
};

/// Kolibri 1.1's kinds in four layers: a dense sliding one, two indexed with their own caches, one reading layer 1's.
pub const v11: Shape = .{ .full = &.{ false, true, true, true }, .v11 = true, .dense = &.{ true, false, false, false }, .kv_from = &.{ null, null, null, 1 } };

fn isDense(s: Shape, i: usize) bool {
    return i < s.dense.len and s.dense[i];
}

fn source(s: Shape, i: usize) ?u8 {
    return if (i < s.kv_from.len) s.kv_from[i] else null;
}

/// The parity checkpoint: two sliding layers then a full one, 8 experts top-6 and the shared one.
pub const parity: Shape = .{};
/// Two shards splitting one expert (as 30 of 50 released layers do); every tensor a multiple of 16 bytes.
pub const split: Shape = .{ .full = &.{ false, true }, .experts = 8, .top_k = 2, .vocab = 32, .hidden = 512, .heads = 4, .kv_heads = 1, .width = 128, .window = 3, .eos = 31, .split = true };

/// The exact gate's checkpoints: parity's or wide's geometry, decisive routes and head.
pub fn decisiveOf(s: Shape) Shape {
    var x = s;
    x.decisive = true;
    x.seed +%= 1;
    return x;
}

/// The seed of the selftest's prompt ids, which the Metal and CUDA arms both draw with `prompt`.
pub const prompt_seed = 0x4b31;

/// Token ids below `vocab` from `r`: the prompt every arm runs over these checkpoints.
pub fn prompt(r: std.Random, out: []u32, vocab: usize) void {
    for (out) |*t| t.* = r.uintLessThan(u32, @intCast(vocab));
}

/// sha256 of `dir`'s config.json then model.safetensors; refused unless the loader resolves `path` to that one file.
pub fn digest(gpa: std.mem.Allocator, io: std.Io, path: []const u8, dir: std.Io.Dir) ![32]u8 {
    const files = try core.checkpoint_host.shardFiles(gpa, io, path);
    defer {
        for (files) |f| gpa.free(f);
        gpa.free(files);
    }
    const want = try std.fmt.allocPrint(gpa, "{s}/model.safetensors", .{path});
    defer gpa.free(want);
    if (files.len != 1 or !std.mem.eql(u8, files[0], want)) return error.StaleCheckpoint;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const u8{ "config.json", "model.safetensors" }) |name| {
        const bytes = try dir.readFileAlloc(io, name, gpa, .limited(1 << 32));
        defer gpa.free(bytes);
        h.update(bytes);
    }
    return h.finalResult();
}

/// The cross-backend run over these checkpoints (CUDA `kolibri-fixture`, Metal `against`): one prompt, two arms.
pub const dump = struct {
    pub const tokens_n = 640; // past one 576-key ring of 16-row calls, as the selftest
    pub const chunk = 16; // B: 16-row calls, then one row at a time from `singles`
    pub const singles = 592;
    /// 1.1's cases: past the 2,184-key capacity; B's 16-row call at 2,176 straddles it, single rows from 2,192
    pub const sel_tokens = 3072;
    pub const sel_singles = 2192;
    pub const ids_n = sel_tokens; // the prompt's ids: each case reads its first `tokens`
    pub const fp4_rows = 97; // the NVFP4 round on shared bytes: core nvfp4_round.hazards rows of 4 key heads
    pub const fp4_width = 512;
    pub const fp4_seed = 0x4e56;
    pub const Case = struct { name: []const u8, shape: Shape, exact: bool, tokens: usize = tokens_n, singles: usize = singles };
    pub const cases = [_]Case{
        .{ .name = "parity", .shape = parity, .exact = false },
        .{ .name = "parity-exact", .shape = decisiveOf(parity), .exact = true },
        .{ .name = "wide", .shape = wide, .exact = false },
        .{ .name = "wide-exact", .shape = decisiveOf(wide), .exact = true },
        .{ .name = "v11", .shape = v11, .exact = false, .tokens = sel_tokens, .singles = sel_singles },
        .{ .name = "v11-exact", .shape = decisiveOf(v11), .exact = true, .tokens = sel_tokens, .singles = sel_singles },
    };
};

/// The selection's shared bytes (sel.out): an owner's and a reader's query rows over one cache, a near tie planted.
pub const sel = @import("fixture_sel.zig");

/// A route slot no backend writes: route buffers start filled with it, so a missed copy shows.
pub const poison: u32 = 0xffff_ffff;

/// The first `[layer][row][top_k + 1]` row not a route: unwritten, bad id, repeat, shared not last; dense: written.
pub fn badRoute(routes: []const u32, rows: usize, top_k: usize, experts: usize, dense: []const bool) ?struct { layer: usize, row: usize } {
    const slots = top_k + 1;
    for (0..routes.len / (rows * slots)) |l| for (0..rows) |r| {
        if (l < dense.len and dense[l]) {
            for (routes[(l * rows + r) * slots ..][0..slots]) |x| if (x != poison) return .{ .layer = l, .row = r };
            continue;
        }
        const p = routes[(l * rows + r) * slots ..][0..slots];
        var ok = p[top_k] == experts;
        for (p[0..top_k], 0..) |e, i| {
            if (e >= experts or std.mem.indexOfScalar(u32, p[0..i], e) != null) ok = false;
        }
        if (!ok) return .{ .layer = l, .row = r };
    };
    return null;
}

/// Each row's argmax (equal logits: the lower id), or the first row holding a NaN or an infinity.
pub fn argmaxRows(logits: []const f32, vocab: usize, out: []u32) ?usize {
    for (out, 0..) |*t, r| {
        const row = logits[r * vocab ..][0..vocab];
        for (row) |x| if (!std.math.isFinite(x)) return r;
        t.* = @intCast(std.mem.indexOfMax(f32, row));
    }
    return null;
}

/// All 384 experts top-6 in one sliding layer: upper expert ids, uneven groups and the real router width.
pub const wide: Shape = .{ .full = &.{false}, .experts = 384 };

const Gen = struct {
    a: std.mem.Allocator,
    rng: std.Random.DefaultPrng,
    list: std.ArrayList(fixture.Entry) = .empty,

    fn add(g: *Gen, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !void {
        try g.list.append(g.a, .{ .name = name, .dtype = dtype, .shape = try g.a.dupe(usize, shape), .bytes = bytes });
    }

    /// bf16 values mean + spread * N(0, 1), rounded to nearest even.
    fn bf16(g: *Gen, name: []const u8, shape: []const usize, mean: f32, spread: f32) !void {
        var n: usize = 1;
        for (shape) |d| n *= d;
        const out = try g.a.alloc(u16, n);
        const r = g.rng.random();
        for (out) |*o| o.* = toBf16(mean + spread * @as(f32, @floatCast(r.floatNorm(f64))));
        try g.add(name, "BF16", shape, std.mem.sliceAsBytes(out));
    }

    /// The last bias entry as rank levels: expert e < k at k - e, every other at -(e - k + 1).
    fn ranks(g: *Gen, k: usize) void {
        const it = g.list.items;
        const bias: []u16 = @alignCast(std.mem.bytesAsSlice(u16, @constCast(it[it.len - 1].bytes)));
        for (bias, 0..) |*b, e| b.* = toBf16(if (e < k) @floatFromInt(k - e) else -@as(f32, @floatFromInt(e - k + 1)));
    }

    /// The last router and bias entries' expert 1 made expert 0's: equal logits and keys, ties to the lower id.
    fn tie(g: *Gen, d: usize) void {
        const it = g.list.items;
        const router: []u8 = @constCast(it[it.len - 2].bytes);
        const bias: []u8 = @constCast(it[it.len - 1].bytes);
        @memcpy(router[2 * d ..][0 .. 2 * d], router[0 .. 2 * d]);
        @memcpy(bias[2..4], bias[0..2]);
    }

    /// e4m3 codes [n, k] (signed zeros, subnormals, normals to 2^1; no NaN) and fp32 scales unequal block to block.
    fn fp8Proj(g: *Gen, pre: []const u8, n: usize, k: usize) !void {
        const r = g.rng.random();
        const w = try g.a.alloc(u8, n * k);
        for (w) |*c| {
            const sign: u8 = if (r.boolean()) 0x80 else 0;
            const pick = r.uintLessThan(u8, 32);
            const e: u8 = if (pick == 0) 0 else 3 + pick % 6; // 1 in 32 subnormal or zero; else 2^-4 .. 2^1
            c.* = sign | (e << 3) | r.uintLessThan(u8, 8);
        }
        const nb = fp8.blocks(n);
        const kb = fp8.blocks(k);
        const s = try g.a.alloc(f32, nb * kb);
        const base = 0.5 / @sqrt(@as(f32, @floatFromInt(k)));
        for (s) |*v| v.* = base * (0.5 + r.float(f32)); // adjacent blocks differ: a misplaced scale shows
        try g.add(try std.fmt.allocPrint(g.a, "{s}.weight", .{pre}), "F8_E4M3", &.{ n, k }, w);
        try g.add(try std.fmt.allocPrint(g.a, "{s}.weight_scale_inv", .{pre}), "F32", &.{ nb, kb }, std.mem.sliceAsBytes(s));
    }
};

pub fn toBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

/// The layer numbers of `s`'s dense layers, or of its indexed layers with their own cache, comma-separated.
fn layerList(w: *std.Io.Writer, s: Shape, which: enum { dense, owner }) !void {
    var first = true;
    for (s.full, 0..) |f, i| if (if (which == .dense) isDense(s, i) else f and source(s, i) == null) {
        try w.print("{s}{d}", .{ if (first) "" else ", ", i });
        first = false;
    };
}

/// config.json for `s`, the released one's keys and quantization block.
pub fn configText(a: std.mem.Allocator, s: Shape) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.print("{{\"model_type\": \"{s}\", \"hidden_size\": {d}, \"num_hidden_layers\": {d}, ", .{ if (s.v11) "kolibri1_1" else "kolibri1", s.hidden, s.full.len });
    try w.print("\"num_attention_heads\": {d}, \"num_key_value_heads\": {d}, \"head_dim\": {d}, ", .{ s.heads, s.kv_heads, s.head_dim });
    try w.print("\"rms_norm_eps\": 1e-06, \"vocab_size\": {d}, \"rope_theta\": 10000.0, \"num_experts\": {d}, ", .{ s.vocab, s.experts });
    try w.print("\"num_experts_per_tok\": {d}, \"moe_intermediate_size\": {d}, ", .{ s.top_k, s.width });
    try w.print("\"shared_expert_intermediate_size\": {d}, \"norm_topk_prob\": false, ", .{s.width});
    try w.print("\"sliding_window\": {d}, \"eos_token_id\": {d}, \"layer_types\": [", .{ s.window, s.eos });
    const full_kind = if (s.v11) "indexed_attention" else "full_attention";
    for (s.full, 0..) |f, i| try w.print("{s}\"{s}\"", .{ if (i == 0) "" else ", ", if (f) full_kind else "sliding_attention" });
    try w.writeAll("]");
    if (s.v11) { // the released 1.1's index fields; index_layers: the indexed layers that keep their own cache
        try w.print(", \"mlp_only_intermediate_size\": {d}, \"mlp_only_layers\": [", .{s.dense_width});
        try layerList(w, s, .dense);
        try w.writeAll("], \"kv_source_layers\": [");
        for (0..s.full.len) |i| try w.print("{s}{d}", .{ if (i == 0) "" else ", ", source(s, i) orelse i });
        try w.writeAll("], \"index_layers\": [");
        try layerList(w, s, .owner);
        try w.print("], \"index_topk\": 2048, \"index_pool_size\": 16384, \"index_compression\": 16, \"index_num_heads\": {d}, ", .{s.heads / s.kv_heads});
        try w.writeAll("\"index_num_local_tokens\": 128, \"index_num_sink_tokens\": 8, \"kv_cache_qat\": true");
    }
    try w.writeAll(", \"quantization_config\":{\"quant_method\": \"fp8\", \"activation_scheme\": \"dynamic\", ");
    try w.writeAll("\"weight_block_size\": [128, 128]}}\n");
    return out.toOwnedSlice();
}

/// Every tensor names.zig maps, seeded: embed, then each layer, then the final norm and the head.
pub fn entries(a: std.mem.Allocator, s: Shape) ![]const fixture.Entry {
    var g: Gen = .{ .a = a, .rng = .init(s.seed) };
    const d = s.hidden;
    const qd = s.heads * s.head_dim;
    const kvd = s.kv_heads * s.head_dim;
    try g.bf16("model.embed_tokens.weight", &.{ s.vocab, d }, 0, 1);
    for (0..s.full.len) |i| {
        const p = try std.fmt.allocPrint(a, "model.layers.{d}.", .{i});
        for ([_][]const u8{ "input_layernorm", "post_attn_norm", "post_attention_layernorm", "post_ffn_norm" }) |n|
            try g.bf16(try std.fmt.allocPrint(a, "{s}{s}.weight", .{ p, n }), &.{d}, 1, 0.1);
        const own = source(s, i) == null; // a reader has no k, v or k_norm
        try g.bf16(try std.fmt.allocPrint(a, "{s}self_attn.q_norm.weight", .{p}), &.{s.head_dim}, 1, 0.1);
        if (own) try g.bf16(try std.fmt.allocPrint(a, "{s}self_attn.k_norm.weight", .{p}), &.{s.head_dim}, 1, 0.1);
        for ([_]struct { []const u8, usize, usize, bool }{ .{ "q", qd, d, true }, .{ "k", kvd, d, own }, .{ "v", kvd, d, own }, .{ "o", d, qd, true } }) |x| if (x[3]) {
            const pre = try std.fmt.allocPrint(a, "{s}self_attn.{s}_proj", .{ p, x[0] });
            if (s.v11) { // 1.1: bf16 rows, no scales
                try g.bf16(try std.fmt.allocPrint(a, "{s}.weight", .{pre}), &.{ x[1], x[2] }, 0, 1 / @sqrt(@as(f32, @floatFromInt(x[2]))));
            } else try g.fp8Proj(pre, x[1], x[2]);
        };
        if (isDense(s, i)) {
            for ([_][]const u8{ "gate", "up" }) |n| try g.fp8Proj(try std.fmt.allocPrint(a, "{s}mlp.{s}_proj", .{ p, n }), s.dense_width, d);
            try g.fp8Proj(try std.fmt.allocPrint(a, "{s}mlp.down_proj", .{p}), d, s.dense_width);
            continue;
        }
        const spread: f32 = (if (s.decisive) @as(f32, 0.01) else 1) / @sqrt(@as(f32, @floatFromInt(d)));
        try g.bf16(try std.fmt.allocPrint(a, "{s}mlp.gate.weight", .{p}), &.{ s.experts, d }, 0, spread);
        try g.bf16(try std.fmt.allocPrint(a, "{s}moe.router.expert_bias", .{p}), &.{s.experts}, 0, 0.1);
        if (s.decisive) g.ranks(s.top_k); // experts 0..k-1 take bias k..1, the rest -1, -2, ...: every key gap about 1
        g.tie(d); // experts 0 and 1 tie exactly in every row: the lower-id rule decides
        for (0..s.experts + 1) |j| {
            const e = if (j < s.experts) try std.fmt.allocPrint(a, "{s}mlp.experts.{d}", .{ p, j }) else try std.fmt.allocPrint(a, "{s}mlp.shared_experts", .{p});
            try g.fp8Proj(try std.fmt.allocPrint(a, "{s}.gate_proj", .{e}), s.width, d);
            try g.fp8Proj(try std.fmt.allocPrint(a, "{s}.up_proj", .{e}), s.width, d);
            try g.fp8Proj(try std.fmt.allocPrint(a, "{s}.down_proj", .{e}), d, s.width);
        }
    }
    try g.bf16("model.norm.weight", &.{d}, 1, 0.1);
    if (s.decisive) {
        try g.add("lm_head.weight", "BF16", &.{ s.vocab, d }, g.list.items[0].bytes); // the embedding: a row predicts its own token
    } else try g.bf16("lm_head.weight", &.{ s.vocab, d }, 0, 1 / @sqrt(@as(f32, @floatFromInt(d))));
    return g.list.items;
}

/// `dir`/config.json and `dir`/model.safetensors for `s`; the same seed writes the same bytes on every box.
pub fn write(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, s: Shape) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = try configText(a, s) });
    const all = try entries(a, s);
    if (!s.split) return dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.aligned(a, all) }); // on 16 bytes
    var cut: usize = 0;
    while (!std.mem.eql(u8, all[cut].name, "model.layers.1.mlp.experts.0.up_proj.weight")) cut += 1;
    const names_ = [2][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" };
    try dir.writeFile(io, .{ .sub_path = names_[0], .data = try fixture.aligned(a, all[0..cut]) });
    try dir.writeFile(io, .{ .sub_path = names_[1], .data = try fixture.aligned(a, all[cut..]) });
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("{\"weight_map\": {");
    for (all, 0..) |e, i| try out.writer.print("{s}\"{s}\": \"{s}\"", .{ if (i == 0) "" else ", ", e.name, names_[@intFromBool(i >= cut)] });
    try out.writer.writeAll("}}\n");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = out.written() });
}

/// A tensor `repack` copied: its released name, its name in the one-layer file, its byte count and sha256.
pub const Copied = struct { from: []const u8, to: []const u8, len: usize, sha: [32]u8 };

/// `src`'s layer `layer` and first `vocab` embedding and head rows as a one-layer checkpoint in `out`, every tensor.
pub fn repack(a: std.mem.Allocator, io: std.Io, src: []const u8, label: []const u8, layer: usize, vocab: usize, out: std.Io.Dir) ![]const Copied {
    const c = try @import("config.zig").Config.read(a, io, src);
    if (c.v11 or layer >= c.layers or vocab > c.vocab or c.shared_width != c.moe_width or c.rope_theta != 10000 or c.eps != 1e-6) return error.NotRepackable;
    const pre = try std.fmt.allocPrint(a, "model.layers.{d}.", .{layer});
    const rowed = [_][]const u8{ "model.embed_tokens.", "lm_head." }; // [vocab, hidden]: the first `vocab` rows kept
    var ck = try core.checkpoint.Checkpoint.openModelPrefixes(a, io, src, &.{ pre, rowed[0], rowed[1], "model.norm." });
    defer ck.close();
    var list: std.ArrayList(fixture.Entry) = .empty;
    var copied: std.ArrayList(Copied) = .empty;
    for (ck.files.items) |*f| for (f.names.keys()) |name| {
        const t = f.get(name).?;
        const shape = try a.dupe(usize, t.shape[0..t.rank]);
        var bytes = t.bytes;
        if (std.mem.startsWith(u8, name, rowed[0]) or std.mem.startsWith(u8, name, rowed[1])) {
            shape[0] = vocab;
            bytes = bytes[0 .. bytes.len / t.shape[0] * vocab];
        }
        const to = if (std.mem.startsWith(u8, name, pre)) try std.fmt.allocPrint(a, "model.layers.0.{s}", .{name[pre.len..]}) else name;
        const dtype: []const u8 = switch (t.dtype) {
            .bf16 => "BF16",
            .f32 => "F32",
            .f8_e4m3 => "F8_E4M3",
            else => return error.NotRepackable,
        };
        try list.append(a, .{ .name = to, .dtype = dtype, .shape = shape, .bytes = bytes });
        var h: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
        try copied.append(a, .{ .from = name, .to = to, .len = bytes.len, .sha = h });
    };
    const s: Shape = .{ .full = &.{c.full[layer]}, .experts = c.experts, .top_k = c.top_k, .vocab = vocab, .hidden = c.hidden, .heads = c.heads, .kv_heads = c.kv_heads, .head_dim = c.head_dim, .width = c.moe_width, .window = c.window, .eos = @intCast(vocab - 1) };
    const text = try configText(a, s);
    try out.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"repacked_from\": \"{s}\", {s}", .{ label, text[1..] }) });
    try out.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.aligned(a, list.items) });
    return copied.items;
}

const testing = std.testing;

test "Kolibri fixture: its config parses with the released geometry, every tensor maps, none is left over" {
    const config = @import("config.zig");
    const names = @import("names.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const small: Shape = .{ .full = &.{ false, true }, .experts = 3, .top_k = 2, .vocab = 64, .hidden = 256, .heads = 4, .kv_heads = 1, .width = 128, .eos = 63 };
    try write(testing.allocator, testing.io, tmp.dir, small);
    var why: config.Why = .{};
    const text = try configText(testing.allocator, parity);
    defer testing.allocator.free(text);
    const c = try config.parse(testing.allocator, text, &why);
    try config.checkShapes(c, &why);
    try testing.expectEqual(@as(usize, 7168), c.qkvDim());
    try testing.expect(!c.full[1] and c.full[2] and c.window == 513 and c.top_k == 6);
    const cwd = try std.process.currentPathAlloc(testing.io, testing.allocator);
    defer testing.allocator.free(cwd);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer testing.allocator.free(path);
    const sc = try config.Config.read(testing.allocator, testing.io, path);
    var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, testing.io, path);
    defer ck.close();
    var m = try names.map(testing.allocator, &ck, sc);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 4), m.layers[1].experts.len);
}

test "Kolibri fixture: the same seed gives the same bytes, another seed others" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s: Shape = .{ .full = &.{false}, .experts = 2, .top_k = 1, .vocab = 8, .hidden = 128, .heads = 4, .kv_heads = 1, .width = 128 };
    var other = s;
    other.seed += 1;
    const one = try fixture.image(a, try entries(a, s));
    try testing.expectEqualSlices(u8, one, try fixture.image(a, try entries(a, s)));
    try testing.expect(!std.mem.eql(u8, one, try fixture.image(a, try entries(a, other))));
}

test "Kolibri fixture: the split checkpoint puts layer 1's expert 0 gate and up in different shards" {
    const config = @import("config.zig");
    const names = @import("names.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(testing.allocator, testing.io, tmp.dir, split);
    const cwd = try std.process.currentPathAlloc(testing.io, testing.allocator);
    defer testing.allocator.free(cwd);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer testing.allocator.free(path);
    const c = try config.Config.read(testing.allocator, testing.io, path);
    var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, testing.io, path);
    defer ck.close();
    try testing.expectEqual(@as(usize, 2), ck.files.items.len);
    var m = try names.map(testing.allocator, &ck, c);
    defer m.deinit();
    const e = m.layers[1].experts[0];
    const in = struct {
        fn file(k: *const core.checkpoint.Checkpoint, t: core.checkpoint.Tensor) usize {
            for (k.files.items, 0..) |f, i| if (@intFromPtr(t.bytes.ptr) >= @intFromPtr(f.map.memory.ptr) and
                @intFromPtr(t.bytes.ptr) < @intFromPtr(f.map.memory.ptr) + f.map.memory.len) return i;
            return k.files.items.len;
        }
    };
    try testing.expect(in.file(&ck, e.gate.w) != in.file(&ck, e.up.w));
    try testing.expectEqual(in.file(&ck, m.layers[0].experts[0].gate.w), in.file(&ck, m.layers[0].experts[0].down.w));
}

test "Kolibri fixture: a dump's routes and logits are refused at the first unwritten, invalid or non-finite row" {
    // two layers x two rows of top-2 + shared (id 4): every refusal names its row
    var r = [_]u32{ 0, 1, 4, 2, 3, 4, 1, 0, 4, 3, 2, 4 };
    try testing.expect(badRoute(&r, 2, 2, 4, &.{}) == null);
    var dense = r; // layer 0 dense: its rows hold the poison, and a written one is refused
    @memset(dense[0..6], poison);
    try testing.expect(badRoute(&dense, 2, 2, 4, &.{ true, false }) == null);
    try testing.expectEqual(@as(usize, 0), badRoute(&r, 2, 2, 4, &.{ true, false }).?.layer);
    for ([_]struct { at: usize, v: u32, layer: usize, row: usize }{
        .{ .at = 4, .v = poison, .layer = 0, .row = 1 }, // unwritten
        .{ .at = 7, .v = 1, .layer = 1, .row = 0 }, // a repeat
        .{ .at = 9, .v = 4, .layer = 1, .row = 1 }, // the shared id in a routed slot
        .{ .at = 11, .v = 3, .layer = 1, .row = 1 }, // no shared slot last
    }) |x| {
        var bad = r;
        bad[x.at] = x.v;
        const got = badRoute(&bad, 2, 2, 4, &.{}).?;
        try testing.expectEqual(x.layer, got.layer);
        try testing.expectEqual(x.row, got.row);
    }
    var lg = [_]f32{ 1, 3, 3, 0, 2, 1 };
    var t: [2]u32 = undefined;
    try testing.expect(argmaxRows(&lg, 3, &t) == null);
    try testing.expectEqual([2]u32{ 1, 1 }, t); // equal logits: the lower id
    lg[4] = std.math.nan(f32);
    try testing.expectEqual(@as(?usize, 1), argmaxRows(&lg, 3, &t));
}

test "Kolibri fixture: a repack keeps one layer's bytes and the first embedding and head rows, renamed to layer 0" {
    const config = @import("config.zig");
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src = testing.tmpDir(.{});
    defer src.cleanup();
    var dst = testing.tmpDir(.{});
    defer dst.cleanup();
    const small: Shape = .{ .full = &.{ false, true }, .experts = 3, .top_k = 2, .vocab = 64, .hidden = 256, .heads = 4, .kv_heads = 1, .width = 128, .eos = 63 };
    try write(testing.allocator, testing.io, src.dir, small);
    const cwd = try std.process.currentPathAlloc(testing.io, a);
    const sp = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, src.sub_path });
    const dp = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, dst.sub_path });
    const got = try repack(a, testing.io, sp, "test", 1, 16, dst.dir);
    const c = try config.Config.read(a, testing.io, dp);
    try testing.expect(c.layers == 1 and c.full[0] and c.vocab == 16 and c.experts == 3);
    var in = try core.checkpoint.Checkpoint.openModel(a, testing.io, sp);
    defer in.close();
    var ck = try core.checkpoint.Checkpoint.openModel(a, testing.io, dp);
    defer ck.close();
    try testing.expectEqual(got.len, ck.files.items[0].names.count());
    var layer: usize = 0;
    for (got) |g| {
        const old = (try in.get(g.from)).bytes;
        const rows = std.mem.eql(u8, g.from, "model.embed_tokens.weight") or std.mem.eql(u8, g.from, "lm_head.weight");
        try testing.expectEqualSlices(u8, if (rows) old[0 .. 16 * 256 * 2] else old, (try ck.get(g.to)).bytes);
        if (std.mem.startsWith(u8, g.from, "model.layers.1.")) layer += 1 else try testing.expect(!std.mem.startsWith(u8, g.from, "model.layers."));
    }
    // every layer-1 tensor, plus the embedding, the final norm and the head
    try testing.expectEqual(got.len - 3, layer);
}

test "Kolibri fixture: a 1.1 checkpoint parses as kolibri1_1 and maps whole: a dense layer, bf16 attention, a reader" {
    const config = @import("config.zig");
    const names = @import("names.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var small = v11;
    small.experts = 3;
    small.top_k = 2;
    small.vocab = 64;
    small.hidden = 256;
    small.heads = 4;
    small.kv_heads = 1;
    small.width = 128;
    small.dense_width = 128;
    small.eos = 63;
    try write(testing.allocator, testing.io, tmp.dir, small);
    const cwd = try std.process.currentPathAlloc(testing.io, testing.allocator);
    defer testing.allocator.free(cwd);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer testing.allocator.free(path);
    const c = try config.Config.read(testing.allocator, testing.io, path);
    try testing.expect(c.v11 and c.dense[0] and !c.dense[1] and c.kv_from[3].? == 1 and c.full[2] and c.max_context == 262144);
    var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, testing.io, path);
    defer ck.close();
    var m = try names.map(testing.allocator, &ck, c);
    defer m.deinit();
    try testing.expect(m.layers[0].router == null and m.layers[3].k == null and m.layers[1].q.s == null);
}

test {
    _ = sel;
}
