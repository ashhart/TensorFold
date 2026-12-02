//! GLM-5.3 (`glm_moe_dsa`) TFQ5 weight loader: native FP8/BF16 non-MoE safetensors + zero-copy `moe_L{ll}.tffp5`.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const tf5s = @import("../../core/tfq5_metal_store.zig");
const cfg = @import("config.zig");
const wt = @import("weights.zig");
const st = ex.safetensors;
const dense = ex.dense;
const pack = ex.pack;

pub const loadTables = tf5s.loadTables;

/// Returns true when `dir` holds `pw_v5_tables.bin` and a TFQ5 MoE shard (`moe_L03.tffp5` or `moe_L00.tffp5`).
pub fn isTfq5(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (!tf5s.hasTables(gpa, io, dir)) return false;
    return tf5s.hasMoeLayer(gpa, io, dir, 3) or tf5s.hasMoeLayer(gpa, io, dir, 0);
}

/// Multi-shard HF safetensors reader opening only shards carrying non-routed-expert weights.
pub const HfStore = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(st.File) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !HfStore {
        var s: HfStore = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer s.deinit(io);
        const a = s.arena.allocator();

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20))) |text| {
            const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
            const wm = (parsed.value.object.get("weight_map") orelse return error.BadSafetensors).object;
            var file_idx: std.StringHashMapUnmanaged(usize) = .empty;
            var it = wm.iterator();
            while (it.next()) |ent| {
                const k = ent.key_ptr.*;
                if (std.mem.indexOf(u8, k, ".mlp.experts.") != null) continue;
                if (ent.value_ptr.* != .string) return error.BadSafetensors;
                const fname = ent.value_ptr.string;
                const fi = file_idx.get(fname) orelse blk: {
                    const fpath = try std.fs.path.join(a, &.{ dir, fname });
                    const f = try st.File.open(gpa, io, fpath);
                    const id = s.files.items.len;
                    try s.files.append(gpa, f);
                    try file_idx.put(a, fname, id);
                    break :blk id;
                };
                try s.by_name.put(a, k, fi);
            }
            return s;
        } else |_| {}

        const single = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
        const f = try st.File.open(gpa, io, single);
        try s.files.append(gpa, f);
        for (s.files.items[0].names.keys()) |k| {
            if (std.mem.indexOf(u8, k, ".mlp.experts.") != null) continue;
            try s.by_name.put(a, k, 0);
        }
        return s;
    }

    pub fn deinit(s: *HfStore, io: std.Io) void {
        for (s.files.items) |*f| f.closeCopied(io);
        s.files.deinit(s.gpa);
        s.arena.deinit();
        s.* = undefined;
    }

    pub fn get(s: *const HfStore, name: []const u8) ?st.Tensor {
        const fi = s.by_name.get(name) orelse return null;
        return s.files.items[fi].get(name);
    }

    /// Reads an HF matrix (`{name}.weight` + optional `{name}.weight_scale_inv`) as an `exlr8_dense.Matrix`.
    pub fn matrix(s: *const HfStore, name: []const u8) !dense.Matrix {
        var wb: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{name});
        const w = s.get(wn) orelse return error.MissingGlmTensor;
        if (w.rank != 2) return error.BadExlr8Shape;
        const out_r = w.shape[0];
        const in_c = w.shape[1];
        switch (w.dtype) {
            .f8_e4m3 => {
                const sn = try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{name});
                const sc = s.get(sn) orelse return error.MissingGlmTensor;
                const want_r = try std.math.divCeil(usize, out_r, 128);
                const want_c = try std.math.divCeil(usize, in_c, 128);
                if (!sc.is(.f32, &.{ want_r, want_c })) return error.BadExlr8Shape;
                var w_u8 = w;
                w_u8.dtype = .u8;
                return .{
                    .record = .{ .format = .fp8_block, .out = out_r, .in = in_c, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 },
                    .data = .{ w_u8, sc, undefined },
                    .checksum = null,
                };
            },
            .bf16 => return .{
                .record = .{ .format = .bf16, .out = out_r, .in = in_c, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 },
                .data = .{ w, undefined, undefined },
                .checksum = null,
            },
            .f32 => return .{
                .record = .{ .format = .fp32, .out = out_r, .in = in_c, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 },
                .data = .{ w, undefined, undefined },
                .checksum = null,
            },
            else => return error.BadExlr8Shape,
        }
    }
};

fn plain(p: *pack.Pack, s: *const HfStore, name: []const u8) !u64 {
    const t = s.get(name) orelse return error.MissingGlmTensor;
    return p.vector(t.bytes);
}

fn layerName(buf: *[256]u8, n: u32, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ n, tail });
}

/// Loads layer `n`'s non-MoE weights from `store` into `p` (sliced for `c.rank`), plus zero-copy TFQ5 MoE if MoE.
pub fn loadLayer(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    dir: []const u8,
    store: *const HfStore,
    tables_buf: mtl.Buffer,
    c: *const cfg.Config,
    n: u32,
    p: *pack.Pack,
) !struct { w: wt.Layer, tfq5: ?tf5s.OwnedMoeLayer } {
    var b: [256]u8 = undefined;
    const full = c.full.isSet(n);
    const h0 = c.head0();
    const nh = c.localHeads();
    const qh = c.qHead();
    var l: wt.Layer = .{
        .number = n,
        .full = full,
        .in_norm = try plain(p, store, try layerName(&b, n, "input_layernorm.weight")),
        .post_norm = try plain(p, store, try layerName(&b, n, "post_attention_layernorm.weight")),
        .attn = undefined,
        .mlp = undefined,
    };

    const x_lo: u32 = @intCast(p.dense_jobs.items.len);
    const cols = [_]struct { name: []const u8, col: u32 }{
        .{ .name = "self_attn.q_a_proj", .col = 0 },
        .{ .name = "self_attn.kv_a_proj_with_mqa", .col = wt.kv_col },
        .{ .name = "self_attn.indexer.wk", .col = wt.wk_col },
        .{ .name = "self_attn.indexer.weights_proj", .col = wt.wp_col },
    };
    for (cols[0..if (full) 4 else 2]) |m| {
        const mat = try store.matrix(try layerName(&b, n, m.name));
        const r = (try p.linear(mat, .{ 0, mat.record.out }, .{ 0, mat.record.in })).rows;
        p.dense_jobs.items[r.job].y_col = m.col;
    }

    const q_b = try store.matrix(try layerName(&b, n, "self_attn.q_b_proj"));
    const kvb = try store.matrix(try layerName(&b, n, "self_attn.kv_b_proj"));
    const kv_rows = (try p.linear(kvb, .{ 448 * h0, 448 * (h0 + nh) }, .{ 0, c.kv_lora })).rows;
    const kvj = p.dense_jobs.items[kv_rows.job];
    _ = p.dense_jobs.pop();
    const uv_lo: u32 = @intCast(p.dense_jobs.items.len);
    for (0..nh) |h| {
        var j = kvj;
        j.out0 = @intCast(448 * h + c.nope);
        j.outs = c.v_dim;
        j.x_col = @intCast(h * c.kv_lora);
        j.y_col = @intCast(h * c.v_dim);
        try p.dense_jobs.append(p.gpa, j);
    }
    const uv_hi: u32 = @intCast(p.dense_jobs.items.len);

    l.attn = .{
        .x_jobs = .{ .lo = x_lo, .hi = x_lo + @as(u32, if (full) 4 else 2) },
        .q_b = try p.linear(q_b, .{ qh * h0, qh * (h0 + nh) }, .{ 0, c.q_lora }),
        .wq_b = if (full) (try p.linear(try store.matrix(try layerName(&b, n, "self_attn.indexer.wq_b")), .{ 0, c.i_heads * c.i_dim }, .{ 0, c.q_lora })).rows else null,
        .kvb_w = kvj.w,
        .kvb_s = kvj.s,
        .uv_jobs = .{ .lo = uv_lo, .hi = uv_hi },
        .o = try p.linear(try store.matrix(try layerName(&b, n, "self_attn.o_proj")), .{ 0, c.hidden }, .{ c.v_dim * h0, c.v_dim * (h0 + nh) }),
        .q_norm = try plain(p, store, try layerName(&b, n, "self_attn.q_a_layernorm.weight")),
        .kv_norm = try plain(p, store, try layerName(&b, n, "self_attn.kv_a_layernorm.weight")),
        .k_norm = if (full) try plain(p, store, try layerName(&b, n, "self_attn.indexer.k_norm.weight")) else 0,
        .k_bias = if (full) try plain(p, store, try layerName(&b, n, "self_attn.indexer.k_norm.bias")) else 0,
    };

    var owned_moe: ?tf5s.OwnedMoeLayer = null;
    errdefer if (owned_moe) |*om| om.deinit();

    if (!c.isMoe(n)) {
        const rows: [2]usize = .{ c.rank * c.localDense(), (c.rank + 1) * c.localDense() };
        l.mlp = .{ .dense = .{
            .gate = try p.linear(try store.matrix(try layerName(&b, n, "mlp.gate_proj")), rows, .{ 0, c.hidden }),
            .up = try p.linear(try store.matrix(try layerName(&b, n, "mlp.up_proj")), rows, .{ 0, c.hidden }),
            .down = try p.linear(try store.matrix(try layerName(&b, n, "mlp.down_proj")), .{ 0, c.hidden }, rows),
        } };
    } else {
        const router = (try p.linear(try store.matrix(try layerName(&b, n, "mlp.gate")), .{ 0, c.experts }, .{ 0, c.hidden })).rows;
        const bias = try plain(p, store, try layerName(&b, n, "mlp.gate.e_score_correction_bias"));
        const sh_lo: usize = c.half0() * 128;
        const sh_hi: usize = sh_lo + c.localHalves() * 128;
        const sh_gate = try p.linear(try store.matrix(try layerName(&b, n, "mlp.shared_experts.gate_proj")), .{ sh_lo, sh_hi }, .{ 0, c.hidden });
        const sh_up = try p.linear(try store.matrix(try layerName(&b, n, "mlp.shared_experts.up_proj")), .{ sh_lo, sh_hi }, .{ 0, c.hidden });
        const sh_down = try p.linear(try store.matrix(try layerName(&b, n, "mlp.shared_experts.down_proj")), .{ 0, c.hidden }, .{ sh_lo, sh_hi });
        const shard_path = tf5s.findMoeShard(gpa, io, dir, n) orelse return error.MissingGlmExperts;
        defer gpa.free(shard_path);
        owned_moe = try tf5s.loadMoeLayerRankZeroCopy(gpa, io, device, shard_path, tables_buf, c.experts, c.hidden, c.moe_inter, c.ranks, c.rank);
        l.mlp = .{ .moe = .{
            .router = router,
            .bias = bias,
            .signs = 0,
            .experts = &.{},
            .sh_gate = sh_gate,
            .sh_up = sh_up,
            .sh_down = sh_down,
        } };
    }

    if (n == c.layers) l.mtp = .{
        .enorm = try plain(p, store, try layerName(&b, n, "enorm.weight")),
        .hnorm = try plain(p, store, try layerName(&b, n, "hnorm.weight")),
        .eh = try p.linear(try store.matrix(try layerName(&b, n, "eh_proj")), .{ 0, c.hidden }, .{ 0, 2 * c.hidden }),
        .head_norm = try plain(p, store, try layerName(&b, n, "shared_head.norm.weight")),
    };

    return .{ .w = l, .tfq5 = owned_moe };
}

/// Packed vocabulary payload from HF safetensors (`embed_tokens`, `model.norm`, and rank-sliced `lm_head`).
pub const VocabPack = struct {
    pack: pack.Pack,
    embed_w: u64,
    norm: u64,
    head_w: u64,
    head_bf16: bool,
    head_job: u32,
    part: [2]u32,
};

pub fn loadVocabPack(gpa: std.mem.Allocator, store: *const HfStore, c: *const cfg.Config) !VocabPack {
    var p = pack.Pack.init(gpa);
    errdefer p.deinit();
    const emb = store.get("model.embed_tokens.weight") orelse return error.MissingGlmTensor;
    if (!emb.is(.bf16, &.{ c.vocab, c.hidden })) return error.UnsupportedGlmEmbedding;
    const norm = store.get("model.norm.weight") orelse return error.MissingGlmTensor;
    const part = c.vocabPart();
    const embed_w = try p.vector(emb.bytes);
    const norm_off = try p.vector(norm.bytes);
    const head_mat = try store.matrix("lm_head");
    const head = try p.linear(head_mat, .{ part[0], part[1] }, .{ 0, c.hidden });
    if (head != .rows) return error.UnsupportedGlmHead;
    const dj = p.dense_jobs.items[head.rows.job];
    return .{ .pack = p, .embed_w = embed_w, .norm = norm_off, .head_w = dj.w, .head_bf16 = (head_mat.record.format == .bf16), .head_job = head.rows.job, .part = part };
}
