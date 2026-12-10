//! HF EXL3 (mul1 routed experts + BF16 core) single-Mac loader streaming shards via F_NOCACHE pread.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const gpu = @import("gpu.zig");
const wt = @import("weights.zig");
const sr = @import("shard_reader.zig");
const quant = @import("weights_exl3_quant.zig");
const pack = ex.pack;

pub const TensorLoc = sr.TensorLoc;
pub const ShardReader = sr.ShardReader;
pub const CoreQuant = quant.CoreQuant;
pub const dense_int4_tile = quant.dense_int4_tile;
pub const dense_fp8_tile = quant.dense_fp8_tile;
pub const putFromReader = quant.putFromReader;
pub const putQuantRows = quant.putQuantRows;

const align64 = quant.align64;
const coreQuantMode = quant.coreQuantMode;
const putBf16Rows = quant.putBf16Rows;
const quantizeFp8Block = quant.quantizeFp8Block;

/// Per-layer resident EXL3 routed experts: three contiguous Metal buffers (gate, up, down) and their descriptor tables.
pub const Exl3Experts = struct {
    /// 0 = gate_proj, 1 = up_proj, 2 = down_proj (~1.50 GiB each for 256 x 4bpw experts).
    bufs: [3]mtl.Buffer,
    /// Three shared buffers of `count` exl3.ExpertDescriptor structs.
    descs: [3]mtl.Buffer,
    count: u32,
    hidden: u32,
    inter: u32,
    fast_m5: bool = false,

    pub fn gate(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[0] }, .count = self.count, .k = self.hidden, .n = self.inter };
    }
    pub fn up(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[1] }, .count = self.count, .k = self.hidden, .n = self.inter };
    }
    pub fn down(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[2] }, .count = self.count, .k = self.inter, .n = self.hidden };
    }
    pub fn bytes(self: *const Exl3Experts) u64 {
        var total: u64 = 0;
        for (self.bufs) |b| total += b.length();
        for (self.descs) |b| total += b.length();
        return total;
    }
    pub fn useResources(self: *const Exl3Experts, e: mtl.ComputeEncoder) void {
        for (self.bufs) |b| e.useResource(b, mtl.ResourceUsage.read);
    }
    pub fn deinit(self: *Exl3Experts) void {
        for (self.bufs) |b| b.deinit();
        for (self.descs) |b| b.deinit();
    }
};

pub const LayerLoaded = struct {
    w: wt.Layer,
    experts: ?Exl3Experts = null,
};

pub const VocabLoaded = struct {
    embed_bf16: mtl.Buffer,
    k: gpu.Packed,
    groups: [1]gpu.Groups,
    norm: u64,
    part: [2]u32,
};

/// Whether `{dir}/config.json` declares `quantization_config.quant_method == "exl3"`.
pub fn isExl3Checkpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fmt.allocPrint(gpa, "{s}/config.json", .{dir}) catch return false;
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch return false;
    defer gpa.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const qc = parsed.value.object.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    const qm = qc.object.get("quant_method") orelse return false;
    return qm == .string and std.mem.eql(u8, qm.string, "exl3");
}

fn getLayerTensor(ck: *const ShardReader, buf: *[256]u8, n: u32, suffix: []const u8) !TensorLoc {
    const name = try std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ n, suffix });
    return ck.get(name);
}

fn plain(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8) !u64 {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putFromReader(p, ck, loc);
}

fn loadBf16Linear(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8, out: usize, in: usize, y_col: u32) !pack.Rows {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putBf16Rows(p, ck, loc, out, in, y_col);
}

fn loadCoreLinear(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8, out: usize, in: usize, y_col: u32, mode: CoreQuant) !pack.Rows {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putQuantRows(p, ck, loc, out, in, y_col, mode);
}

fn loadExl3Projection(device: mtl.Device, ck: *ShardReader, n: u32, experts: u32, proj: []const u8, k: usize, out_n: usize) !struct { buf: mtl.Buffer, desc: mtl.Buffer, fast_m5: bool } {
    var name_buf: [256]u8 = undefined;
    const kt = k / 16;
    const nt = out_n / 16;

    // Pass 1: O(1) index lookups to compute total contiguous buffer size (zero disk I/O)
    var total_bytes: usize = 0;
    for (0..experts) |e| {
        const t_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.trellis", .{ n, e, proj });
        const trellis = try ck.get(t_name);
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] != kt or trellis.shape[1] != nt) return error.UnexpectedTensor;
        total_bytes = align64(total_bytes) + trellis.len;

        const su_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.suh", .{ n, e, proj });
        const suh = try ck.get(su_name);
        total_bytes = align64(total_bytes) + suh.len;

        const sv_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.svh", .{ n, e, proj });
        const svh = try ck.get(sv_name);
        total_bytes = align64(total_bytes) + svh.len;
    }

    const buf = try device.buffer(@max(total_bytes, 64), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const desc_buf = try device.buffer(@as(usize, experts) * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer desc_buf.deinit();

    const dst = buf.contents();
    const descs = desc_buf.slice(exl3.ExpertDescriptor, experts);

    // Pass 2: pread directly from F_NOCACHE shard fd straight into Metal buffer
    var off: usize = 0;
    var fast_m5 = true;
    for (0..experts) |e| {
        const t_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.trellis", .{ n, e, proj });
        const trellis = try ck.get(t_name);
        const words_per_tile = trellis.shape[2];
        if (words_per_tile % 8 != 0) return error.UnsupportedExl3Width;
        const halves: u8 = @intCast(words_per_tile / 8);

        off = align64(off);
        const t_off = off;
        try ck.readInto(trellis, dst[off..][0..trellis.len]);
        off += trellis.len;

        const su_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.suh", .{ n, e, proj });
        const suh = try ck.get(su_name);
        const su_packed = suh.len != k * 2;
        off = align64(off);
        const su_off = off;
        try ck.readInto(suh, dst[off..][0..suh.len]);
        off += suh.len;

        const sv_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.svh", .{ n, e, proj });
        const svh = try ck.get(sv_name);
        const sv_packed = svh.len != out_n * 2;
        off = align64(off);
        const sv_off = off;
        try ck.readInto(svh, dst[off..][0..svh.len]);
        off += svh.len;

        const codebook: exl3.format.Codebook = blk: {
            const mul1_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.mul1", .{ n, e, proj });
            if (ck.has(mul1_name)) break :blk .mul1;
            const mcg_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.mcg", .{ n, e, proj });
            if (ck.has(mcg_name)) break :blk .mcg;
            break :blk .inst3;
        };

        descs[e] = try exl3.descriptor(.{
            .trellis = .{ .buffer = buf, .offset = t_off },
            .suh = .{ .buffer = buf, .offset = su_off },
            .svh = .{ .buffer = buf, .offset = sv_off },
            .k = k,
            .n = out_n,
            .width = .{ .halves = halves },
            .codebook = codebook,
            .suh_format = if (su_packed) .packed_signs else .f16,
            .svh_format = if (sv_packed) .packed_signs else .f16,
        });
        if (halves != 8 or codebook != .mul1 or (descs[e].trellis & 3) != 0) fast_m5 = false;
    }
    return .{ .buf = buf, .desc = desc_buf, .fast_m5 = fast_m5 };
}

/// Load backbone layer `n` from an HF EXL3 GLM-5.3 checkpoint for single-Mac (`c.ranks == 1`).
pub fn loadLayer(device: mtl.Device, ck: *ShardReader, c: *const cfg.Config, n: u32, p: *pack.Pack) !LayerLoaded {
    if (c.ranks != 1) return error.BadSplit;
    const full = c.full.isSet(n);
    const nh = c.heads;
    const qh = c.qHead();
    const hid = c.hidden;

    var l: wt.Layer = .{
        .number = n,
        .full = full,
        .in_norm = try plain(ck, p, n, "input_layernorm.weight"),
        .post_norm = try plain(ck, p, n, "post_attention_layernorm.weight"),
        .attn = undefined,
        .mlp = undefined,
    };

    const mode = try coreQuantMode();
    const x_lo: u32 = @intCast(p.dense_jobs.items.len);
    _ = try loadCoreLinear(ck, p, n, "self_attn.q_a_proj.weight", c.q_lora, hid, 0, mode);
    _ = try loadCoreLinear(ck, p, n, "self_attn.kv_a_proj_with_mqa.weight", c.kv_lora + c.rope, hid, wt.kv_col, mode);
    if (full) {
        _ = try loadCoreLinear(ck, p, n, "self_attn.indexer.wk.weight", c.i_dim, hid, wt.wk_col, mode);
        _ = try loadBf16Linear(ck, p, n, "self_attn.indexer.weights_proj.weight", c.i_heads, hid, wt.wp_col);
    }

    const q_b = try loadCoreLinear(ck, p, n, "self_attn.q_b_proj.weight", nh * qh, c.q_lora, 0, mode);
    const wq_b: ?pack.Rows = if (full) try loadCoreLinear(ck, p, n, "self_attn.indexer.wq_b.weight", c.i_heads * c.i_dim, c.q_lora, 0, mode) else null;

    var buf: [256]u8 = undefined;
    const kvb_t = try getLayerTensor(ck, &buf, n, "self_attn.kv_b_proj.weight");
    const kvb_rows = @as(usize, nh) * (c.nope + c.v_dim);
    if (!kvb_t.is(.bf16, &.{ kvb_rows, c.kv_lora })) return error.UnexpectedTensor;
    var kvb_w: u64 = 0;
    var kvb_s: u64 = 0;
    var kvb_bf16 = true;
    var uv_fmt: u32 = @backingInt(ex.dense.Format.bf16);
    if (mode == .bf16) {
        kvb_w = try putFromReader(p, ck, kvb_t);
    } else {
        const raw = try p.gpa.alignedAlloc(u8, .@"16", kvb_t.len);
        defer p.gpa.free(raw);
        try ck.readInto(kvb_t, raw);
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        const w_bytes = kvb_rows * c.kv_lora;
        const s_bytes = ((kvb_rows + 127) / 128) * ((c.kv_lora + 127) / 128) * 4;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w = p.bytes.items[w_off..][0..w_bytes];
        const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
        quantizeFp8Block(src, dst_w, dst_s, kvb_rows, c.kv_lora);
        kvb_w = w_off;
        kvb_s = s_off;
        kvb_bf16 = false;
        uv_fmt = @backingInt(ex.dense.Format.fp8_block);
    }
    const uv_lo: u32 = @intCast(p.dense_jobs.items.len);
    for (0..nh) |h| {
        try p.dense_jobs.append(p.gpa, .{
            .format = uv_fmt,
            .out0 = @intCast(448 * h + c.nope),
            .outs = c.v_dim,
            .in0 = 0,
            .ins = c.kv_lora,
            .out_total = @intCast(kvb_rows),
            .in_total = c.kv_lora,
            .x_col = @intCast(h * c.kv_lora),
            .y_col = @intCast(h * c.v_dim),
            .w = kvb_w,
            .s = kvb_s,
        });
    }
    const uv_hi: u32 = @intCast(p.dense_jobs.items.len);

    const o_proj = try loadCoreLinear(ck, p, n, "self_attn.o_proj.weight", hid, nh * c.v_dim, 0, mode);

    l.attn = .{
        .x_jobs = .{ .lo = x_lo, .hi = x_lo + @as(u32, if (full) 4 else 2) },
        .q_b = .{ .rows = q_b },
        .wq_b = wq_b,
        .kvb_w = kvb_w,
        .kvb_s = kvb_s,
        .kvb_bf16 = kvb_bf16,
        .uv_jobs = .{ .lo = uv_lo, .hi = uv_hi },
        .o = .{ .rows = o_proj },
        .q_norm = try plain(ck, p, n, "self_attn.q_a_layernorm.weight"),
        .kv_norm = try plain(ck, p, n, "self_attn.kv_a_layernorm.weight"),
        .k_norm = if (full) try plain(ck, p, n, "self_attn.indexer.k_norm.weight") else 0,
        .k_bias = if (full) try plain(ck, p, n, "self_attn.indexer.k_norm.bias") else 0,
    };

    var loaded_experts: ?Exl3Experts = null;
    if (!c.isMoe(n)) {
        const gate = try loadCoreLinear(ck, p, n, "mlp.gate_proj.weight", c.dense_inter, hid, 0, mode);
        const up = try loadCoreLinear(ck, p, n, "mlp.up_proj.weight", c.dense_inter, hid, 0, mode);
        const down = try loadCoreLinear(ck, p, n, "mlp.down_proj.weight", hid, c.dense_inter, 0, mode);
        l.mlp = .{ .dense = .{
            .gate = .{ .rows = gate },
            .up = .{ .rows = up },
            .down = .{ .rows = down },
        } };
    } else {
        const router = try loadBf16Linear(ck, p, n, "mlp.gate.weight", c.experts, hid, 0);
        const bias = try plain(ck, p, n, "mlp.gate.e_score_correction_bias");
        const sg = try loadCoreLinear(ck, p, n, "mlp.shared_experts.gate_proj.weight", c.moe_inter, hid, 0, mode);
        const su = try loadCoreLinear(ck, p, n, "mlp.shared_experts.up_proj.weight", c.moe_inter, hid, 0, mode);
        const sd = try loadCoreLinear(ck, p, n, "mlp.shared_experts.down_proj.weight", hid, c.moe_inter, 0, mode);
        l.mlp = .{ .exl3_moe = .{
            .router = router,
            .bias = bias,
            .shared_gate = sg,
            .shared_up = su,
            .shared_down = sd,
        } };

        const g_ex = try loadExl3Projection(device, ck, n, c.experts, "gate_proj", hid, c.moe_inter);
        errdefer {
            g_ex.buf.deinit();
            g_ex.desc.deinit();
        }
        const u_ex = try loadExl3Projection(device, ck, n, c.experts, "up_proj", hid, c.moe_inter);
        errdefer {
            u_ex.buf.deinit();
            u_ex.desc.deinit();
        }
        const d_ex = try loadExl3Projection(device, ck, n, c.experts, "down_proj", c.moe_inter, hid);
        errdefer {
            d_ex.buf.deinit();
            d_ex.desc.deinit();
        }
        loaded_experts = .{
            .bufs = .{ g_ex.buf, u_ex.buf, d_ex.buf },
            .descs = .{ g_ex.desc, u_ex.desc, d_ex.desc },
            .count = c.experts,
            .hidden = hid,
            .inter = c.moe_inter,
            .fast_m5 = g_ex.fast_m5 and u_ex.fast_m5 and d_ex.fast_m5,
        };
    }

    return .{ .w = l, .experts = loaded_experts };
}

/// Load BF16 embed_tokens, final norm, and lm_head from an HF EXL3 GLM-5.3 checkpoint.
pub fn loadVocab(gpa: std.mem.Allocator, device: mtl.Device, ck: *ShardReader, c: *const cfg.Config) !VocabLoaded {
    const emb_t = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, c.hidden });
    const embed_bf16 = try device.buffer(emb_t.len, mtl.ResourceOptions.shared);
    errdefer embed_bf16.deinit();
    try ck.readInto(emb_t, embed_bf16.contents()[0..emb_t.len]);

    var p = pack.Pack.init(gpa);
    defer p.deinit();
    const norm_t = try ck.expect("model.norm.weight", .bf16, &.{c.hidden});
    const norm = try putFromReader(&p, ck, norm_t);
    const head_t = try ck.expect("lm_head.weight", .bf16, &.{ c.vocab, c.hidden });
    const head_mode: CoreQuant = if (try coreQuantMode() == .bf16) .bf16 else .fp8;
    const head = try putQuantRows(&p, ck, head_t, c.vocab, c.hidden, 0, head_mode);

    var groups: [1]gpu.Groups = undefined;
    const k = try gpu.Packed.init(gpa, device, &p, &.{.{ .lo = head.job, .hi = head.job + 1 }}, &groups);
    return .{
        .embed_bf16 = embed_bf16,
        .k = k,
        .groups = groups,
        .norm = norm,
        .part = .{ 0, c.vocab },
    };
}
