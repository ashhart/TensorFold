//! Built-in 5-layer DFly2 speculative drafter (`hy4_dfly2_glue.cu` + `c1` + `c2` + `qmmf` + shared embed/KV).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const names = @import("../fp8_weights.zig");
const partition = @import("partition.zig");
const cuda_weights = @import("weights.zig");
const cuda_mla = @import("mla.zig");
const cuda_mla_c1 = @import("../mla_c1_cuda.zig");
const cuda_mla_c2 = @import("../mla_c2_cuda.zig");
const cuda_head = @import("head.zig");
const cuda_tp = @import("tp.zig");
const cuda_prof = @import("prof.zig");
const draft_config = @import("dfly_config.zig");
const dfly_kernels = @import("dfly_kernels.zig");

const Config = config.Config;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const qmmf = cuda.qmmf;
const Rank = cuda_weights.Rank;
const Share = partition.Share;
const fp8 = core.quant.fp8;

pub const num_layers: usize = draft_config.layers.len;
pub const max_drafts: usize = draft_config.drafts;
pub const max_qw: usize = max_drafts + 1; // up to 6 rows/req: DFly2 [bonus, MASK x 5], DFly2.1 [bonus, MASK x 4]
pub const qw: usize = max_qw;
pub const mask_token_id: u32 = draft_config.mask_token;
pub const target_kv_layers = draft_config.layers;
pub const hidden: usize = 3072;
pub const q_lora: usize = 1024;
pub const kv_lora: usize = 512;
pub const nope: usize = 192;
pub const rope: usize = 64;
pub const v_width: usize = 256;
pub const mla_row: usize = kv_lora + rope; // 576
pub const total_heads: usize = 32;
pub const ffn_width: usize = 9216;
pub const hc_width: usize = 3072;
pub const lc_rank: usize = draft_config.lc_rank;
pub const topk_pad: usize = 2176; // round_up(2048 + 0 + 6, 128)
pub const target_topk: usize = draft_config.target_topk;
pub const max_reqs: usize = 16; // up to 16 concurrent streams drafted in one block pass (96 rows)
pub const rope_theta: f64 = 10_000_000.0;

pub const DflyRows = dfly_kernels.DflyRows;
pub const TopkArgs = dfly_kernels.TopkArgs;
pub const Kernels = dfly_kernels.Kernels;

pub const DraftLayer = struct {
    heads: usize,
    input_norm: u64,
    post_attn_norm: u64,
    qkv_a: qmmf.Weight, // bf16 [1024 + 576, 3072]
    q_a_norm: u64,
    kv_a_norm: u64,
    q_b: qmmf.Weight, // fp8g [heads * 256, 1024]
    uk: u64, // bf16 c2 TILED [heads][512][192]
    uv: u64, // bf16 c2 TILED [heads][256][512]
    gate: qmmf.Weight, // fp8g [heads * 256, 3072]
    o: qmmf.Weight, // fp8g [3072, heads * 256]
    post_norm: u64,
    sinks: u64, // fp32 [heads]
    mlp_gate_up: qmmf.Weight, // fp8g [2 * ffn_local, 3072]
    mlp_down: qmmf.Weight, // fp8g [3072, ffn_local]
    ffn_local: usize,
};

pub const Weights = struct {
    store: cuda_weights.Weights,
    v21: bool = false,
    qw: usize = max_qw, // 6 for DFly2, 5 for DFly2.1
    first: usize = 1, // 1 for DFly2, 0 for DFly2.1 (sample_from_anchor)
    enorm: u64,
    hnorm: u64,
    gate: u64,
    gate1: u64 = 0,
    gate2: u64 = 0,
    eh_proj: qmmf.Weight, // bf16 [3072, 6144], replicated
    final_norm: u64,
    hc_hidden_norm: u64,
    hc_embed_norm: u64,
    hc_gate_up: qmmf.Weight, // bf16 [2 * hc_local, 6144]
    hc_down: qmmf.Weight, // bf16 [3072, hc_local] (DFly2) or [128, hc_local] (DFly2.1)
    hc_local: usize,
    lc_out_proj: ?qmmf.Weight = null, // DFly2.1 bf16 [vocab_local, 128]
    lc_slot_scale: [max_drafts]f32 = @splat(0.0),
    lm_head_fp8: ?qmmf.Weight = null, // optional 1x64 group FP8 E4M3 copy of rank's lm_head (197 MB vs 371 MB)
    freqs: u64, // fp32 [32]
    layers: [num_layers]DraftLayer,

    pub fn enabled() !bool {
        return @import("sys").environment.read(bool, "TF_HY4_DFLY", true);
    }

    pub fn fp8HeadEnabled() !bool {
        return @import("sys").environment.read(bool, "TF_HY4_DFLY_FP8_HEAD", true);
    }

    pub fn fp8LayersEnabled() !bool {
        return @import("sys").environment.read(bool, "TF_HY4_DFLY_FP8_LAYERS", false);
    }

    /// Quantizes BF16 `[n, k]` (`k % 64 == 0`) into 1x64 FP8G for DFly2 drafts; target verify uses BF16 `lm_head`.
    fn packBf16AsFp8g(gpa: std.mem.Allocator, store: *cuda_weights.Weights, bf16_bytes: []const u8, n: usize, k: usize) !qmmf.Weight {
        const npad = cuda.fp8.padded(n);
        const kg = k / cuda.fp8.group;
        const raw = try gpa.alloc(u8, n * k);
        defer gpa.free(raw);
        const scales = try gpa.alloc(f32, npad * kg);
        defer gpa.free(scales);
        @memset(scales, 1.0);
        for (0..n) |r| {
            const t = r / 64;
            const c = r % 64;
            for (0..kg) |g| {
                const base = r * k + g * 64;
                var vals: [64]f32 = undefined;
                var amax: f32 = 0.0;
                for (0..64) |j| {
                    const v = bf16ToF32(bf16_bytes, base + j);
                    vals[j] = v;
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                const sc: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
                const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
                scales[(t * kg + g) * 64 + c] = sc;
                for (0..64) |j| {
                    raw[base + j] = core.exlr8.codec.e4m3FromF32(vals[j] * inv);
                }
            }
        }
        const packed_codes = try gpa.alloc(u8, npad * k);
        defer gpa.free(packed_codes);
        cuda.fp8.packCodes(packed_codes, raw, n, k);
        const codes_ptr = try store.upload(packed_codes);
        const scales_ptr = try store.upload(std.mem.sliceAsBytes(scales));
        return cuda.fp8.weight(codes_ptr, scales_ptr, n, k);
    }

    /// Validates that `parts` is non-empty and homogeneous; returns true when every part is BF16.
    pub fn layerPartsAreBf16(parts: []const cuda_weights.Part) !bool {
        if (parts.len == 0) return error.UnexpectedTensor;
        const tag = std.meta.activeTag(parts[0].p);
        for (parts[1..]) |q| {
            if (std.meta.activeTag(q.p) != tag) return error.UnexpectedTensor;
        }
        return tag == .bf16;
    }

    /// Packs stacked BF16 `parts` sliced to `cols` into host 1x64 FP8G buffers; rejects mixed or OOB parts.
    pub fn packPartsAsFp8gHost(gpa: std.mem.Allocator, parts: []const cuda_weights.Part, cols: Share) !cuda_weights.Packed {
        if (!(try layerPartsAreBf16(parts))) return error.UnexpectedTensor;
        const width = parts[0].p.bf16.dim(1);
        var n: usize = 0;
        for (parts) |q| {
            const src_t = switch (q.p) {
                .bf16 => |t| t,
                else => return error.UnexpectedTensor,
            };
            if (src_t.dim(1) != width) return error.UnexpectedTensor;
            if (q.rows.len == 0 or q.rows.lo + q.rows.len > src_t.dim(0)) return error.SplitOutOfRange;
            n += q.rows.len;
        }
        if (cols.len == 0 or cols.lo + cols.len > width or cols.lo % cuda.fp8.group != 0 or cols.len % cuda.fp8.group != 0) {
            return error.SplitNotOnBlocks;
        }
        const k = cols.len;
        const npad = cuda.fp8.padded(n);
        const kg = k / cuda.fp8.group;
        const raw = try gpa.alloc(u8, n * k);
        defer gpa.free(raw);
        const scales = try gpa.alloc(f32, npad * kg);
        errdefer gpa.free(scales);
        @memset(scales, 1.0);
        var at: usize = 0;
        for (parts) |q| {
            const src_t = q.p.bf16;
            for (0..q.rows.len) |ri| {
                const src_r = q.rows.lo + ri;
                const t = at / 64;
                const c = at % 64;
                for (0..kg) |g| {
                    const src_base = src_r * width + cols.lo + g * 64;
                    const dst_base = at * k + g * 64;
                    var vals: [64]f32 = undefined;
                    var amax: f32 = 0.0;
                    for (0..64) |j| {
                        const v = bf16ToF32(src_t.bytes, src_base + j);
                        vals[j] = v;
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    const sc: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
                    const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
                    scales[(t * kg + g) * 64 + c] = sc;
                    for (0..64) |j| raw[dst_base + j] = core.exlr8.codec.e4m3FromF32(vals[j] * inv);
                }
                at += 1;
            }
        }
        const packed_codes = try gpa.alloc(u8, npad * k);
        errdefer gpa.free(packed_codes);
        cuda.fp8.packCodes(packed_codes, raw, n, k);
        return .{ .mode = .fp8g, .codes = packed_codes, .scales = scales, .n = n, .k = k };
    }

    fn packLayerProj(gpa: std.mem.Allocator, store: *cuda_weights.Weights, parts: []const cuda_weights.Part, cols: Share, fp8_bf16: bool) !qmmf.Weight {
        const all_bf16 = try layerPartsAreBf16(parts);
        if (fp8_bf16 and all_bf16) {
            var p = try packPartsAsFp8gHost(gpa, parts, cols);
            defer p.deinit(gpa);
            return store.weight(p);
        }
        return store.projPin1(parts, cols);
    }

    pub fn present(ck: *core.checkpoint.Checkpoint) bool {
        return ck.has("model.dfly_layers.final_norm.weight") and ck.has("model.dfly_layers.0.input_layernorm.weight");
    }

    fn readProj(ck: *core.checkpoint.Checkpoint, prefix: []const u8, n: usize, k: usize) !names.Proj {
        var wbuf: [192]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix});
        const w = try ck.get(wname);
        return switch (w.dtype) {
            .bf16 => .{ .bf16 = try ck.expect(wname, .bf16, &.{ n, k }) },
            .f8_e4m3 => blk: {
                const h = try fp8.read(ck, prefix, n, k, .bf16, null);
                break :blk .{ .fp8 = .{ .weight = h.weight, .scale_inv = h.scale_inv } };
            },
            .u32 => .{ .affine = try names.readAffine(ck, prefix, n, k, 64) },
            else => error.UnsupportedQuantization,
        };
    }

    fn bf16ToF32(bytes: []const u8, i: usize) f32 {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        return @bitCast(@as(u32, bits) << 16);
    }

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.checkpoint.Checkpoint, c: Config, at: Rank) !Weights {
        var store = cuda_weights.Weights.init(gpa, d);
        errdefer store.deinit();
        const v21 = c.dfly_v21;
        const fp8_head = try fp8HeadEnabled();
        const fp8_layers = v21 and try fp8LayersEnabled();
        const wholeH: Share = .{ .lo = 0, .len = hidden };
        const whole2H: Share = .{ .lo = 0, .len = 2 * hidden };
        const wholeR: Share = .{ .lo = 0, .len = lc_rank };
        const hc_sh = try partition.ffn(hc_width, at.rank, at.world);
        const ffn_sh = try partition.ffn(ffn_width, at.rank, at.world);
        const vsh = try partition.vocab(c, at.rank, at.world);
        const heads_local = total_heads / at.world;
        const head_lo = at.rank * heads_local;
        const q_rows: Share = .{ .lo = head_lo * (nope + rope), .len = heads_local * (nope + rope) };
        const kv_rows: Share = .{ .lo = head_lo * (nope + v_width), .len = heads_local * (nope + v_width) };
        const v_sh: Share = .{ .lo = head_lo * v_width, .len = heads_local * v_width };

        const enorm = try store.upload((try ck.expect("model.dfly_layers.mtp_fusion.enorm.weight", .bf16, &.{hidden})).bytes);
        const hnorm = try store.upload((try ck.expect("model.dfly_layers.mtp_fusion.hnorm.weight", .bf16, &.{hidden})).bytes);
        const gate = try store.upload((try ck.expect("model.dfly_layers.mtp_fusion.gate", .bf16, &.{hidden})).bytes);
        const gate1: u64 = if (v21) try store.upload((try ck.expect("model.dfly_layers.mtp_fusion.gate1", .bf16, &.{hidden})).bytes) else 0;
        const gate2: u64 = if (v21) try store.upload((try ck.expect("model.dfly_layers.mtp_fusion.gate2", .bf16, &.{hidden})).bytes) else 0;
        const eh_t = try ck.expect("model.dfly_layers.mtp_fusion.eh_proj.weight", .bf16, &.{ hidden, 2 * hidden });
        const eh_proj = try store.projPin1(&.{.{ .p = .{ .bf16 = eh_t }, .rows = wholeH }}, whole2H);
        const final_norm = try store.upload((try ck.expect("model.dfly_layers.final_norm.weight", .bf16, &.{hidden})).bytes);

        const c_pfx = if (v21) "model.dfly_layers.logit_correction." else "model.dfly_layers.hidden_correction.";
        var cb: [128]u8 = undefined;
        const hc_hn = try store.upload((try ck.expect(try std.fmt.bufPrint(&cb, "{s}hidden_norm.weight", .{c_pfx}), .bf16, &.{hidden})).bytes);
        const hc_en = try store.upload((try ck.expect(try std.fmt.bufPrint(&cb, "{s}embed_norm.weight", .{c_pfx}), .bf16, &.{hidden})).bytes);
        const hc_g = try ck.expect(try std.fmt.bufPrint(&cb, "{s}gate_proj.weight", .{c_pfx}), .bf16, &.{ hc_width, 2 * hidden });
        const hc_u = try ck.expect(try std.fmt.bufPrint(&cb, "{s}up_proj.weight", .{c_pfx}), .bf16, &.{ hc_width, 2 * hidden });
        const down_rows: usize = if (v21) lc_rank else hidden;
        const hc_d = try ck.expect(try std.fmt.bufPrint(&cb, "{s}down_proj.weight", .{c_pfx}), .bf16, &.{ down_rows, hc_width });
        const hc_gate_up = try store.projPin1(&.{ .{ .p = .{ .bf16 = hc_g }, .rows = hc_sh }, .{ .p = .{ .bf16 = hc_u }, .rows = hc_sh } }, whole2H);
        const hc_down = try store.projPin1(&.{.{ .p = .{ .bf16 = hc_d }, .rows = if (v21) wholeR else wholeH }}, hc_sh);

        var lc_out_proj: ?qmmf.Weight = null;
        var lc_slot_scale: [max_drafts]f32 = @splat(0.0);
        if (v21) {
            const lc_out_t = try ck.expect("model.dfly_layers.logit_correction.out_proj.weight", .bf16, &.{ c.vocab, lc_rank });
            lc_out_proj = try store.projPin1(&.{.{ .p = .{ .bf16 = lc_out_t }, .rows = vsh }}, wholeR);
            const slots_n = if (c.dfly_lc_slots > 0) c.dfly_lc_slots else max_drafts;
            const sc_t = try ck.expect("model.dfly_layers.logit_correction.slot_scale", .bf16, &.{slots_n});
            for (0..max_drafts) |si| lc_slot_scale[si] = bf16ToF32(sc_t.bytes, si);
        }

        const f = cuda.mla.ropeFreqs(rope_theta);
        const freqs = try store.upload(std.mem.sliceAsBytes(&f));

        var layers: [num_layers]DraftLayer = undefined;
        for (0..num_layers) |li| {
            var pbuf: [128]u8 = undefined;
            const in_n = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.input_layernorm.weight", .{li}), .bf16, &.{hidden});
            const pa_n = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.post_attention_layernorm.weight", .{li}), .bf16, &.{hidden});
            const qa_t = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.q_a_proj.weight", .{li}), .bf16, &.{ q_lora, hidden });
            const kva_t = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.kv_a_proj_with_mqa.weight", .{li}), .bf16, &.{ mla_row, hidden });
            const qan = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.q_a_layernorm.weight", .{li}), .bf16, &.{q_lora});
            const kvan = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.kv_a_layernorm.weight", .{li}), .bf16, &.{kv_lora});
            const pn = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.post_proj_norm.weight", .{li}), .bf16, &.{hidden});
            const kvb_t = try ck.expect(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.kv_b_proj.weight", .{li}), .bf16, &.{ total_heads * (nope + v_width), kv_lora });
            const sinks_t = try ck.get(try std.fmt.bufPrint(&pbuf, "model.dfly_layers.{d}.self_attn.learnable_sink_param", .{li}));
            var sinks_f32: [total_heads]f32 = undefined;
            for (0..heads_local) |h_i| {
                sinks_f32[h_i] = switch (sinks_t.dtype) {
                    .bf16 => bf16ToF32(sinks_t.bytes, head_lo + h_i),
                    .f32 => @bitCast(std.mem.readInt(u32, sinks_t.bytes[(head_lo + h_i) * 4 ..][0..4], .little)),
                    else => return error.UnexpectedTensor,
                };
            }
            const tiled = try cuda_mla_c2.repack(gpa, kvb_t.bytes[kv_rows.lo * kv_lora * 2 ..][0 .. kv_rows.len * kv_lora * 2], heads_local);
            defer gpa.free(tiled.uk);
            defer gpa.free(tiled.uv);

            var nb: [128]u8 = undefined;
            const qb_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.self_attn.q_b_proj", .{li}), total_heads * (nope + rope), q_lora);
            const gt_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.self_attn.linear_gate", .{li}), total_heads * v_width, hidden);
            const op_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.self_attn.o_proj", .{li}), hidden, total_heads * v_width);
            const mg_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.mlp.gate_proj", .{li}), ffn_width, hidden);
            const mu_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.mlp.up_proj", .{li}), ffn_width, hidden);
            const md_p = try readProj(ck, try std.fmt.bufPrint(&nb, "model.dfly_layers.{d}.mlp.down_proj", .{li}), hidden, ffn_width);

            layers[li] = .{
                .heads = heads_local,
                .input_norm = try store.upload(in_n.bytes),
                .post_attn_norm = try store.upload(pa_n.bytes),
                .qkv_a = try store.projPin1(&.{
                    .{ .p = .{ .bf16 = qa_t }, .rows = .{ .lo = 0, .len = q_lora } },
                    .{ .p = .{ .bf16 = kva_t }, .rows = .{ .lo = 0, .len = mla_row } },
                }, wholeH),
                .q_a_norm = try store.upload(qan.bytes),
                .kv_a_norm = try store.upload(kvan.bytes),
                .q_b = try packLayerProj(gpa, &store, &.{.{ .p = qb_p, .rows = q_rows }}, .{ .lo = 0, .len = q_lora }, fp8_layers),
                .uk = try store.upload(std.mem.sliceAsBytes(tiled.uk)),
                .uv = try store.upload(std.mem.sliceAsBytes(tiled.uv)),
                .gate = try packLayerProj(gpa, &store, &.{.{ .p = gt_p, .rows = v_sh }}, wholeH, fp8_layers),
                .o = try packLayerProj(gpa, &store, &.{.{ .p = op_p, .rows = wholeH }}, v_sh, fp8_layers),
                .post_norm = try store.upload(pn.bytes),
                .sinks = try store.upload(std.mem.sliceAsBytes(sinks_f32[0..heads_local])),
                .mlp_gate_up = try packLayerProj(gpa, &store, &.{ .{ .p = mg_p, .rows = ffn_sh }, .{ .p = mu_p, .rows = ffn_sh } }, wholeH, fp8_layers),
                .mlp_down = try packLayerProj(gpa, &store, &.{.{ .p = md_p, .rows = wholeH }}, ffn_sh, fp8_layers),
                .ffn_local = ffn_sh.len,
            };
        }

        var lm_head_fp8: ?qmmf.Weight = null;
        if (fp8_head) {
            // bf16 as released; NVFP4 stores fp32; dense MLX affine checkpoints store U32 g64.
            const stored = try ck.get("lm_head.weight");
            const n = vsh.len * hidden;
            if (stored.dtype == .u32) {
                const aff = try names.readAffine(ck, "lm_head", c.vocab, hidden, 64);
                const narrow = try gpa.alloc(u16, n);
                defer gpa.free(narrow);
                for (0..vsh.len) |ri| {
                    names.dequantAffineRow(aff, vsh.lo + ri, 0, hidden, narrow[ri * hidden ..][0..hidden]);
                }
                lm_head_fp8 = try packBf16AsFp8g(gpa, &store, std.mem.sliceAsBytes(narrow), vsh.len, hidden);
            } else {
                const head_t = try ck.expect("lm_head.weight", if (stored.dtype == .f32) .f32 else .bf16, &.{ c.vocab, hidden });
                if (head_t.dtype == .f32) {
                    const narrow = try gpa.alloc(u16, n);
                    defer gpa.free(narrow);
                    try cuda_head.narrowRows(head_t.bytes[vsh.lo * hidden * 4 ..][0 .. n * 4], narrow);
                    lm_head_fp8 = try packBf16AsFp8g(gpa, &store, std.mem.sliceAsBytes(narrow), vsh.len, hidden);
                } else {
                    lm_head_fp8 = try packBf16AsFp8g(gpa, &store, head_t.bytes[vsh.lo * hidden * 2 ..][0 .. n * 2], vsh.len, hidden);
                }
            }
        }

        return .{
            .store = store,
            .v21 = v21,
            .qw = if (v21) max_drafts else max_qw,
            .first = if (v21) 0 else 1,
            .enorm = enorm,
            .hnorm = hnorm,
            .gate = gate,
            .gate1 = gate1,
            .gate2 = gate2,
            .eh_proj = eh_proj,
            .final_norm = final_norm,
            .hc_hidden_norm = hc_hn,
            .hc_embed_norm = hc_en,
            .hc_gate_up = hc_gate_up,
            .hc_down = hc_down,
            .hc_local = hc_sh.len,
            .lc_out_proj = lc_out_proj,
            .lc_slot_scale = lc_slot_scale,
            .lm_head_fp8 = lm_head_fp8,
            .freqs = freqs,
            .layers = layers,
        };
    }

    pub fn deinit(w: *Weights) void {
        w.store.deinit();
        w.* = undefined;
    }
};

pub const Scratch = struct {
    bufs: [28]DeviceBuffer = undefined,
    n_bufs: usize = 0,
    // pointers into bufs
    hidden_in: u64 = 0, // bf16 [max_reqs, 3072]
    src_ptrs: u64 = 0, // u64 [max_reqs]
    cat: u64 = 0, // bf16 [max_reqs, 6144]
    eh_f32: u64 = 0, // fp32 [max_reqs, 3072]
    ids_blk: u64 = 0, // i32 [max_reqs * max_qw]
    pos_blk: u64 = 0, // i32 [max_reqs * max_qw]
    rot_pos_blk: u64 = 0, // i32 [max_reqs * max_qw]: rotary positions (`pos + mrope_delta`)
    res: u64 = 0, // bf16 [max_reqs * max_qw, 3072]
    normed: u64 = 0, // bf16 [max_reqs * max_qw, 3072]
    final_h: u64 = 0, // bf16 [max_reqs * max_qw, 3072]
    qkv: u64 = 0, // bf16 [max_reqs * max_qw, 1600]
    qres: u64 = 0, // bf16 [max_reqs * max_qw, 1024]
    qb: u64 = 0, // bf16 [max_reqs * max_qw, heads * 256]
    qa: u64 = 0, // bf16 [max_reqs * max_qw, heads * 576] * 2 (hi+lo)
    ol: u64 = 0, // fp32 [max_reqs * max_qw, heads * 512]
    gate_buf: u64 = 0, // bf16 [max_reqs * max_qw, heads * 256]
    gated: u64 = 0, // bf16 [max_reqs * max_qw, heads * 256]
    mlp_gu: u64 = 0, // bf16 [max_reqs * max_qw, 2 * ffn_local]
    mlp_act: u64 = 0, // bf16 [max_reqs * max_qw, max(ffn_local, hc_local)]
    part_f32: u64 = 0, // fp32 [max_reqs * max_qw, 3072]
    red_f32: u64 = 0, // fp32 [max_reqs * max_qw, 3072]
    prev_ids: u64 = 0, // i32 [max_reqs]
    draft_out: u64 = 0, // u32 [max_reqs * max_drafts]
    row_caches: u64 = 0, // u64 [num_layers * max_reqs * max_qw]
    row_slots: u64 = 0, // i32 [max_reqs * max_qw]: slot index per draft row when paged
    lane_part: u64 = 0, // qmmf split-K partials
    lc_bf16: u64 = 0, // DFly2.1 bf16 [max_reqs, lc_rank]
    lc_logits_f32: u64 = 0, // DFly2.1 fp32 [max_reqs, vocab_local]

    // Extended topk scratch (for anchor >= 2048): [num_layers, max_reqs * qw, topk_pad]
    ext_topk: DeviceBuffer,
    ext_meta: DeviceBuffer, // i32 [4 * max_reqs + 8]: active, source_rows, anchors
    src_topk: DeviceBuffer, // i32 [max_graph_b * num_layers * target_topk]: copied before sparse graph launch
    ext_layer_slots: DeviceBuffer, // i32 [num_layers] = {0, 1, 2, 3, 4}

    // Per-(B, depth) CUDA Graph caches for dense (<2048) and sparse (>=2048) DFly2 proposals (n <= 64, B <= 10)
    graphs: [max_graph_b + 1][max_drafts + 1]GraphSlot = @splat(@splat(.{})),
    sparse_graphs: [max_graph_b + 1][max_drafts + 1]GraphSlot = @splat(@splat(.{})),
    graphs_enabled: bool = true,

    pub const max_graph_b: usize = 10;
    pub const GraphState = enum(u8) { cold, warm, ready, failed };
    pub const GraphSlot = struct { state: GraphState = .cold, exec: cuda.graph.Exec = undefined };

    fn readGraphEnabled() !bool {
        return @import("sys").environment.read(bool, "TF_HY4_DFLY_GRAPH", true);
    }

    fn add(sc: *Scratch, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 16));
        sc.bufs[sc.n_bufs] = b;
        sc.n_bufs += 1;
        return b.ptr;
    }

    pub fn init(d: *const cuda.Driver, lane: *const qmmf.Lane, w: *const Weights) !Scratch {
        const nr = max_reqs * qw; // 96
        const h = w.layers[0].heads;
        const fl = w.layers[0].ffn_local;
        var sc: Scratch = .{ .ext_topk = undefined, .ext_meta = undefined, .src_topk = undefined, .ext_layer_slots = undefined, .graphs_enabled = try readGraphEnabled() };
        errdefer for (sc.bufs[0..sc.n_bufs]) |*b| b.free();
        sc.hidden_in = try sc.add(d, max_reqs * hidden * 2);
        sc.src_ptrs = try sc.add(d, max_reqs * 8);
        sc.cat = try sc.add(d, max_reqs * 2 * hidden * 2);
        sc.eh_f32 = try sc.add(d, max_reqs * hidden * 4);
        sc.ids_blk = try sc.add(d, nr * 4);
        sc.pos_blk = try sc.add(d, nr * 4);
        sc.rot_pos_blk = try sc.add(d, nr * 4);
        sc.res = try sc.add(d, nr * hidden * 2);
        sc.normed = try sc.add(d, nr * hidden * 2);
        sc.final_h = try sc.add(d, nr * hidden * 2);
        sc.qkv = try sc.add(d, nr * (q_lora + mla_row) * 2);
        sc.qres = try sc.add(d, nr * q_lora * 2);
        sc.qb = try sc.add(d, nr * h * (nope + rope) * 2);
        sc.qa = try sc.add(d, nr * h * mla_row * 4);
        sc.ol = try sc.add(d, nr * h * kv_lora * 4);
        sc.gate_buf = try sc.add(d, nr * h * v_width * 2);
        sc.gated = try sc.add(d, nr * h * v_width * 2);
        sc.mlp_gu = try sc.add(d, nr * 2 * @max(fl, w.hc_local) * 2);
        sc.mlp_act = try sc.add(d, nr * @max(fl, w.hc_local) * 2);
        sc.part_f32 = try sc.add(d, nr * hidden * 4);
        sc.red_f32 = try sc.add(d, nr * hidden * 4);
        sc.prev_ids = try sc.add(d, max_reqs * 4);
        sc.draft_out = try sc.add(d, max_reqs * max_drafts * 4);
        sc.row_caches = try sc.add(d, num_layers * nr * 8);
        sc.row_slots = try sc.add(d, nr * 4);

        var lp: usize = 0;
        const ws = [_]qmmf.Weight{
            w.eh_proj,         w.hc_gate_up,            w.hc_down,
            w.layers[0].qkv_a, w.layers[0].q_b,         w.layers[0].gate,
            w.layers[0].o,     w.layers[0].mlp_gate_up, w.layers[0].mlp_down,
        };
        for (ws) |pw| {
            var m: usize = 1;
            while (m <= nr) : (m += 1) lp = @max(lp, lane.partBytes(m, pw));
        }
        if (w.lm_head_fp8) |hw| {
            var m: usize = 1;
            while (m <= max_reqs) : (m += 1) lp = @max(lp, lane.partBytes(m, hw));
        }
        if (w.lc_out_proj) |lcw| {
            var m: usize = 1;
            while (m <= max_reqs) : (m += 1) lp = @max(lp, lane.partBytes(m, lcw));
            sc.lc_bf16 = try sc.add(d, max_reqs * lc_rank * 2);
            sc.lc_logits_f32 = try sc.add(d, max_reqs * lcw.n * 4);
        }
        sc.lane_part = try sc.add(d, lp);
        sc.ext_topk = try DeviceBuffer.alloc(d, num_layers * nr * topk_pad * 4);
        errdefer sc.ext_topk.free();
        sc.ext_meta = try DeviceBuffer.alloc(d, (4 * max_reqs + 8) * 4);
        errdefer sc.ext_meta.free();
        sc.src_topk = try DeviceBuffer.alloc(d, max_graph_b * num_layers * target_topk * 4);
        errdefer sc.src_topk.free();
        const slots_h = [num_layers]i32{ 0, 1, 2, 3, 4 };
        sc.ext_layer_slots = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&slots_h));
        return sc;
    }

    pub fn deinit(sc: *Scratch) void {
        for (&sc.graphs) |*row| {
            for (row) |*slot| {
                if (slot.state == .ready) slot.exec.deinit();
            }
        }
        for (&sc.sparse_graphs) |*row| {
            for (row) |*slot| {
                if (slot.state == .ready) slot.exec.deinit();
            }
        }
        sc.ext_layer_slots.free();
        sc.src_topk.free();
        sc.ext_meta.free();
        sc.ext_topk.free();
        for (sc.bufs[0..sc.n_bufs]) |*b| b.free();
        sc.* = undefined;
    }
};

pub const Req = @import("dfly_run.zig").Req;
pub const Runtime = @import("dfly_run.zig").Runtime;
pub const propose = @import("dfly_run.zig").propose;

test "cuda_dfly declarations compile on host" {
    std.testing.refAllDecls(@This());
    _ = @import("dfly_run.zig");
}

test "DFly2.1 layer projection packer rejects mixed BF16/FP8 parts and packs homogeneous BF16" {
    const a = std.testing.allocator;
    const Tensor = core.checkpoint.Tensor;
    var bf_vals: [64 * 128]u16 = @splat(0x3f80); // 1.0 in bf16
    var fp_codes: [64 * 128]u8 = @splat(0);
    var fp_scales: [1]u16 = @splat(0x3f80);
    const bf_t: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 64, 128, 0, 0, 0 }, .bytes = std.mem.sliceAsBytes(&bf_vals) };
    const fp_w: Tensor = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 64, 128, 0, 0, 0 }, .bytes = &fp_codes };
    const fp_s: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 1, 0, 0, 0 }, .bytes = std.mem.sliceAsBytes(&fp_scales) };
    const bf_p: names.Proj = .{ .bf16 = bf_t };
    const fp_p: names.Proj = .{ .fp8 = .{ .weight = fp_w, .scale_inv = fp_s } };
    const rows: Share = .{ .lo = 0, .len = 64 };
    const cols: Share = .{ .lo = 0, .len = 128 };
    try std.testing.expectError(error.UnexpectedTensor, Weights.layerPartsAreBf16(&.{}));
    try std.testing.expectError(error.UnexpectedTensor, Weights.layerPartsAreBf16(&.{ .{ .p = bf_p, .rows = rows }, .{ .p = fp_p, .rows = rows } }));
    try std.testing.expectError(error.UnexpectedTensor, Weights.packPartsAsFp8gHost(a, &.{ .{ .p = bf_p, .rows = rows }, .{ .p = fp_p, .rows = rows } }, cols));
    try std.testing.expectError(error.UnexpectedTensor, Weights.packPartsAsFp8gHost(a, &.{.{ .p = fp_p, .rows = rows }}, cols));
    try std.testing.expectError(error.SplitNotOnBlocks, Weights.packPartsAsFp8gHost(a, &.{.{ .p = bf_p, .rows = rows }}, .{ .lo = 32, .len = 64 }));
    try std.testing.expectError(error.SplitOutOfRange, Weights.packPartsAsFp8gHost(a, &.{.{ .p = bf_p, .rows = .{ .lo = 32, .len = 64 } }}, cols));
    var packed_w = try Weights.packPartsAsFp8gHost(a, &.{ .{ .p = bf_p, .rows = rows }, .{ .p = bf_p, .rows = rows } }, cols);
    defer packed_w.deinit(a);
    try std.testing.expectEqual(qmmf.Mode.fp8g, packed_w.mode);
    try std.testing.expectEqual(@as(usize, 128), packed_w.n);
    try std.testing.expectEqual(@as(usize, 128), packed_w.k);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 448.0), packed_w.scales[0], 1e-6);
}

test "DFly2.1 TF_HY4_DFLY_FP8_LAYERS defaults off when unset and toggles on explicit 0/1" {
    const sys = @import("sys");
    const name: [:0]const u8 = "TF_HY4_DFLY_FP8_LAYERS";
    const saved = if (sys.getenv(name)) |s| try std.testing.allocator.dupeSentinel(u8, s, 0) else null;
    defer {
        if (saved) |s| {
            _ = sys.env.setenv(name.ptr, s.ptr, 1);
            std.testing.allocator.free(s);
        } else _ = sys.env.unsetenv(name.ptr);
    }
    _ = sys.env.unsetenv(name.ptr);
    try std.testing.expectEqual(false, try Weights.fp8LayersEnabled());
    _ = sys.env.setenv(name.ptr, "0", 1);
    try std.testing.expectEqual(false, try Weights.fp8LayersEnabled());
    _ = sys.env.setenv(name.ptr, "1", 1);
    try std.testing.expectEqual(true, try Weights.fp8LayersEnabled());
    _ = sys.env.setenv(name.ptr, "2", 1);
    try std.testing.expectError(error.InvalidEnvironment, Weights.fp8LayersEnabled());
}
