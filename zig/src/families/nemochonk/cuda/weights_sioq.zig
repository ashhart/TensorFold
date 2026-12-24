//! SIOQ0001 v0.9.8 model loader for NemoChonk CUDA (HI6_LUT64/HI6_G128 + stacked MXFP4).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const kernels = @import("kernels.zig");
const wt = @import("weight_types.zig");
const sioq_mod = @import("cuda_sioq.zig");
const vision = @import("vision.zig");
const weights = @import("weights.zig");

const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;
const Config = config.Config;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;
const Owned = wt.Owned;
const WideConn = weights.WideConn;
const Dsa = weights.Dsa;
const Moe = weights.Moe;
const Block = weights.Block;
const LoadOptions = weights.LoadOptions;
const Model = weights.Model;

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn reqSioqRef(sp: *const sioq_mod.StagedPack, name: []const u8, want_kind: sioq_mod.Kind, want_rows: u32, want_cols: u32) !Ref {
    const t = sp.lookup(name) orelse {
        std.log.err("nemochonk_cuda sioq: missing tensor {s}", .{name});
        return error.MissingTensor;
    };
    if (t.kind != want_kind) return error.UnsupportedSioqTier;
    const shape_ok = if (want_cols == 1)
        ((t.rows == want_rows and t.cols == 1) or (t.rows == 1 and t.cols == want_rows))
    else
        (t.rows == want_rows and t.cols == want_cols);
    if (!shape_ok) {
        std.log.err("nemochonk_cuda sioq: shape mismatch for {s}: got ({d},{d}), want ({d},{d})", .{ name, t.rows, t.cols, want_rows, want_cols });
        return error.InvalidShape;
    }
    return .{ .ptr = t.data_ptr };
}

fn reqSioqLinear(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !DenseWeight {
    const t = sp.lookup(name) orelse {
        std.log.err("nemochonk_cuda sioq: missing linear {s}", .{name});
        return error.MissingTensor;
    };
    if (t.rows != want_n or t.cols != want_k) return error.InvalidShape;
    return switch (t.kind) {
        .native_bf16 => .{ .bf16 = .{ .w = .{ .ptr = t.data_ptr }, .N = want_n, .K = want_k } },
        .hi6_lut64 => .{ .sioq = .{ .kind = .hi6_lut64, .use_rot = t.use_rot, .rot_ptr = t.rot_ptr, .data_ptr = t.data_ptr, .scale_ptr = t.scale_ptr, .N = want_n, .K = want_k } },
        .hi6_g128 => .{ .sioq = .{ .kind = .hi6_g128, .use_rot = t.use_rot, .rot_ptr = t.rot_ptr, .data_ptr = t.data_ptr, .scale_ptr = t.scale_ptr, .N = want_n, .K = want_k } },
        else => error.UnsupportedSioqTier,
    };
}

fn readSioqBf16x3(loader: *const sioq_mod.fmt.SioqLoader, name: []const u8) ![3]f32 {
    for (loader.descs) |*desc| {
        const dn = desc.nameSlice();
        const match = std.mem.eql(u8, dn, name) or
            (std.mem.endsWith(u8, name, ".weight") and std.mem.eql(u8, dn, name[0 .. name.len - ".weight".len]));
        if (!match) continue;
        const views = try loader.tensorViews(desc);
        const raw = views.data orelse return error.MissingTensor;
        if (raw.len != 6) return error.InvalidShape;
        return .{
            wt.bf16ToF32(std.mem.readInt(u16, raw[0..2], .little)),
            wt.bf16ToF32(std.mem.readInt(u16, raw[2..4], .little)),
            wt.bf16ToF32(std.mem.readInt(u16, raw[4..6], .little)),
        };
    }
    return error.MissingTensor;
}

fn loadSioqWideConn(sp: *const sioq_mod.StagedPack, loader: *const sioq_mod.fmt.SioqLoader, sub: u32, kind: []const u8, max_forget: f32) !WideConn {
    var b: [128]u8 = undefined;
    const rn = try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind });
    const rl = try reqSioqRef(sp, rn, .native_bf16, 3, 1);
    const rlv = try readSioqBf16x3(loader, rn);
    const wn = try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind });
    const wl = try reqSioqRef(sp, wn, .native_bf16, 3, 1);
    const wlv = try readSioqBf16x3(loader, wn);
    const tn = try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind });
    const rt = try reqSioqRef(sp, tn, .native_bf16, 3, 1);
    const rtv = try readSioqBf16x3(loader, tn);
    var ww: [3]f32 = undefined;
    var rts: [3]f32 = undefined;
    for (0..3) |s| {
        ww[s] = wt.roundBf16(2.0 / (1.0 + @exp(-wlv[s])));
        rts[s] = wt.roundBf16(1.0 - max_forget / (1.0 + @exp(rtv[s])));
    }
    return .{ .read_logit = rl, .write_logit = wl, .ret_logit = rt, .rd = wt.precomputeReadSc(rlv), .ww = ww, .rt = rts };
}

fn loadSioqDsa(sp: *const sioq_mod.StagedPack, c: *const Config, prefix: []const u8, has_indexer: bool) !Dsa {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const q_dim = c.attn_heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const wq = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.wq.weight", .{prefix}), q_dim, H);
    const wk = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.wk.weight", .{prefix}), kv_dim, H);
    const wv = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.wv.weight", .{prefix}), kv_dim, H);
    const wo = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.wo.weight", .{prefix}), H, q_dim);
    if (has_indexer) {
        const qin_w = try reqSioqRef(sp, try fmt(&b, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), .native_bf16, H, 1);
        const qin_b = try reqSioqRef(sp, try fmt(&b, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), .native_bf16, H, 1);
        const wqb = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.indexer.wq_b.weight", .{prefix}), c.ix_heads * c.ix_dim, H);
        const ix_wk = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.indexer.wk.weight", .{prefix}), c.ix_dim, H);
        const kn_w = try reqSioqRef(sp, try fmt(&b, "{s}.attention.indexer.k_norm.weight", .{prefix}), .native_bf16, c.ix_dim, 1);
        const kn_b = try reqSioqRef(sp, try fmt(&b, "{s}.attention.indexer.k_norm.bias", .{prefix}), .native_bf16, c.ix_dim, 1);
        const wp = try reqSioqLinear(sp, try fmt(&b, "{s}.attention.indexer.weights_proj.weight", .{prefix}), c.ix_heads, H);
        return .{
            .qkv_fused = wq,
            .qkv_sioq = .{ .wq = wq, .wk = wk, .wv = wv, .ix_wk = ix_wk },
            .wo = wo,
            .indexer = .{ .q_input_norm_w = qin_w, .q_input_norm_b = qin_b, .wq_b = wqb, .k_norm_w = kn_w, .k_norm_b = kn_b, .weights_proj = wp },
        };
    }
    return .{ .qkv_fused = wq, .qkv_sioq = .{ .wq = wq, .wk = wk, .wv = wv }, .wo = wo };
}

fn loadSioqMoe(gpa: std.mem.Allocator, d: *const Driver, owned: *Owned, sp: *const sioq_mod.StagedPack, loader: *const sioq_mod.fmt.SioqLoader, c: *const Config, prefix: []const u8, has_wide: bool) !Moe {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const E = c.experts;
    var srl: ?Ref = null;
    var srd: [3]f32 = .{ 0, 0, 0 };
    if (has_wide) {
        const srn = try fmt(&b, "{s}.shortcut_moe_reader.read_logit", .{prefix});
        srl = try reqSioqRef(sp, srn, .native_bf16, 3, 1);
        srd = wt.precomputeReadSc(try readSioqBf16x3(loader, srn));
    }
    const sn = try reqSioqRef(sp, try fmt(&b, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), .native_bf16, H, 1);
    const gate = try reqSioqLinear(sp, try fmt(&b, "{s}.gate.weight", .{prefix}), E, H);
    const rb = try reqSioqRef(sp, try fmt(&b, "{s}.router_biases", .{prefix}), .native_fp32, E, 1);
    const dp = try reqSioqLinear(sp, try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), L, H);
    const en = try reqSioqRef(sp, try fmt(&b, "{s}.routed_expert_norm.weight", .{prefix}), .native_bf16, L, 1);
    const up = try reqSioqLinear(sp, try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), H, L);
    const sw1 = try reqSioqLinear(sp, try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), I, H);
    const sw2 = try reqSioqLinear(sp, try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), H, I);

    const d1 = sp.lookupExpert(prefix, "w1") orelse return error.MissingTensor;
    const d2 = sp.lookupExpert(prefix, "w2") orelse return error.MissingTensor;
    if (d1.kind != .mxfp4_experts or d2.kind != .mxfp4_experts) return error.UnsupportedSioqTier;
    if (d1.num_experts != E or d1.rows != E * I or d1.cols != L) return error.InvalidShape;
    if (d2.num_experts != E or d2.rows != E * L or d2.cols != I) return error.InvalidShape;

    const w1p_sz: usize = @as(usize, I) * (L >> 1);
    const w1s_sz: usize = @as(usize, I) * (L >> 5);
    const w2p_sz: usize = @as(usize, L) * (I >> 1);
    const w2s_sz: usize = @as(usize, L) * (I >> 5);
    const table_sz = @as(usize, E) * @sizeOf(kernels.ExpertPtrs);
    const table_sl = try owned.allocSlice(table_sz);
    var table = DeviceBuffer{ .d = d, .ptr = table_sl.ptr, .len = table_sz, .borrowed = true };
    const host_rows = try gpa.alloc(kernels.ExpertPtrs, E);
    defer gpa.free(host_rows);
    for (0..E) |ei| {
        host_rows[ei] = .{
            .w1p = d1.data_ptr + ei * w1p_sz,
            .w1s = d1.scale_ptr + ei * w1s_sz,
            .w2p = d2.data_ptr + ei * w2p_sz,
            .w2s = d2.scale_ptr + ei * w2s_sz,
        };
    }
    try table.upload(0, std.mem.sliceAsBytes(host_rows));

    return .{
        .shortcut_read_logit = srl,
        .shortcut_rd = srd,
        .shortcut_norm = sn,
        .gate_down_fused = gate,
        .gate_sioq = true,
        .gate = gate,
        .router_biases = rb,
        .down_proj = dp,
        .expert_norm = en,
        .up_proj = up,
        .shared_w1 = sw1,
        .shared_w2 = sw2,
        .table = table,
        .experts_lo = .{ .d = d, .ptr = 0, .len = 0, .borrowed = true },
        .experts_hi = .{ .d = d, .ptr = 0, .len = 0, .borrowed = true },
    };
}

/// Load a NemoChonk `SIOQ0001 v0.9.8` directory (`HI6_LUT64` / `HI6_G128` + stacked lossless `MXFP4`).
pub fn load(gpa: std.mem.Allocator, d: *const Driver, c: Config, dir: []const u8, opts: LoadOptions) !Model {
    var loader = try sioq_mod.fmt.SioqLoader.open(dir);
    defer loader.close();
    var sp = try sioq_mod.StagedPack.loadFiltered(gpa, d, dir, if (opts.load_vision) null else sioq_mod.isVisionTensor);
    errdefer sp.deinit();

    var m = Model{
        .gpa = gpa,
        .c = c,
        .blocks = try gpa.alloc(Block, c.num_blocks),
        .owned = .{ .gpa = gpa, .d = d },
        .has_sioq = (sp.max_k > 0),
        .sioq_max_k = sp.max_k,
        .sioq_max_n = sp.max_n,
    };
    errdefer m.deinit();

    const H = c.hidden;
    var b: [160]u8 = undefined;
    for (c.blocks(), 0..) |spec, bi| {
        const ms = spec.mixer_sub;
        const blk = &m.blocks[bi];
        blk.* = .{
            .spec = spec,
            .attn_norm = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention_norm.weight", .{ms}), .native_bf16, H, 1),
            .attn_conn = try loadSioqWideConn(&sp, &loader, ms, "attention", c.max_forget),
            .mixer = if (spec.mixer == .gdp) .{ .gdp = undefined } else .{ .dsa = undefined },
            .ffn_norm = null,
            .ffn_conn = null,
            .ffn = switch (spec.ffn) {
                .none => .{ .none = {} },
                .dense => .{ .dense = undefined },
                .moe => .{ .moe = undefined },
            },
        };
        switch (spec.mixer) {
            .gdp => {
                const qd = c.gdpQDim();
                const kd = c.gdpKDim();
                const vd = c.gdpVDim();
                const od = c.gdpOutDim();
                const wq = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), qd, H);
                const wk = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), kd, H);
                const wv = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), vd, H);
                const wg = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), od, H);
                const wd = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), c.gdp_heads, H);
                const wb = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), c.gdp_heads * c.gdp_householder, H);
                const wo = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), H, od);
                blk.mixer.gdp = .{
                    .qkvg_fused = wq,
                    .qkvg_sioq = .{ .wq = wq, .wk = wk, .wv = wv, .wg = wg, .wd = wd, .wb = wb },
                    .wo = wo,
                    .conv_q = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), .native_bf16, qd, c.gdp_conv),
                    .conv_k = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), .native_bf16, kd, c.gdp_conv),
                    .conv_v = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), .native_bf16, vd, c.gdp_conv),
                    .A_log = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), .native_bf16, c.gdp_heads, 1),
                    .dt_bias = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), .native_bf16, c.gdp_heads, 1),
                    .o_norm = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), .native_bf16, od, 1),
                };
            },
            .dsa => blk.mixer.dsa = try loadSioqDsa(&sp, &c, try fmt(&b, "layers.{d}", .{ms}), spec.has_indexer),
        }
        switch (spec.ffn) {
            .none => {},
            .dense => {
                const fs = spec.ffn_sub;
                blk.ffn_norm = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .native_bf16, H, 1);
                blk.ffn_conn = try loadSioqWideConn(&sp, &loader, fs, "ffn", c.max_forget);
                blk.ffn.dense = .{
                    .w1 = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), c.dense_inter, H),
                    .w2 = try reqSioqLinear(&sp, try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), H, c.dense_inter),
                };
            },
            .moe => {
                const fs = spec.ffn_sub;
                blk.ffn_norm = try reqSioqRef(&sp, try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .native_bf16, H, 1);
                blk.ffn_conn = try loadSioqWideConn(&sp, &loader, fs, "ffn", c.max_forget);
                blk.ffn.moe = try loadSioqMoe(gpa, d, &m.owned, &sp, &loader, &c, try fmt(&b, "layers.{d}", .{fs}), true);
            },
        }
        m.ready += 1;
    }

    const emb_ptr = (try reqSioqRef(&sp, "tok_embeddings.weight", .native_bf16, c.vocab, H)).ptr;
    const frl_ref = try reqSioqRef(&sp, "wide_residual_readout.read_logit", .native_bf16, 3, 1);
    const frl_sc = wt.precomputeReadSc(try readSioqBf16x3(&loader, "wide_residual_readout.read_logit"));
    const fnorm_ref = try reqSioqRef(&sp, "norm.weight", .native_bf16, H, 1);
    const lmh = try reqSioqLinear(&sp, "output.weight", c.vocab, H);
    const v_half: u32 = c.vocab / 2;
    m.head = .{
        .tok_emb_lo = .{ .ptr = emb_ptr },
        .tok_emb_hi = .{ .ptr = emb_ptr + @as(usize, v_half) * H * 2 },
        .vocab_half = v_half,
        .read_logit = frl_ref,
        .read_sc = frl_sc,
        .norm = fnorm_ref,
        .lm_head_lo = lmh,
        .lm_head_hi = .{ .bf16 = .{ .w = .{ .ptr = 0 }, .N = 0, .K = H } },
    };

    if (opts.load_mtp and c.mtp != null and sp.lookup("mtp_norm_e.weight") != null) {
        m.mtp = .{
            .norm_e = try reqSioqRef(&sp, "mtp_norm_e.weight", .native_bf16, H, 1),
            .norm_h = try reqSioqRef(&sp, "mtp_norm_h.weight", .native_bf16, H, 1),
            .linear = try reqSioqLinear(&sp, "mtp_linear.weight", H, 2 * H),
            .attn_norm = try reqSioqRef(&sp, "mtp_layers.0.attention_norm.weight", .native_bf16, H, 1),
            .dsa = try loadSioqDsa(&sp, &c, "mtp_layers.0", true),
            .ffn_norm = try reqSioqRef(&sp, "mtp_layers.0.ffn_norm.weight", .native_bf16, H, 1),
            .moe = try loadSioqMoe(gpa, d, &m.owned, &sp, &loader, &c, "mtp_layers.0", false),
            .final_norm = try reqSioqRef(&sp, "mtp_norm.weight", .native_bf16, H, 1),
        };
    }

    if (opts.load_vision) if (c.vision) |*vc| {
        m.vision = try loadVisionFromSioq(gpa, d, &m.owned, &sp, &loader, &c, vc);
    };

    m.total_vram_bytes = sp.device_bytes + m.owned.bytes;
    m.sioq_pack = sp;
    std.log.info("nemochonk_cuda: staged SIOQ0001 v0.9.8 into {d:.2} GiB VRAM (vision={s}, skipped {d} vision tensors)", .{
        @as(f64, @floatFromInt(m.total_vram_bytes)) / @as(f64, 1024 * 1024 * 1024),
        if (m.vision != null) "on" else "off",
        sp.ignored_vision_tensors,
    });
    return m;
}

pub fn loadWithRunner(
    gpa: std.mem.Allocator,
    d: *const Driver,
    c: Config,
    dir: []const u8,
    world: u32,
    load_vision: bool,
    load_mtp: bool,
    sioq_runner: *?sioq_mod.Runner,
    k: *kernels.Kernels,
) !Model {
    if (world > 1) return error.UnsupportedTpSioq;
    const cap = try d.currentCapability();
    if (cap < 80) return error.UnsupportedSioqAbi;
    var model = try load(gpa, d, c, dir, .{
        .load_mtp = load_mtp,
        .build_shortlist = false,
        .load_vision = load_vision,
    });
    errdefer model.deinit();
    if (model.has_sioq) {
        const max_k = @max(model.sioq_max_k, c.dense_inter);
        const max_n = @max(model.sioq_max_n, c.dense_inter);
        sioq_runner.* = try sioq_mod.Runner.init(d, 2048, max_k, max_n, 64, c.vocab);
        k.sioq = &sioq_runner.*.?;
    }
    return model;
}

fn findRawBf16(loader: *const sioq_mod.fmt.SioqLoader, name: []const u8, alt: ?[]const u8, want_bytes: usize) ![]const u8 {
    for (loader.descs) |*desc| {
        const dn = desc.nameSlice();
        if (std.mem.eql(u8, dn, name) or (alt != null and std.mem.eql(u8, dn, alt.?))) {
            if (desc.tier != @backingInt(sioq_mod.fmt.Tier.native_bf16)) return error.UnsupportedSioqTier;
            const views = try loader.tensorViews(desc);
            const raw = views.data orelse return error.MissingTensor;
            if (raw.len != want_bytes) return error.InvalidShape;
            return raw;
        }
    }
    return error.MissingTensor;
}

fn loadFusedBf16FromSioq(
    gpa: std.mem.Allocator,
    d: *const Driver,
    owned: *Owned,
    loader: *const sioq_mod.fmt.SioqLoader,
    names: []const []const u8,
    rows_each: u32,
    cols: u32,
) !DenseWeight {
    const part_bytes = @as(usize, rows_each) * cols * 2;
    const total_n = @as(u32, @intCast(names.len)) * rows_each;
    const total_bytes = @as(usize, total_n) * cols * 2;
    const host = try gpa.alloc(u8, total_bytes);
    defer gpa.free(host);
    for (names, 0..) |nm, i| {
        const raw = try findRawBf16(loader, nm, null, part_bytes);
        @memcpy(host[i * part_bytes ..][0..part_bytes], raw);
    }
    const sl = try owned.allocSlice(total_bytes);
    var buf = DeviceBuffer{ .d = d, .ptr = sl.ptr, .len = total_bytes, .borrowed = true };
    try buf.upload(0, host);
    return .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = total_n, .K = cols } };
}

pub fn loadVisionFromSioq(
    gpa: std.mem.Allocator,
    d: *const Driver,
    owned: *Owned,
    sp: *const sioq_mod.StagedPack,
    loader: *const sioq_mod.fmt.SioqLoader,
    c: *const Config,
    vc: *const config.VisionConfig,
) !vision.VisionWeights {
    try vision.validateGeometry(c, vc);
    const VD = vc.hidden;
    const VI = vc.intermediate;
    const H = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    const raw_pc_bytes: usize = @as(usize, VD) * raw_pw * 2;
    const pc_bytes: usize = @as(usize, VD) * vision.vis_patch_pad * 2;
    const src_bytes = try findRawBf16(loader, "vision_encoder.patch_conv.weight", "vision_encoder.patch_conv", raw_pc_bytes);
    const pc_host = try gpa.alloc(u8, pc_bytes);
    defer gpa.free(pc_host);
    @memset(pc_host, 0);
    for (0..VD) |r| {
        @memcpy(pc_host[r * vision.vis_patch_pad * 2 ..][0 .. raw_pw * 2], src_bytes[r * raw_pw * 2 ..][0 .. raw_pw * 2]);
    }
    const pc_sl = try owned.allocSlice(pc_bytes);
    var pc_buf = DeviceBuffer{ .d = d, .ptr = pc_sl.ptr, .len = pc_bytes, .borrowed = true };
    try pc_buf.upload(0, pc_host);

    const ln_pre = try reqSioqRef(sp, "vision_encoder.ln_pre.weight", .native_bf16, VD, 1);
    const vlayers = try gpa.alloc(vision.VisionLayerWeights, vc.layers);
    errdefer gpa.free(vlayers);

    var b: [4][160]u8 = undefined;
    for (0..vc.layers) |li| {
        const wq = try fmt(&b[0], "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li});
        const wk = try fmt(&b[1], "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li});
        const wv = try fmt(&b[2], "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li});
        const wo = try fmt(&b[3], "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li});
        const wqkv = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{ wq, wk, wv }, VD, VD);
        const wo_w = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{wo}, VD, VD);
        const w1 = try fmt(&b[0], "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li});
        const w3 = try fmt(&b[1], "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li});
        const w2 = try fmt(&b[2], "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li});
        const w13 = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{ w1, w3 }, VI, VD);
        const w2_w = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{w2}, VD, VI);
        vlayers[li] = .{
            .attn_norm = try reqSioqRef(sp, try fmt(&b[0], "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}), .native_bf16, VD, 1),
            .wqkv = wqkv,
            .wo = wo_w,
            .ffn_norm = try reqSioqRef(sp, try fmt(&b[1], "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}), .native_bf16, VD, 1),
            .w13 = w13,
            .w2 = w2_w,
        };
    }

    const pre_proj: ?Ref = if (vc.pre_proj_norm)
        try reqSioqRef(sp, "pre_mm_projector_norm.weight", .native_bf16, VD, 1)
    else
        null;
    return .{
        .patch_conv = .{ .bf16 = .{ .w = .{ .ptr = pc_sl.ptr }, .N = VD, .K = vision.vis_patch_pad } },
        .ln_pre = ln_pre,
        .layers = vlayers,
        .pre_proj_norm = pre_proj,
        .patch_merger = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{"patch_merger.merging_layer.weight"}, VD, VD * 4),
        .adapter_in = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{"vision_language_adapter.w_in.weight"}, H, VD),
        .adapter_out = try loadFusedBf16FromSioq(gpa, d, owned, loader, &.{"vision_language_adapter.w_out.weight"}, H, H),
    };
}
