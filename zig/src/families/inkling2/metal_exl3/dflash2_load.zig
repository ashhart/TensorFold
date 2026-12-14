//! DFlash2 config parsing, checkpoint weight loading and Drafter initialization.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const ck = @import("../../../core/checkpoint_metal.zig");
const fp8d = @import("../fp8_dense.zig");
const nvfp4d = @import("../nvfp4_dense.zig");
const Model = @import("model.zig").Model;
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");
const df2_stream = @import("dflash2_stream.zig");
const df2_fuse = @import("dflash2_fuse.zig");
const df2_tree = @import("../dflash2_tree.zig");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = @import("state.zig").Ref;
const Profile = @import("profile.zig").Profile;
const base = @import("dflash2.zig");
const Drafter = base.Drafter;
const Lane = base.Lane;
const names = base.names;
const Kernel = base.Kernel;
const fields = base.fields;

pub const B = struct { buf: mtl.Buffer = undefined, off: usize = 0, args: bool = false };
pub fn b(buf: mtl.Buffer) B {
    return .{ .buf = buf };
}
pub fn bo(buf: mtl.Buffer, off: usize) B {
    return .{ .buf = buf, .off = off };
}
pub fn t(x: ck.Tensor) B {
    return .{ .buf = x.buffer, .off = x.offset };
}
pub const A = B{ .args = true };

/// One hold's streams stacked as blocks of a pass.
pub const batch = struct {
    /// Blocks a pass takes: 8 streams' 64 rows, one 64-row tile of the tensor product; more take more passes.
    pub const max_blocks = 8;
    pub const max_slots = plan.max_held_slots;

    pub fn take(left: usize) usize {
        return @min(left, max_blocks);
    }

    pub fn row(slot: usize, block: usize) usize {
        return slot * block;
    }

    pub fn fillIds(ids: []u32, pendings: []const u32, block: usize, fill: u32) void {
        for (pendings, 0..) |p, s| {
            const at = row(s, block);
            ids[at] = p;
            @memset(ids[at + 1 ..][0 .. block - 1], fill);
        }
    }

    pub fn seqAt(slot: usize) usize {
        return slot * 16;
    }
};

/// The drafter's shape from config.json's `dflash_config` and top-level Qwen3 fields (HF layout).
pub const Config = struct {
    layers: u32,
    heads: u32,
    kv_heads: u32,
    hidden: u32,
    ffn: u32,
    window: u32,
    block: u32,
    mask: u32,
    rank: u32,
    top: u32,
    group: u32,
    taps: [4]u32,
    theta: f32,
    eps: f32,
    selector_softcap: f32 = 0,

    /// Ring slots of a layer's context: the window and a block past it, whole 128-key blocks.
    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    /// config.json at `dir` as a DFlash2 draft's, or null when it is not one (no `dflash_config`).
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return null;
        const d = doc.value.object.get("dflash_config") orelse return null;
        if (d != .object) return error.BadDFlash2Config;
        const o = doc.value.object;
        const int = struct {
            fn of(x: std.json.ObjectMap, k: []const u8) !u32 {
                const v = x.get(k) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn opt(x: std.json.ObjectMap, k: []const u8, fallback: u32) !u32 {
                const v = x.get(k) orelse return fallback;
                if (v != .integer or v.integer <= 0) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn f(x: std.json.ObjectMap, k: []const u8) !f32 {
                const v = x.get(k) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |q| @floatCast(q),
                    else => error.BadDFlash2Config,
                };
            }
        };
        const dd = d.object;
        var theta: f32 = 1e4;
        if (o.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (rp.object.get("rope_theta")) |v| {
                    theta = switch (v) {
                        .integer => |i| @floatFromInt(i),
                        .float => |q| @floatCast(q),
                        else => return error.BadDFlash2Config,
                    };
                }
            }
        }
        if (dd.get("selector_softcap_mode")) |m| {
            // after_correction's softcap is monotonic past the edge score: a no-op for the greedy walk.
            if (m != .string or !std.mem.eql(u8, m.string, "after_correction")) return error.UnsupportedDFlash2;
        }
        var softcap: f32 = 0;
        if (dd.get("final_logit_softcapping") orelse dd.get("selector_softcap") orelse o.get("final_logit_softcapping")) |sc| {
            softcap = switch (sc) {
                .integer => |iv| @floatFromInt(iv),
                .float => |qv| @floatCast(qv),
                .null => 0,
                else => return error.BadDFlash2Config,
            };
            if (!(softcap >= 0)) return error.BadDFlash2Config;
        }
        var c = Config{
            .layers = try int.of(o, "num_hidden_layers"),
            .heads = try int.of(o, "num_attention_heads"),
            .kv_heads = try int.of(o, "num_key_value_heads"),
            .hidden = try int.of(o, "hidden_size"),
            .ffn = try int.of(o, "intermediate_size"),
            .window = try int.of(o, "sliding_window"),
            .block = try int.of(dd, "block_size"),
            .mask = try int.of(dd, "mask_token_id"),
            .rank = try int.of(dd, "selector_rank"),
            .top = try int.of(dd, "selector_top_k"),
            .group = try int.of(dd, "conv_group_size"),
            .taps = undefined,
            .theta = theta,
            .eps = try int.f(o, "rms_norm_eps"),
            .selector_softcap = softcap,
        };
        const taps = dd.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps != .array or taps.array.items.len != c.taps.len) return error.UnsupportedDFlash2;
        for (taps.array.items, &c.taps) |x, *y| {
            if (x != .integer or x.integer < 0) return error.BadDFlash2Config;
            y.* = @intCast(x.integer);
        }
        if ((try int.of(o, "head_dim")) != 128 or (try int.opt(dd, "conv_kernel_size", 2)) != 2 or c.layers > 8 or c.block != 8 or
            c.rank != 256 or c.top > 32 or c.heads % c.kv_heads != 0 or c.hidden % c.group != 0) return error.UnsupportedDFlash2;
        return c;
    }
};

/// Rows a block takes (the trained block).
pub const max_block = 8;
/// Context rows one absorb pass projects at most (a prompt chunk's).
pub const absorb_rows = 2048;

pub const Conv = struct { base: ck.Tensor, proj: ck.Tensor };
pub const Layer = struct { in_norm: ck.Tensor, post_norm: ck.Tensor, q_norm: ck.Tensor, k_norm: ck.Tensor, qkv: ck.Tensor, o: ck.Tensor, gu: ck.Tensor, down: ck.Tensor, attn_conv: Conv, mlp_conv: Conv };

pub const Weights = struct {
    fc: ck.Tensor,
    hidden_norm: ck.Tensor,
    norm: ck.Tensor,
    ctx_kv: ck.Tensor, // fused at load: each layer's k_proj then v_proj, in layer order
    hproj: ck.Tensor,
    pred: ck.Tensor,
    succ: ck.Tensor,
    pred_scale: ?ck.Tensor = null,
    succ_scale: ?ck.Tensor = null,
    cb_mode: u32 = 0,
    cb_scale_dtype: u32 = 0,
    cb_scale_row_div: u32 = 1,
    pred_global: f32 = 1.0,
    succ_global: f32 = 1.0,
    layers: [8]Layer,
};

const CodebookLoaded = struct {
    data: ck.Tensor,
    scale: ?ck.Tensor = null,
    mode: u32 = 0,
    scale_dtype: u32 = 0,
    scale_row_div: u32 = 1,
    global: f32 = 1.0,
};

fn loadCodebook(ckp: *const ck.Checkpoint, name: []const u8, vocab: usize, rank: usize) !CodebookLoaded {
    const x = ckp.get(name) catch {
        std.log.err("DFlash2 checkpoint is missing {s}", .{name});
        return error.DFlash2MissingTensor;
    };
    if (x.dtype == .bf16) {
        if (x.count() != vocab * rank) return error.UnexpectedDFlash2Tensor;
        return .{ .data = x };
    }
    var sbuf: [256]u8 = undefined;
    var gbuf: [256]u8 = undefined;
    if (x.dtype == .f8_e4m3) {
        if (x.rank != 2 or x.shape[0] != vocab or x.shape[1] != rank or x.bytes != vocab * rank) return error.UnexpectedDFlash2Tensor;
        const sname = try std.fmt.bufPrint(&sbuf, "{s}_scale_inv", .{name});
        const sc = ckp.get(sname) catch return error.DFlash2MissingTensor;
        const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, vocab, rank) catch return error.UnexpectedDFlash2Tensor;
        const sd = fp8d.scaleDtypeId(sc.dtype) catch return error.UnexpectedDFlash2Tensor;
        return .{ .data = x, .scale = sc, .mode = 1, .scale_dtype = sd, .scale_row_div = @intCast(meta.row_block) };
    }
    if (x.dtype == .u8) {
        const sname = try std.fmt.bufPrint(&sbuf, "{s}_scale", .{name});
        const gname = try std.fmt.bufPrint(&gbuf, "{s}_scale_2", .{name});
        const sc = ckp.get(sname) catch return error.DFlash2MissingTensor;
        const gl = ckp.get(gname) catch return error.DFlash2MissingTensor;
        const g = nvfp4d.validateMeta(x.dtype, x.shape[0..x.rank], x.bytes, sc.dtype, sc.shape[0..sc.rank], sc.bytes, gl.dtype, gl.shape[0..gl.rank], gl.host(u8), vocab, rank) catch return error.UnexpectedDFlash2Tensor;
        return .{ .data = x, .scale = sc, .mode = 2, .global = g };
    }
    return error.UnexpectedDFlash2Tensor;
}

pub fn tensor(c: *const ck.Checkpoint, name: []const u8) !ck.Tensor {
    const x = c.get(name) catch {
        std.log.err("DFlash2 checkpoint is missing {s}", .{name});
        return error.DFlash2MissingTensor;
    };
    if (x.dtype != .bf16) return error.UnexpectedDFlash2Tensor;
    return x;
}

pub fn mat(c: *const ck.Checkpoint, name: []const u8, n: usize, k: usize) !ck.Tensor {
    const x = try tensor(c, name);
    if (x.rank != 2 or x.shape[0] != n or x.shape[1] != k) return error.UnexpectedDFlash2Tensor;
    return x;
}

pub fn vec(c: *const ck.Checkpoint, name: []const u8, n: usize) !ck.Tensor {
    const x = try tensor(c, name);
    if (x.count() != n) return error.UnexpectedDFlash2Tensor;
    return x;
}

pub fn hasSlot(store: ?*const df2_q8.Store, slot: usize) bool {
    return if (store) |s| s.hasSlot(slot) else false;
}

pub fn load(device: mtl.Device, ckp: *const ck.Checkpoint, c: *const Config, vocab: usize, owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, q_store: ?*const df2_q8.Store) !Weights {
    const h: usize = c.hidden;
    const kvw: usize = c.kv_heads * 128;
    const qw: usize = c.heads * 128;
    const dyn: usize = 4 * (h / c.group);
    const empty_t: ck.Tensor = undefined;
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(gpa);
    var w: Weights = .{
        .fc = if (hasSlot(q_store, df2_q8.Slot.fc)) empty_t else try df2_stream.loadLinear(device, ckp, "fc.weight", h, h * c.taps.len, owned, &scratch, gpa),
        .hidden_norm = try vec(ckp, "hidden_norm.weight", h),
        .norm = try vec(ckp, "norm.weight", h),
        .ctx_kv = empty_t,
        .hproj = if (hasSlot(q_store, df2_q8.Slot.hproj)) empty_t else try df2_stream.loadLinear(device, ckp, "candidate_selector.hidden_projection.weight", c.rank, h, owned, &scratch, gpa),
        .pred = empty_t,
        .succ = empty_t,
        .layers = undefined,
    };
    const pred_cb = try loadCodebook(ckp, "candidate_selector.predecessor_codebook", vocab, c.rank);
    const succ_cb = try loadCodebook(ckp, "candidate_selector.successor_codebook", vocab, c.rank);
    if (pred_cb.mode != succ_cb.mode or pred_cb.scale_dtype != succ_cb.scale_dtype or pred_cb.scale_row_div != succ_cb.scale_row_div)
        return error.UnexpectedDFlash2Tensor;
    w.pred = pred_cb.data;
    w.succ = succ_cb.data;
    w.pred_scale = pred_cb.scale;
    w.succ_scale = succ_cb.scale;
    w.cb_mode = pred_cb.mode;
    w.cb_scale_dtype = pred_cb.scale_dtype;
    w.cb_scale_row_div = pred_cb.scale_row_div;
    w.pred_global = pred_cb.global;
    w.succ_global = succ_cb.global;
    var kv_names: [16][96]u8 = undefined;
    var kv_parts: [16]df2_stream.Part = undefined;
    var nb0: [160]u8 = undefined;
    var nb1: [160]u8 = undefined;
    var nb2: [160]u8 = undefined;
    const fmt = struct {
        fn of(buf: []u8, layer: usize, z: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, z }) catch unreachable;
        }
    }.of;
    const has_ctx_kv = ckp.has("ctx_kv_proj.weight");
    for (w.layers[0..c.layers], 0..) |*l, i| {
        const qn = fmt(&nb0, i, "self_attn.q_proj.weight");
        const kn = fmt(&kv_names[2 * i], i, "self_attn.k_proj.weight");
        const vn = fmt(&kv_names[2 * i + 1], i, "self_attn.v_proj.weight");
        const gn = fmt(&nb1, i, "mlp.gate_proj.weight");
        const un = fmt(&nb2, i, "mlp.up_proj.weight");
        const qkv = if (hasSlot(q_store, df2_q8.Slot.layer(i, .qkv))) empty_t else try df2_stream.fusedParts(device, ckp, &.{ .{ .name = qn, .n = qw }, .{ .name = kn, .n = kvw }, .{ .name = vn, .n = kvw } }, h, owned, &scratch, gpa);
        const gu = if (hasSlot(q_store, df2_q8.Slot.layer(i, .gu))) empty_t else try df2_stream.fusedParts(device, ckp, &.{ .{ .name = gn, .n = c.ffn }, .{ .name = un, .n = c.ffn } }, h, owned, &scratch, gpa);
        l.* = .{
            .in_norm = try vec(ckp, fmt(&nb0, i, "input_layernorm.weight"), h),
            .post_norm = try vec(ckp, fmt(&nb0, i, "post_attention_layernorm.weight"), h),
            .q_norm = try vec(ckp, fmt(&nb0, i, "self_attn.q_norm.weight"), 128),
            .k_norm = try vec(ckp, fmt(&nb0, i, "self_attn.k_norm.weight"), 128),
            .qkv = qkv,
            .o = if (hasSlot(q_store, df2_q8.Slot.layer(i, .o))) empty_t else try df2_stream.loadLinear(device, ckp, fmt(&nb0, i, "self_attn.o_proj.weight"), h, qw, owned, &scratch, gpa),
            .gu = gu,
            .down = if (hasSlot(q_store, df2_q8.Slot.layer(i, .down))) empty_t else try df2_stream.loadLinear(device, ckp, fmt(&nb0, i, "mlp.down_proj.weight"), h, c.ffn, owned, &scratch, gpa),
            .attn_conv = .{ .base = try tensor(ckp, fmt(&nb0, i, "attention_conv.base_kernel")), .proj = try df2_stream.loadLinear(device, ckp, fmt(&nb0, i, "attention_conv.kernel_projection.weight"), dyn, h, owned, &scratch, gpa) },
            .mlp_conv = .{ .base = try tensor(ckp, fmt(&nb0, i, "mlp_conv.base_kernel")), .proj = try df2_stream.loadLinear(device, ckp, fmt(&nb0, i, "mlp_conv.kernel_projection.weight"), dyn, h, owned, &scratch, gpa) },
        };
        if (l.attn_conv.base.count() != 4 * h or l.mlp_conv.base.count() != 4 * h) return error.UnexpectedDFlash2Tensor;
        kv_parts[2 * i] = .{ .name = kn, .n = kvw };
        kv_parts[2 * i + 1] = .{ .name = vn, .n = kvw };
    }
    w.ctx_kv = if (hasSlot(q_store, df2_q8.Slot.ctx_kv)) empty_t else if (has_ctx_kv) try df2_stream.loadLinear(device, ckp, "ctx_kv_proj.weight", c.layers * 2 * kvw, h, owned, &scratch, gpa) else try df2_stream.fusedParts(device, ckp, kv_parts[0 .. 2 * c.layers], h, owned, &scratch, gpa);
    return w;
}

pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, dir: []const u8) !*Drafter {
    return initWith(gpa, io, device, target, dir, Profile.bare());
}

pub fn initWith(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, dir: []const u8, prof: Profile) !*Drafter {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const config = (try Config.read(gpa, io, dir)) orelse return error.NotDFlash2;
    const d = try gpa.create(Drafter);
    errdefer gpa.destroy(d);
    d.* = .{ .gpa = gpa, .target = target, .config = config, .checkpoint = ck.Checkpoint.init(gpa), .w = undefined, .pipes = undefined, .vocab = target.config.text.unpadded_vocab };
    errdefer d.checkpoint.deinit();
    d.phase = try @TypeOf(d.phase).init(gpa, device, 1048576 + max_block, 128, config.theta, try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false));
    errdefer d.phase.deinit();
    const c = &d.config;
    const tc = &target.config.text;
    if (c.hidden != tc.hidden) return error.DFlash2ForAnotherTarget;
    if (target.embedQuant() != null and c.hidden > 2304) return error.UnsupportedShape;
    for (c.taps) |l| if (l > 48) return error.DFlash2ForAnotherTarget;
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/model.safetensors", .{dir}, 0);
    defer gpa.free(path);
    const df_hdr = fp8d.detectDFlash2Header(gpa, path) catch |err| {
        std.log.err("DFlash2 cannot open {s}: {s}", .{ path, @errorName(err) });
        return error.DFlash2MissingFile;
    };
    const df_nvfp4 = nvfp4d.detectDFlash2Nvfp4Header(gpa, path) catch |err| {
        if (err == error.UnexpectedDFlash2Tensor) return err;
        std.log.err("DFlash2 cannot open {s}: {s}", .{ path, @errorName(err) });
        return error.DFlash2MissingFile;
    };
    const df_later: ?ck.Later = if (df_nvfp4.any_nvfp4) nvfp4d.deferDFlash2Nvfp4 else if (df_hdr.any_fp8) fp8d.deferDFlash2Linear else null;
    d.checkpoint.addFileSplit(device, path, "", null, df_later) catch |err| {
        std.log.err("DFlash2 cannot open {s}: {s}", .{ path, @errorName(err) });
        return error.DFlash2MissingFile;
    };
    errdefer {
        if (d.q8) |*q| q.deinit();
        for (d.owned.items) |x| x.deinit();
        d.owned.deinit(gpa);
    }
    const linear_bits = nvfp4d.selectDFlash2Bits(df_nvfp4.any_nvfp4, if (prof.df2_q4) 1 else null, null);
    const stream_quant = linear_bits != null and (df_nvfp4.any_nvfp4 or df_hdr.any_fp8);
    if (stream_quant) {
        d.q8 = try df2_stream.loadStore(gpa, device, &d.checkpoint, c.layers, c.hidden, c.heads, c.kv_heads, c.ffn, c.rank, c.taps.len, linear_bits.?);
    }
    d.w = try load(device, &d.checkpoint, c, tc.vocab, &d.owned, gpa, if (d.q8) |*q| q else null);
    d.checkpoint.closeFiles();
    if (c.mask >= tc.vocab) return error.DFlash2ForAnotherTarget;
    {
        const lib = try mtl.Library.fromSource(device, @import("inkling2_exl3_metal").inkling2_dflash2, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var made: usize = 0;
        errdefer for (d.pipes[0..made]) |p| p.deinit();
        for (names, 0..) |n, i| {
            d.pipes[i] = try mtl.Pipeline.init(device, lib, n, false);
            made += 1;
        }
    }
    errdefer for (d.pipes) |p| p.deinit();
    d.batch_attend = prof.df2_batch_attend;
    d.fast_topk = prof.df2_fast_topk;
    d.fuse_cb = prof.df2_fuse_cb;
    d.tree_enabled = prof.df2_tree;
    d.tree_budget = prof.df2_tree_budget;
    d.tree_slope = try df2_tree.initSlope();
    d.gumbel_couple = try df2_tree.gumbelCouple();
    d.gumbel_alpha = try df2_tree.gumbelAlpha();
    if (prof.df2_vocab) |p| if (p.len > 0) try d.loadShortlist(io, device, p);
    errdefer if (d.short_map) |x| x.deinit();
    const h: usize = c.hidden;
    const r: usize = max_block * batch.max_blocks;
    const one: usize = if (d.batch_attend) r else max_block;
    const qw: usize = c.heads * 128;
    const kvw: usize = c.kv_heads * 128;
    const nblk: usize = c.ring() / 128 + 1;
    const vocab: usize = tc.vocab;
    const n_org: usize = tc.unpadded_vocab;
    const short_n: ?usize = if (d.short) |x| x.shape[0] else null;
    const topk_n: usize = short_n orelse n_org;
    const logits_vocab: usize = plan.logitsVocab(vocab, n_org, short_n);
    const chunks: usize = (topk_n + 2047) / 2048;
    const second: usize = (chunks * 32 + 2047) / 2048;
    const dyn: usize = 4 * (h / c.group);
    const probs_bytes: usize = batch.max_blocks * df2_tree.max_slots * df2_tree.max_k * df2_tree.max_k * 4;
    const sizes = [fields.len]usize{ batch.max_slots * max_block * 4, r * h * 4, r * h * 2, r * h * 2, r * dyn * 2, r * (qw + 2 * kvw) * 2, r * qw * 2, r * qw * 2, r * h * 2, r * h * 2, r * 2 * c.ffn * 2, r * c.ffn * 2, r * logits_vocab * 2, c.heads * one * nblk * 4, c.heads * one * nblk * 4, c.heads * one * nblk * 128 * 4, r * chunks * 32 * 4, r * chunks * 32 * 4, r * second * 32 * 4, r * second * 32 * 4, r * 32 * 4, r * 32 * 4, r * c.rank * 2, batch.max_slots * 16 * 4, probs_bytes, absorb_rows * h * 2, absorb_rows * h * 2, absorb_rows * c.layers * 2 * kvw * 2 };
    var made: usize = 0;
    errdefer for (d.s[0..made]) |x| x.deinit();
    for (sizes, 0..) |n, i| {
        d.s[i] = try device.buffer(n, mtl.ResourceOptions.shared);
        made += 1;
    }
    d.trim = prof.df2_trim;
    d.from_clamp = prof.df2_from_clamp;
    d.chances = @import("sys").environment.read(bool, "TF_INK_DF2_CHANCES", d.chances) catch d.chances;
    d.conf_log = @import("sys").environment.read(bool, "TF_INK_DF2_CONF_LOG", d.conf_log) catch d.conf_log;
    d.one_cb = prof.df2_one_cb;
    if (stream_quant) {
        const src_tag: []const u8 = if (df_nvfp4.any_nvfp4) "NVFP4 auto-load" else "Block-FP8 stream";
        std.log.info("inkling2 DFlash2: linear weights in MLX affine {d}-bit group 64 ({s})", .{ linear_bits.?, src_tag });
    } else if (linear_bits) |bits| {
        var slots: [df2_q8.max_slots]?ck.Tensor = @splat(null);
        slots[df2_q8.Slot.fc] = d.w.fc;
        slots[df2_q8.Slot.ctx_kv] = d.w.ctx_kv;
        slots[df2_q8.Slot.hproj] = d.w.hproj;
        for (0..c.layers) |li| {
            const L = &d.w.layers[li];
            slots[df2_q8.Slot.layer(li, .qkv)] = L.qkv;
            slots[df2_q8.Slot.layer(li, .o)] = L.o;
            slots[df2_q8.Slot.layer(li, .gu)] = L.gu;
            slots[df2_q8.Slot.layer(li, .down)] = L.down;
        }
        d.q8 = try df2_q8.Store.loadBits(gpa, device, &slots, bits);
        for (slots, 0..) |maybe_t, si| {
            if (maybe_t) |wt| if (d.q8.?.hasSlot(si)) d.dropOwned(wt.buffer);
        }
        std.log.info("inkling2 DFlash2: linear weights in MLX affine {d}-bit group 64", .{bits});
    }
    if (prof.df2_q4_head) {
        const head_w = d.short orelse target.weights.unembed;
        const head_n: usize = if (d.short) |x| x.shape[0] else d.vocab;
        const head_scale = if (d.short != null) null else target.weights.unembed_scale;
        d.q8_head = try df2_q8.Head.loadBits(gpa, device, head_w, head_scale, head_n, 4);
        std.log.info("inkling2 DFlash2: draft head in MLX affine 4-bit group 64", .{});
    }
    errdefer if (d.q8_head) |*qh| qh.deinit();
    if (prof.df2_fuse_ops and d.phase.buffer == null) {
        d.fuse_ops = try df2_fuse.State.loadWithOpts(device, c.hidden, prof.df2_q4_8kb, prof.df2_fast_hold);
        if (d.fuse_ops != null) {
            std.log.info("inkling2 DFlash2: fused Q4 ops enabled (fast_hold={}, q4_8kb={})", .{ prof.df2_fast_hold, prof.df2_q4_8kb });
        }
    }
    errdefer if (d.fuse_ops) |*fo| fo.deinit();
    if (prof.df2_floor) |floor| {
        d.floor = floor;
        d.chances = true;
    }
    d.prefill_warm = prof.prefill_warm_drafter;
    if (d.chances) std.log.info("inkling2 DFlash2: verify rows priced by draft chances (TF_INK_DF2_CHANCES){s}", .{if (d.floor != null) ", confidence floor (TF_INK_DF2_FLOOR)" else ""});
    if (d.tree_enabled) std.log.info("inkling2 DFlash2: fixed-budget calibrated best-first tree enabled (budget={d}, slope={d:.2})", .{ d.tree_budget, d.tree_slope });
    if (d.gumbel_couple) std.log.info("inkling2 DFlash2: keyed Gumbel-coupled sampled drafting enabled (TF_INK_DF2_GUMBEL_COUPLE=1, alpha={d:.2}, softcap={d:.1})", .{ d.gumbel_alpha, c.selector_softcap });
    try d.measure();
    return d;
}
