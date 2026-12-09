//! Dory 1.0 model on Metal: config, schedule, resident weights, RoPE tables, glue/GEMM/EXL3/FP8/attention pipelines.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const core = @import("core");
const ck = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const exl3 = @import("../../core/exl3_projection.zig");
const frags = @import("../../core/frags.zig");
const config = @import("config.zig");
const schedule = @import("schedule.zig");
const ref = @import("ref.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");

const Config = config.Config;
const Schedule = schedule.Schedule;

pub const glue_names = [_][:0]const u8{
    "tf_dory_copy_bf16",
    "tf_dory_tap_bf16",
    "tf_dory_copy_r1_out_kv",
    "tf_dory_splice_embeds_bf16",
    "tf_dory_embed_bf16",
    "tf_dory_embed_exl3",
    "tf_dory_l2_rows",
    "tf_dory_slerp_rows",
    "tf_dory_rope_tables",
    "tf_dory_rope_tables_batch",
    "tf_dory_qk_rope_l2",
    "tf_dory_exl3_rot_qk_rope_l2",
    "tf_dory_exl3_rot_qk_rope_l2_batch",
    "tf_dory_exl3_attn_gate_rot",
    "tf_dory_gate_l2",
    "tf_dory_exl3_rot_gate_rot",
    "tf_dory_exl3_rot_gate_p1",
    "tf_dory_exl3_rot_gate_p2",
    "tf_dory_exl3_rot_gate_l2_rot",
    "tf_dory_exl3_rot_qkvg_rope_l2",
    "tf_dory_exl3_rot_qkvg_rope_l2_batch",
    "tf_dory_decode_vec_gqa_gate",
    "tf_dory_decode_vec_gqa_r2_gate",
    "tf_dory_decode_vec_gqa_r4",
    "tf_dory_decode_vec_gqa_r4_gate",
    "tf_dory_decode_vec_gqa_batch_gate",
    "tf_dory_decode_vec_gqa_batch_r2_gate",
    "tf_dory_decode_vec_gqa_batch_r4",
    "tf_dory_decode_vec_gqa_batch_r4_gate",
    "tf_dory_merge_vec_gate",
    "tf_dory_merge_vec_batch_gate",
    "tf_dory_exl3_merge_gate_l2_rot",
    "tf_dory_exl3_merge_batch_gate_l2_rot",
    "tf_dory_decode_vec_batch_gate_l2_rot",
    "tf_dory_swiglu_l2",
    "tf_dory_exl3_rot_swiglu_rot",
    "tf_dory_exl3_rot_swiglu_p1",
    "tf_dory_exl3_rot_swiglu_p2",
    "tf_dory_exl3_rot_slerp_rot",
    "tf_dory_exl3_rot_slerp_rot_tap",
    "tf_dory_enter0_l2_rot",
    "tf_dory_leave_enter_rot",
    "tf_dory_leave_l2_rot",
    "tf_dory_scale_logits",
    "tf_dory_argmax_f32",
    "tf_dory_scale_argmax",
    "tf_dory_sample_full",
    "tf_dory_exl3_head_rot_f32",
    "tf_dory_exl3_head_rot_argmax",
    "tf_dory_decode_vec",
    "tf_dory_decode_vec_gqa",
    "tf_dory_decode_vec_gqa_r2",
    "tf_dory_decode_vec_batch",
    "tf_dory_decode_vec_gqa_batch_r2",
    "tf_dory_merge_vec",
    "tf_dory_merge_vec_batch",
    "dory_matvec_1",
    "dory_matvec_2",
    "dory_matvec_4",
    "dory_matvec_8",
    "dory_matvec_16",
    "dory_matvec_32",
};

pub const Glue = enum {
    copy_bf16,
    tap_bf16,
    copy_r1_out_kv,
    splice_embeds_bf16,
    embed_bf16,
    embed_exl3,
    l2_rows,
    slerp_rows,
    rope_tables,
    rope_tables_batch,
    qk_rope_l2,
    exl3_rot_qk_rope_l2,
    exl3_rot_qk_rope_l2_batch,
    exl3_attn_gate_rot,
    gate_l2,
    exl3_rot_gate_rot,
    exl3_rot_gate_p1,
    exl3_rot_gate_p2,
    exl3_rot_gate_l2_rot,
    exl3_rot_qkvg_rope_l2,
    exl3_rot_qkvg_rope_l2_batch,
    decode_vec_gqa_gate,
    decode_vec_gqa_r2_gate,
    decode_vec_gqa_r4,
    decode_vec_gqa_r4_gate,
    decode_vec_gqa_batch_gate,
    decode_vec_gqa_batch_r2_gate,
    decode_vec_gqa_batch_r4,
    decode_vec_gqa_batch_r4_gate,
    merge_vec_gate,
    merge_vec_batch_gate,
    exl3_merge_gate_l2_rot,
    exl3_merge_batch_gate_l2_rot,
    decode_vec_batch_gate_l2_rot,
    swiglu_l2,
    exl3_rot_swiglu_rot,
    exl3_rot_swiglu_p1,
    exl3_rot_swiglu_p2,
    exl3_rot_slerp_rot,
    exl3_rot_slerp_rot_tap,
    enter0_l2_rot,
    leave_enter_rot,
    leave_l2_rot,
    scale_logits,
    argmax_f32,
    scale_argmax,
    sample_full,
    exl3_head_rot_f32,
    exl3_head_rot_argmax,
    decode_vec,
    decode_vec_gqa,
    decode_vec_gqa_r2,
    decode_vec_batch,
    decode_vec_gqa_batch_r2,
    merge_vec,
    merge_vec_batch,
    matvec_1,
    matvec_2,
    matvec_4,
    matvec_8,
    matvec_16,
    matvec_32,
};

const pipes = @import("metal_pipes.zig");

pub const Fp8HeadPipes = pipes.Fp8HeadPipes;
pub const Exl3NaxPipes = pipes.Exl3NaxPipes;
pub const Exl3M3Pipes = pipes.Exl3M3Pipes;
pub const SamplePipes = pipes.SamplePipes;
pub const isHighCoreDevice = pipes.isHighCoreDevice;
pub const exl3M3Source = pipes.exl3M3Source;
pub const exl3NaxSource = pipes.exl3NaxSource;
pub const nvfp4NaxSource = pipes.nvfp4NaxSource;
pub const glueSource = pipes.glueSource;
pub const dflash2Source = pipes.dflash2Source;
pub const attentionSource = pipes.attentionSource;
pub const max_taps = pipes.max_taps;

fn keepAll(_: []const u8, _: usize) bool {
    return false;
}

fn openQueue(device: mtl.Device) !mtl.Queue {
    if (!try @import("sys").environment.read(bool, "TF_METAL4", device.tensorUnits())) return device.queue();
    if (device.queue4()) |q| {
        std.log.info("dory metal: Metal 4 command queue", .{});
        return q;
    } else |_| std.log.warn("dory metal: TF_METAL4=1 but this Mac has no Metal 4 queue; Metal 3 it is", .{});
    return device.queue();
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: Config,
    sched: Schedule,
    batch_rows: usize,
    prompt_rows: usize,
    sliding_ring: usize,
    checkpoint: ck.Checkpoint,
    has_checkpoint: bool = false,
    weights: wts.Weights,
    glue: [glue_names.len]mtl.Pipeline,
    /// Prompt attention [0]=sliding, [1]=full; present when head_dim == 256.
    prompt_attn: ?[2]mtl.Pipeline = null,
    /// Split-KV prompt attention [0]=sliding, [1]=full (NAX GQA and Metal 3).
    prompt_attn_split: ?[2]?mtl.Pipeline = null,
    /// Chronological Split-KV prompt attention merge (NAX GQA and Metal 3).
    prompt_attn_merge: ?mtl.Pipeline = null,
    /// Fused NAX Split-KV prompt attention merge + gate + row L2 + o.suh rotation.
    prompt_attn_merge_gate_rot: ?mtl.Pipeline = null,
    /// Pre-M5 Metal 3 long-context 16-SG GQA-4 full-attention pipelines (single-pass and Split-KV).
    prompt_attn_gqa4: ?mtl.Pipeline = null,
    prompt_attn_gqa4_split: ?mtl.Pipeline = null,
    /// True when prompt_attn uses compact <= 8 KB Metal 3 kernels instead of NAX.
    prompt_attn_m3: bool = false,
    /// BF16 prompt GEMMs [m_whole][n_whole]; present when quant == .bf16 and dims are multiples of 256.
    gemm: ?[2][2]mtl.Pipeline = null,
    /// Core EXL3 linear projection pipelines; present when any sublayer uses EXL3 weights.
    exl3_pipes: ?exl3.Pipelines = null,
    /// Fast M5 NAX EXL3-K4 (mcg) pipelines; present on tensor-unit GPUs when any sublayer uses EXL3 weights.
    exl3_nax: ?Exl3NaxPipes = null,
    /// Fast pre-M5 (and non-K4/non-mcg) Metal 3 simdgroup_matrix EXL3 pipelines.
    exl3_m3: ?Exl3M3Pipes = null,
    /// 128x128 Block-FP8 LM head pipelines; present when lm_head is Block-FP8.
    fp8_head: ?Fp8HeadPipes = null,
    /// On-GPU keyed-Gumbel FP32 sampling pipelines (full, top-k<=64, rule_1024) for NAX folded FP32 heads.
    sample: ?SamplePipes = null,
    /// RoPE inverse frequencies [0]=sliding, [1]=full: fp32 [head_dim / 2].
    inv: [2]mtl.Buffer,
    /// Virtual step indices tapped into Scratch.taps for a DFlash2 drafter.
    tap_steps: [max_taps]u32 = @splat(0),
    taps: usize = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, loops: ?usize) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var c = try Config.read(gpa, io, dir);
        if (loops) |l| c = try c.withLoops(l);
        if (c.quant != .bf16 and c.quant != .exl3) return error.UnsupportedDoryMetalQuantization;

        const device = try mtl.Device.init();
        errdefer device.deinit();
        var ckpt = ck.Checkpoint.init(gpa);
        errdefer ckpt.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        for (files) |path| try ckpt.addFileSplit(device, path, "", null, keepAll);

        var weights = try wts.load(gpa, device, &ckpt, c);
        errdefer weights.deinit();
        return initBuilt(gpa, device, c, ckpt, true, weights);
    }

    /// Build a live Metal Model directly from a ref.Weights fixture (for ref.zig parity tests).
    pub fn fromRef(gpa: std.mem.Allocator, c: Config, rw: *const ref.Weights) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        errdefer device.deinit();
        var weights = try wts.fromRef(gpa, device, c, rw);
        errdefer weights.deinit();
        return initBuilt(gpa, device, c, ck.Checkpoint.init(gpa), false, weights);
    }

    /// Build a live Metal Model from pre-allocated Weights (takes ownership of `device` and `weights`).
    pub fn fromWeights(gpa: std.mem.Allocator, device: mtl.Device, c: Config, weights: wts.Weights) !*Model {
        return initBuilt(gpa, device, c, ck.Checkpoint.init(gpa), false, weights);
    }

    fn initBuilt(gpa: std.mem.Allocator, device: mtl.Device, c: Config, ckpt: ck.Checkpoint, has_ckpt: bool, weights: wts.Weights) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        m.device = device;
        m.config = c;
        m.sched = schedule.build(c);
        m.batch_rows = st.batchRowsFor(device);
        m.prompt_rows = if (mtl.ResidencySet.totalRam()) |ram| st.promptRowsForRam(ram) else st.promptRowsFor(device);
        m.sliding_ring = st.slidingRing(c.window, m.prompt_rows);
        m.checkpoint = ckpt;
        m.has_checkpoint = has_ckpt;
        m.weights = weights;
        m.prompt_attn = null;
        m.prompt_attn_split = null;
        m.prompt_attn_merge = null;
        m.prompt_attn_merge_gate_rot = null;
        m.prompt_attn_gqa4 = null;
        m.prompt_attn_gqa4_split = null;
        m.prompt_attn_m3 = !device.tensorUnits();
        m.gemm = null;
        m.exl3_pipes = null;
        m.exl3_nax = null;
        m.exl3_m3 = null;
        m.fp8_head = null;
        m.sample = null;
        m.tap_steps = @splat(0);
        m.taps = 0;

        m.queue = try openQueue(device);
        errdefer m.queue.deinit();

        {
            const src = try glueSource(gpa, c.head_dim);
            defer gpa.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.glue[0..made]) |p| p.deinit();
            for (glue_names, 0..) |name, i| {
                m.glue[i] = try mtl.Pipeline.init(device, lib, name, false);
                made += 1;
            }
        }
        errdefer for (m.glue) |p| p.deinit();

        if (c.head_dim == 256) {
            var pa: [2]mtl.Pipeline = undefined;
            var pa_sp: [2]?mtl.Pipeline = .{ null, null };
            var pa_mg: ?mtl.Pipeline = null;
            var pa_mg_gr: ?mtl.Pipeline = null;
            var pa_g4: ?mtl.Pipeline = null;
            var pa_g4_sp: ?mtl.Pipeline = null;
            var made: usize = 0;
            errdefer for (pa[0..made]) |p| p.deinit();
            errdefer for (pa_sp) |opt_p| if (opt_p) |p| p.deinit();
            errdefer if (pa_mg) |p| p.deinit();
            errdefer if (pa_mg_gr) |p| p.deinit();
            errdefer if (pa_g4) |p| p.deinit();
            errdefer if (pa_g4_sp) |p| p.deinit();
            const g_ratio = c.heads / c.kv_heads;
            const use_gqa_pa = device.tensorUnits() and g_ratio > 0 and g_ratio <= 32 and (32 % g_ratio == 0);
            for ([_]bool{ true, false }, 0..) |sliding, k| {
                const src = try attentionSource(device, gpa, c, m.sliding_ring, sliding);
                defer gpa.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                pa[k] = try mtl.Pipeline.init(device, lib, "dory_prompt_attention", false);
                made += 1;
                if (m.prompt_attn_m3) {
                    pa_sp[k] = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_split", false);
                    if (k == 0) pa_mg = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_merge", false);
                    if (k == 1 and c.heads == c.kv_heads * 4) {
                        pa_g4 = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_gqa4", false);
                        pa_g4_sp = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_gqa4_split", false);
                    }
                } else if (use_gqa_pa) {
                    pa_sp[k] = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_split", false);
                    if (!sliding) {
                        pa_mg = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_merge", false);
                        pa_mg_gr = try mtl.Pipeline.init(device, lib, "dory_prompt_attention_merge_gate_l2_rot", false);
                    }
                }
            }
            m.prompt_attn = pa;
            if (pa_sp[0] != null or pa_sp[1] != null) m.prompt_attn_split = pa_sp;
            m.prompt_attn_merge = pa_mg;
            m.prompt_attn_merge_gate_rot = pa_mg_gr;
            m.prompt_attn_gqa4 = pa_g4;
            m.prompt_attn_gqa4_split = pa_g4_sp;
        }
        errdefer {
            if (m.prompt_attn_gqa4_split) |p| p.deinit();
            if (m.prompt_attn_gqa4) |p| p.deinit();
            if (m.prompt_attn_merge_gate_rot) |p| p.deinit();
            if (m.prompt_attn_merge) |p| p.deinit();
            if (m.prompt_attn_split) |pa| for (pa) |opt_p| if (opt_p) |p| p.deinit();
            if (m.prompt_attn) |pa| for (pa) |p| p.deinit();
        }

        if (c.quant == .bf16 and c.hidden % 256 == 0 and c.qDim() % 256 == 0 and c.kvDim() % 256 == 0 and c.intermediate % 256 == 0) {
            const body = try frags.source(device, gpa, ks.spark25_gemm);
            defer gpa.free(body);
            const lib = try mtl.Library.fromSource(device, body, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var g: [2][2]mtl.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (0..made) |i| g[i / 2][i % 2].deinit();
            for (0..4) |i| {
                var nm: [16]u8 = undefined;
                const full = try std.fmt.bufPrintSentinel(&nm, "sp_gemm_{d}{d}", .{ i / 2, i % 2 }, 0);
                g[i / 2][i % 2] = try mtl.Pipeline.init(device, lib, full, false);
                made += 1;
            }
            m.gemm = g;
        }
        errdefer if (m.gemm) |g| for (g) |row| for (row) |p| p.deinit();

        // registered before the loads (all three start null), so a later load's failure frees the earlier owners
        errdefer if (m.exl3_pipes) |*ep| ep.deinit();
        errdefer if (m.exl3_nax) |*en| en.deinit();
        errdefer if (m.exl3_m3) |*em| em.deinit();
        if (m.weights.hasExl3Linear()) {
            m.exl3_pipes = try exl3.Pipelines.load(device);
            if (device.tensorUnits()) {
                m.exl3_nax = try Exl3NaxPipes.load(gpa, device);
            }
            if (m.weights.needsExl3M3(device.tensorUnits())) {
                m.exl3_m3 = try Exl3M3Pipes.load(gpa, device);
            }
        }

        if (m.weights.head == .fp8) {
            m.fp8_head = try Fp8HeadPipes.load(device);
        }
        errdefer if (m.fp8_head) |*fp| fp.deinit();

        m.sample = SamplePipes.load(device) catch null;
        errdefer if (m.sample) |*sp| sp.deinit();

        const half = c.head_dim / 2;
        var inv_made: usize = 0;
        errdefer for (m.inv[0..inv_made]) |b| b.deinit();
        for ([_]f64{ c.theta_sliding, c.theta_full }, 0..) |theta, k| {
            m.inv[k] = try device.buffer(@max(half * 4, 16), mtl.ResourceOptions.shared);
            inv_made += 1;
            core.rope_freq.inverseFrequencies(theta, c.head_dim, m.inv[k].slice(f32, half));
        }

        return m;
    }

    pub fn setTaps(m: *Model, steps: []const u32) !void {
        if (steps.len == 0 or steps.len > max_taps) return error.BadDoryTaps;
        for (steps, 0..) |step_idx, i| {
            if (step_idx >= m.sched.len) return error.BadDoryTaps;
            m.tap_steps[i] = step_idx;
        }
        m.taps = steps.len;
    }

    pub fn pipe(m: *const Model, g: Glue) mtl.Pipeline {
        return m.glue[@backingInt(g)];
    }

    pub fn residentBytes(m: *const Model) u64 {
        var total: u64 = m.weights.owned_bytes + m.inv[0].length() + m.inv[1].length();
        if (m.exl3_pipes) |ep| total += ep.lut.length();
        if (m.exl3_m3) |em| total += em.lut.length();
        if (m.has_checkpoint) total += m.checkpoint.residentBytes();
        return total;
    }

    fn exl3MatNaxEligible(mat: exl3.Matrix) bool {
        return Exl3NaxPipes.bitsIndex(mat.width.halves) != null and
            mat.codebook == .mcg and
            mat.suh_format == .f16 and
            mat.svh_format == .f16 and
            mat.bias == null and
            (mat.trellis.offset % 4 == 0) and
            (mat.nStride() % 4 == 0) and
            ((mat.kStride() catch return false) % 4 == 0);
    }

    fn exl3MatM3Eligible(mat: exl3.Matrix) bool {
        return mat.width.halves >= 4 and mat.width.halves <= 16 and
            (mat.width.halves % 2 == 0) and
            mat.suh_format == .f16 and
            mat.svh_format == .f16 and
            mat.bias == null and
            (mat.trellis.offset % 4 == 0) and
            (mat.n % 128 == 0) and
            (mat.k % 128 == 0);
    }

    /// True when every sublayer runs fused EXL3 without touching the unfused BF16 buffers.
    pub fn allFusedExl3(m: *const Model) bool {
        if (m.exl3_nax == null and m.exl3_m3 == null) return false;
        const c = m.config;
        if (c.head_dim != 256 or c.hidden > 4096 or c.qDim() > 4096 or c.intermediate > 7168) return false;
        for (m.weights.subs) |sub| switch (sub) {
            .attn => |a| {
                if (!a.shared_qkvg_suh) return false;
                if (a.q != .exl3 or a.k != .exl3 or a.v != .exl3 or a.g != .exl3 or a.o != .exl3) return false;
                const ok_nax = m.exl3_nax != null and
                    exl3MatNaxEligible(a.q.exl3) and exl3MatNaxEligible(a.k.exl3) and
                    exl3MatNaxEligible(a.v.exl3) and exl3MatNaxEligible(a.g.exl3) and
                    exl3MatNaxEligible(a.o.exl3);
                const ok_m3 = m.exl3_m3 != null and
                    exl3MatM3Eligible(a.q.exl3) and exl3MatM3Eligible(a.k.exl3) and
                    exl3MatM3Eligible(a.v.exl3) and exl3MatM3Eligible(a.g.exl3) and
                    exl3MatM3Eligible(a.o.exl3);
                if (!ok_nax and !ok_m3) return false;
            },
            .mlp => |pl| {
                if (!pl.shared_gu_suh) return false;
                if (pl.gate != .exl3 or pl.up != .exl3 or pl.down != .exl3) return false;
                const ok_nax = m.exl3_nax != null and
                    exl3MatNaxEligible(pl.gate.exl3) and exl3MatNaxEligible(pl.up.exl3) and
                    exl3MatNaxEligible(pl.down.exl3);
                const ok_m3 = m.exl3_m3 != null and
                    exl3MatM3Eligible(pl.gate.exl3) and exl3MatM3Eligible(pl.up.exl3) and
                    exl3MatM3Eligible(pl.down.exl3);
                if (!ok_nax and !ok_m3) return false;
            },
        };
        return true;
    }

    /// True when `encodeHeadLogits` writes unscaled BF16 `raw_logits` for `tf_dory_sample_full`.
    pub fn headWritesRawBf16(m: *const Model) bool {
        return switch (m.weights.head) {
            .exl3 => |eh| !(m.exl3_nax != null and exl3MatNaxEligible(eh.matrix)),
            else => true,
        };
    }

    pub fn exl3HeadScratchBytes(m: *const Model, logits_rows: usize) usize {
        if (m.weights.head != .exl3 or logits_rows == 0) return 0;
        const c = m.config;
        return exl3.scratchBytes(c.hidden, c.vocab, logits_rows) catch 0;
    }

    pub fn exl3ScratchBytesFor(m: *const Model, rows: usize, logits_rows: usize) usize {
        if (m.exl3_pipes == null or rows == 0) return 0;
        const c = m.config;
        const d = c.hidden;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const inter = c.intermediate;
        const shapes = [_][2]usize{ .{ d, qd }, .{ d, kvd }, .{ qd, d }, .{ d, inter }, .{ inter, d } };
        var need: usize = 0;
        for (shapes) |sh| {
            const sb = exl3.scratchBytes(sh[0], sh[1], rows) catch 0;
            if (sb > need) need = sb;
        }
        if (m.exl3_nax != null or m.exl3_m3 != null) {
            const rot_q = exl3.rotatedBytes(@max(d, qd), rows) catch 0;
            const rot_i = exl3.rotatedBytes(@max(d, inter), rows) catch 0;
            const qkvg_sums = rows * (2 * qd + 2 * kvd) * 4;
            const gu_sums = rows * (2 * inter) * 4;
            const sk4_rows: usize = @min(rows, st.max_batch_rows);
            const sk4_sums: usize = sk4_rows * 4 * d * 4;
            const out_sums: usize = @max(sk4_sums, rows * d * 4);
            const deq_w: usize = if (m.exl3_nax != null and rows > 256) @max(qd * d, inter * d) * 2 else 0;
            need = @max(need, rot_q + qkvg_sums + deq_w);
            need = @max(need, rot_i + gu_sums + deq_w);
            need = @max(need, @max(rot_q, rot_i) + out_sums + deq_w);
            if (m.exl3_m3) |em| if (em.high_core) {
                const sk_r: usize = @min(rows, @as(usize, 64));
                const rot_q_sk = exl3.rotatedBytes(@max(d, qd), sk_r) catch 0;
                const rot_i_sk = exl3.rotatedBytes(@max(d, inter), sk_r) catch 0;
                need = @max(need, rot_q_sk + sk_r * 2 * (2 * qd + 2 * kvd) * 4);
                need = @max(need, rot_i_sk + sk_r * 2 * (2 * inter) * 4);
                need = @max(need, @max(rot_q_sk, rot_i_sk) + sk_r * 4 * d * 4);
            };
        }
        if (logits_rows > 0) {
            need = @max(need, m.exl3HeadScratchBytes(logits_rows));
        }
        return need;
    }

    pub fn exl3ScratchBytes(m: *const Model, rows: usize) usize {
        return m.exl3ScratchBytesFor(rows, rows);
    }

    pub fn deinit(m: *Model) void {
        for (m.inv) |b| b.deinit();
        if (m.sample) |*sp| sp.deinit();
        if (m.fp8_head) |*fp| fp.deinit();
        if (m.exl3_m3) |*em| em.deinit();
        if (m.exl3_nax) |*en| en.deinit();
        if (m.exl3_pipes) |*ep| ep.deinit();
        if (m.gemm) |g| for (g) |row| for (row) |p| p.deinit();
        if (m.prompt_attn_gqa4_split) |p| p.deinit();
        if (m.prompt_attn_gqa4) |p| p.deinit();
        if (m.prompt_attn_merge_gate_rot) |p| p.deinit();
        if (m.prompt_attn_merge) |p| p.deinit();
        if (m.prompt_attn_split) |pa| for (pa) |opt_p| if (opt_p) |p| p.deinit();
        if (m.prompt_attn) |pa| for (pa) |p| p.deinit();
        for (m.glue) |p| p.deinit();
        m.weights.deinit();
        if (m.has_checkpoint) m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};
