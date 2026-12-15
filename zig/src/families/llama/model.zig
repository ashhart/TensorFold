//! A native Llama model on Metal: config, the checkpoint in Metal buffers, its matrices and every pipeline it runs.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const cfg = @import("config.zig");
const ck = @import("../../core/checkpoint_metal.zig");
const mv = @import("../../core/bf16_matvec.zig");
const shards = @import("../../core/checkpoint.zig");
const frags = @import("../../core/frags.zig");
const tfq5_metal = @import("../../core/tfq5_metal.zig");
const tfq5_store = @import("../../core/tfq5_metal_store.zig");
const rows = @import("../../core/row_projection.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const weights = @import("weights.zig");
const contracts = @import("contracts.zig");

pub const glue_names = [_][:0]const u8{ "ll_embed", "ll_norm", "ll_add", "ll_add_norm", "ll_prep", "ll_silu_gu", "ll_decode_vec", "ll_merge_vec", "ll_argmax", "ll_matvec_1", "ll_matvec_1_o2", "ll_matvec_1_o4", "ll_matvec_1_o8", "ll_matvec_2", "ll_matvec_4", "ll_matvec_8", "ll_matvec_16", "ll_matvec_32", "ll_q4_matvec_1", "ll_q4_matvec_2", "ll_q4_matvec_4", "ll_q4_matvec_8", "ll_q4_matvec_16", "ll_q4_matvec_32", "ll_q4_dequant", "ll_add_qkv_bias", "ll_embed_affine" };
pub const Glue = enum { embed, norm, add, add_norm, prep, silu_gu, decode_vec, merge_vec, argmax, matvec_1, matvec_1_o2, matvec_1_o4, matvec_1_o8, matvec_2, matvec_4, matvec_8, matvec_16, matvec_32, q4_matvec_1, q4_matvec_2, q4_matvec_4, q4_matvec_8, q4_matvec_16, q4_matvec_32, q4_dequant, add_qkv_bias, embed_affine };

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ck.Checkpoint,
    weights: weights.Weights,
    glue: [glue_names.len]mtl.Pipeline,
    matvec_outputs: mv.Count,
    /// Prompt attention on the tensor units (none for row prompts); decode attention is glue's ll_decode_vec.
    prompt_attn: ?mtl.Pipeline,
    /// A sampled step's keyed draw over the whole vocabulary (host twin: lanes' gpu_full).
    sample_full: mtl.Pipeline,
    /// Prompt chunks' bf16 GEMM on the tensor units, by whole M and N tiles (none for row prompts).
    gemm: ?[2][2]mtl.Pipeline,
    /// RoPE's inverse frequencies: fp32 [head_dim / 2].
    inv: mtl.Buffer,
    /// The queue is another model's (a drafter's commands behind the served model's, in its residency set).
    shared_queue: bool,
    /// Qwen3 embeddings alone normalize each projected Q and K head before RoPE.
    head_norm: ?mtl.Pipeline = null,
    /// Optional TFQ5 `.tffp5` shard store and Metal pipelines when serving a TFQ5 checkpoint.
    tfq5_store: ?tfq5_store.Tfp5MetalStore = null,
    tfq5_pipes: ?tfq5_metal.Pipelines = null,
    /// An MLX checkpoint's projections: the shared row kernels a window, affine_mm at its width a prompt chunk.
    rows: ?rows.Pipelines,
    mm: ?affine_mm.Pipes,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        return loadOn(gpa, io, dir, null);
    }

    /// As `load`, on `queue` when given (the model then never releases it).
    pub fn loadOn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, queue: ?mtl.Queue) !*Model {
        return loadPrepared(gpa, io, dir, try cfg.Config.read(gpa, io, dir), queue, weights.load);
    }

    /// The same dense forward, with a family-validated geometry and checkpoint reader.
    pub fn loadPrepared(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, config: cfg.Config, queue: ?mtl.Queue, comptime read_weights: anytype) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.config = config;
        m.matvec_outputs = try mv.readCount();
        m.head_norm = null;
        m.tfq5_store = null;
        m.tfq5_pipes = null;
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        // prompt chunks' GEMM and attention run on Metal 4 tensor units (an M5 or later), unless prompts take rows
        if (!config.row_prompts and !contracts.available(m.device)) return error.LlamaNeedsTensorUnits;
        m.shared_queue = queue != null;
        m.queue = queue orelse try m.device.queue();
        errdefer if (!m.shared_queue) m.queue.deinit();
        m.checkpoint = ck.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        const files = shards.shardFiles(gpa, io, dir) catch |err| blk: {
            if (config.weights != .tfq5 or err != error.NoSafetensors) return err;
            break :blk try anySafetensors(gpa, io, dir);
        };
        defer shards.freeShardFiles(gpa, files);
        for (files) |path| try m.checkpoint.addFile(m.device, path, "");
        if (config.weights == .tfq5) {
            m.tfq5_store = try tfq5_store.Tfp5MetalStore.loadDir(gpa, io, m.device, dir);
            m.tfq5_pipes = try tfq5_metal.Pipelines.load(gpa, m.device);
            m.weights = try weights.loadTfq5(gpa, &m.checkpoint, &m.tfq5_store.?, &m.config);
        } else {
            m.weights = try read_weights(gpa, &m.checkpoint, &m.config);
        }
        errdefer {
            m.weights.deinit(gpa);
            if (m.tfq5_pipes) |*p| p.deinit();
            if (m.tfq5_store) |*s| s.deinit();
        }
        {
            const src = try contracts.glueSource(gpa);
            defer gpa.free(src);
            const lib = try mtl.Library.fromSource(m.device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.glue[0..made]) |p| p.deinit();
            for (glue_names, 0..) |n, i| {
                m.glue[i] = try mtl.Pipeline.init(m.device, lib, n, false);
                made += 1;
            }
        }
        errdefer for (m.glue) |p| p.deinit();
        m.prompt_attn = null;
        if (!config.row_prompts) {
            const src = try contracts.attentionSourceHeads(m.device, gpa, m.config.heads, m.config.kv_heads);
            defer gpa.free(src);
            const lib = try mtl.Library.fromSource(m.device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            m.prompt_attn = try mtl.Pipeline.init(m.device, lib, "ll_prompt_attention", false);
        }
        errdefer if (m.prompt_attn) |p| p.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, ks.nemotron_sample, mtl.CompileOptions.mlx());
            defer lib.deinit();
            m.sample_full = try mtl.Pipeline.init(m.device, lib, "tf_sample_full", false);
        }
        errdefer m.sample_full.deinit();
        m.gemm = null;
        if (!config.row_prompts) {
            const body = try contracts.gemmSource(m.device, gpa);
            defer gpa.free(body);
            const lib = try mtl.Library.fromSource(m.device, body, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var gemm: [2][2]mtl.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (0..made) |i| gemm[i / 2][i % 2].deinit();
            for (0..4) |i| {
                var nm: [16]u8 = undefined;
                const full = try std.fmt.bufPrintSentinel(&nm, "ll_gemm_{d}{d}", .{ i / 2, i % 2 }, 0);
                gemm[i / 2][i % 2] = try mtl.Pipeline.init(m.device, lib, full, false);
                made += 1;
            }
            m.gemm = gemm;
        }
        errdefer if (m.gemm) |g| for (g) |row| for (row) |p| p.deinit();
        const phase_exact = try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false);
        const phase_words = if (phase_exact) cfg.head_dim / 2 + (config.context + @import("state.zig").prompt_rows) * cfg.head_dim else cfg.head_dim / 2;
        m.inv = try m.device.buffer(phase_words * 4, mtl.ResourceOptions.shared);
        errdefer m.inv.deinit();
        m.config.inverseFrequencies(m.inv.slice(f32, cfg.head_dim / 2));
        if (phase_exact) {
            if (config.context == 0) return error.BadRotaryPhase;
            const words = try @import("rope_freq").phase.tagged(gpa, config.context + @import("state.zig").prompt_rows, m.inv.slice(f32, cfg.head_dim / 2));
            defer gpa.free(words);
            @memcpy(m.inv.slice(f32, words.len), words);
        }
        try loadAffine(m, gpa);
        return m;
    }

    /// The shared MLX affine pipelines an MLX checkpoint's projections run (none for bf16 and int4).
    fn loadAffine(m: *Model, gpa: std.mem.Allocator) !void {
        m.rows = null;
        m.mm = null;
        const width = m.config.weights.mlx() orelse return;
        var r = try rows.Pipelines.load(m.device);
        errdefer r.deinit();
        const text = try affine_mm.source(m.device, gpa, .{ .bits = width.bits, .group = width.group });
        defer gpa.free(text);
        const lib = try mtl.Library.fromSource(m.device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: affine_mm.Pipes = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (affine_mm.names, 0..) |n, i| {
            pipes[i] = try mtl.Pipeline.init(m.device, lib, n, false);
            made += 1;
        }
        m.rows = r;
        m.mm = pipes;
    }

    pub fn pipe(m: *const Model, g: Glue) mtl.Pipeline {
        return m.glue[@backingInt(g)];
    }

    pub fn residentBytes(m: *const Model) u64 {
        return m.checkpoint.residentBytes() + if (m.tfq5_store) |*s| s.bytes else 0;
    }

    pub fn deinit(m: *Model) void {
        if (m.head_norm) |p| p.deinit();
        if (m.mm) |pipes| for (pipes) |p| p.deinit();
        if (m.rows) |*r| r.deinit();
        m.inv.deinit();
        if (m.gemm) |g| for (g) |row| for (row) |p| p.deinit();
        m.sample_full.deinit();
        if (m.prompt_attn) |p| p.deinit();
        for (m.glue) |p| p.deinit();
        m.weights.deinit(m.gpa);
        if (m.tfq5_pipes) |*p| p.deinit();
        if (m.tfq5_store) |*s| s.deinit();
        m.checkpoint.deinit();
        if (!m.shared_queue) m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};

fn anySafetensors(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![][:0]u8 {
    var names: std.ArrayList([:0]u8) = .empty;
    errdefer {
        for (names.items) |n| gpa.free(n);
        names.deinit(gpa);
    }
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        try names.append(gpa, try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, e.name }, 0));
    }
    if (names.items.len == 0) return error.NoSafetensors;
    return names.toOwnedSlice(gpa);
}
