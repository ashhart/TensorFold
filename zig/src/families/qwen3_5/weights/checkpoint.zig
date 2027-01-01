//! A Qwen3.5 / Qwen3.6 checkpoint on the host: the Python ROCm loader's tensor names, fallbacks and conversions.

const std = @import("std");
const config = @import("config.zig");
const table = @import("table.zig");
const host = @import("host.zig");
const projection = @import("projection.zig");
const experts = @import("core").quant.experts;

const Tensor = table.Tensor;
const Table = table.Table;
/// The text tower's key prefix, as the MLX conversions name it.
pub const prefix = "language_model.model.";

/// Where a checkpoint keeps the text tower and the output head: an MLX conversion's names or HF's own.
pub const Names = struct {
    text: []const u8,
    head: []const u8,

    pub const mlx: Names = .{ .text = prefix, .head = "language_model.lm_head" };
    pub const hf: Names = .{ .text = "model.language_model.", .head = "lm_head" };
    pub const minicpmo: Names = .{ .text = "llm.model.", .head = "llm.lm_head" };

    /// HF's names when the table holds HF's embedding, MiniCPM-o's when it holds llm.model.*, else MLX's.
    pub fn of(t: *const Table) Names {
        if (t.has(hf.text ++ "embed_tokens.weight")) return hf;
        if (t.has(minicpmo.text ++ "embed_tokens.weight")) return minicpmo;
        return mlx;
    }

    /// Why these names cannot go with the format: HF's and MiniCPM-o's checkpoints are bf16; MLX's carry the 1.
    pub fn refusal(n: Names, bf16: bool) ?[]const u8 {
        const raw_bf16 = std.mem.eql(u8, n.text, hf.text) or std.mem.eql(u8, n.text, minicpmo.text);
        if (bf16 == raw_bf16) return null;
        if (bf16) return "a bf16 checkpoint carries HF's names (model.language_model.*); an MLX one's norms already hold 1 + w";
        return "HF's names (model.language_model.*) are read only from an unquantized bf16 checkpoint";
    }
};

/// Why a ModelOpt checkpoint is not read here, or null: its routed experts are a stack with one global scale an expert.
pub fn modelOptExpertsWhy(cfg: *const config.Config) ?[]const u8 {
    if (cfg.modelopt and cfg.spec.experts > 0) return "a ModelOpt checkpoint with routed experts is not read on this backend: its experts carry a global scale each";
    return null;
}

pub const Checkpoint = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    config: config.Config,
    files: table.Files,
    main: Table,
    names: Names,
    /// The single MTP source selection, shared with preflight's byte accounting; null when there is no head.
    mtp_source: ?table.MtpSource,

    /// Reads config.json and maps the model's own safetensors files.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checkpoint {
        var cfg = try config.Config.read(gpa, io, dir);
        errdefer cfg.deinit();
        if (modelOptExpertsWhy(&cfg)) |why| {
            std.log.err("{s}", .{why});
            return error.UnsupportedQuantization;
        }
        const bf16 = cfg.quant == .bf16;
        // a bf16 checkpoint's own shards are the index's: side files (a joint head) stay out of the table
        var files = try if (bf16) table.Files.indexed(gpa, io, dir, cfg.modelopt) else table.Files.list(gpa, io, dir);
        errdefer files.deinit();
        if (files.model.len == 0) return error.NoSafetensors;
        var main = try Table.open(gpa, io, files.model, "", cfg.quant);
        errdefer main.close(io);
        main.modelopt = cfg.modelopt;
        const names = Names.of(&main);
        if (names.refusal(bf16)) |why| {
            std.log.err("{s}", .{why});
            return error.UnexpectedTensor;
        }
        // ModelOpt stores FP8 and NVFP4 tensors beside bf16 ones; the loader reads both as stored.
        if (bf16 and !cfg.modelopt) if (mixed(&main, names)) |key| {
            std.log.err("{s}: {t} in a bf16 checkpoint, whose text tensors are all BF16", .{ key, (main.peek(key) orelse unreachable).dtype });
            return error.UnexpectedTensor;
        };
        // one selection, from one presence test: preflight calls the same function for its byte count
        const mtp_source = try files.mtpSource(gpa, io);
        return .{ .gpa = gpa, .io = io, .config = cfg, .files = files, .main = main, .names = names, .mtp_source = mtp_source };
    }

    pub fn close(c: *Checkpoint) void {
        c.main.close(c.io);
        c.files.deinit();
        c.config.deinit();
        c.* = undefined;
    }

    pub fn spec(c: *const Checkpoint) config.Spec {
        return c.config.spec;
    }

    /// The text tower's tensor `name` under the checkpoint's own prefix.
    fn text(c: *const Checkpoint, buf: []u8, name: []const u8) []const u8 {
        return projection.join(buf, &.{ c.names.text, name });
    }

    /// The embedding, MLX affine words or a float table the row gather reads; `a` holds any converted tables.
    pub fn embed(c: *const Checkpoint, a: std.mem.Allocator) !host.Projection {
        var buf: [96]u8 = undefined;
        const p = try projection.projection(a, &c.main, c.text(&buf, "embed_tokens"));
        if (p.rows() != c.spec().vocab) return error.UnexpectedTensor;
        return p;
    }

    pub fn finalNorm(c: *const Checkpoint, a: std.mem.Allocator) !Tensor {
        var buf: [96]u8 = undefined;
        return norm(a, &c.main, c.text(&buf, "norm.weight"));
    }

    /// The output head, or null when it is the embedding (`tie_word_embeddings`).
    pub fn head(c: *const Checkpoint, a: std.mem.Allocator) !?host.Projection {
        if (c.config.tied) return null;
        const p = try projection.projection(a, &c.main, c.names.head);
        if (p.rows() != c.spec().vocab) return error.UnexpectedTensor;
        return p;
    }

    /// Drops the mapped pages of layer `index` once it is uploaded (null: the embedding, norm and head).
    pub fn release(c: *const Checkpoint, index: ?usize) void {
        var buf: [128]u8 = undefined;
        if (index) |i| {
            var name: [32]u8 = undefined;
            c.main.release(c.text(&buf, std.fmt.bufPrint(&name, "layers.{d}.", .{i}) catch return));
        } else {
            c.main.release(c.text(&buf, "embed_tokens"));
            c.main.release(c.text(&buf, "norm."));
            c.main.release(c.names.head);
        }
        // Windows has no per-range advice: one trim of the process's set after the step, not one per tensor
        @import("sys").working_set.release();
    }

    /// Layer `index`, read and converted; free it with `deinit`.
    pub fn layer(c: *const Checkpoint, index: usize) !host.Layer {
        const s = c.spec();
        if (index >= s.n_layers) return error.InvalidModel;
        var arena: std.heap.ArenaAllocator = .init(c.gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const t = &c.main;
        var name: [128]u8 = undefined;
        const base = std.fmt.bufPrint(&name, "{s}layers.{d}.", .{ c.names.text, index }) catch unreachable;
        var scratch: [160]u8 = undefined;
        const input_norm = try norm(a, t, projection.join(&scratch, &.{ base, "input_layernorm.weight" }));
        const post_norm = try norm(a, t, projection.join(&scratch, &.{ base, "post_attention_layernorm.weight" }));
        const mlp = try readMlp(a, t, projection.join(&scratch, &.{ base, "mlp." }), s);
        if (s.full(index)) {
            const attn = projection.join(&scratch, &.{ base, "self_attn." });
            const body: host.Body = .{ .full = .{
                .input_norm = input_norm,
                .post_norm = post_norm,
                .q = try sub(a, t, attn, "q_proj"),
                .k = try sub(a, t, attn, "k_proj"),
                .v = try sub(a, t, attn, "v_proj"),
                .o = try sub(a, t, attn, "o_proj"),
                .q_norm = try subNorm(a, t, attn, "q_norm.weight"),
                .k_norm = try subNorm(a, t, attn, "k_norm.weight"),
                .mlp = mlp,
            } };
            return .{ .arena = arena, .body = body };
        }
        const lin = projection.join(&scratch, &.{ base, "linear_attn." });
        // the arena is copied into the result last: allocations made after the copy would be lost
        const body: host.Body = .{ .linear = .{
            .input_norm = input_norm,
            .post_norm = post_norm,
            .qkv = try sub(a, t, lin, "in_proj_qkv"),
            .z = try sub(a, t, lin, "in_proj_z"),
            .a = try sub(a, t, lin, "in_proj_a"),
            .b = try sub(a, t, lin, "in_proj_b"),
            .conv = try subConv(a, t, lin),
            .a_log = try subFloat(a, t, lin, "A_log"),
            .dt_bias = try subFloat(a, t, lin, "dt_bias"),
            .gnorm = try subFloat(a, t, lin, "norm.weight"),
            .out = try sub(a, t, lin, "out_proj"),
            .mlp = mlp,
        } };
        return .{ .arena = arena, .body = body };
    }

    /// The MTP layer from an MTP side file or the model's own shards; null when absent.
    pub fn mtp(c: *const Checkpoint) !?host.Mtp {
        if (c.config.quant == .bf16 and !c.config.modelopt) {
            if (c.spec().mtp_layers > 0) {
                std.log.err("a bf16 checkpoint's MTP head is not read: its config declares {d} MTP layers", .{c.spec().mtp_layers});
                return error.UnexpectedTensor;
            }
        }
        // The source was selected in `open`; preflight selects the same one for `deviceBytes`.
        const source = c.mtp_source orelse return null;
        var opened: ?Table = null;
        errdefer if (opened) |*o| o.close(c.io);
        var t: *const Table = &c.main;
        if (!source.main) {
            var cand = try Table.open(c.gpa, c.io, source.paths, "language_model.", c.config.quant);
            cand.modelopt = c.config.modelopt;
            // `mtpSource` chose these files for a first norm; a table without one is not the head it chose
            if (!cand.hasMtpNorm()) {
                cand.close(c.io);
                return error.MtpHeadWithoutNorm;
            }
            opened = cand;
            t = &opened.?;
        }
        var arena: std.heap.ArenaAllocator = .init(c.gpa);
        errdefer arena.deinit();
        var m = try readMtp(arena.allocator(), t, c.spec());
        m.arena = arena;
        m.owned = opened;
        m.io = c.io;
        if (!source.main) {
            c.main.skip("mtp.");
            c.main.skip("language_model.mtp.");
        }
        if (source.side) if (opened) |*o| if (o.unused() != 0) return error.UnusedQwen35Tensors;
        return m;
    }

    /// Leftover main-table tensors once the vision tower, a tied head and a side-file MTP are scoped out.
    pub fn unused(c: *const Checkpoint) usize {
        if (c.config.tied) c.main.skip(c.names.head);
        c.main.skip("model.visual."); // the image tower's own reader (openModelPrefix) takes these
        c.main.skip("vision_tower.");
        for (@import("checkpoint_config").minicpmo.non_text_prefixes) |p| c.main.skip(p);
        return c.main.unused();
    }
};

fn sub(a: std.mem.Allocator, t: *const Table, base: []const u8, name: []const u8) !host.Projection {
    var buf: [192]u8 = undefined;
    return projection.projection(a, t, projection.join(&buf, &.{ base, name }));
}

fn subFloat(a: std.mem.Allocator, t: *const Table, base: []const u8, name: []const u8) !Tensor {
    var buf: [192]u8 = undefined;
    return projection.float(a, t, projection.join(&buf, &.{ base, name }));
}

/// A trunk RMS weight by its role: torch's `1 + w` in a bf16 checkpoint (stored centred), else as stored.
fn norm(a: std.mem.Allocator, t: *const Table, key: []const u8) !Tensor {
    return if (t.quant == .bf16) projection.centred(a, t, key) else projection.float(a, t, key);
}

fn subNorm(a: std.mem.Allocator, t: *const Table, base: []const u8, name: []const u8) !Tensor {
    var buf: [192]u8 = undefined;
    return norm(a, t, projection.join(&buf, &.{ base, name }));
}

/// The first text tensor or head tensor that is not BF16 (a bf16 checkpoint refuses it by name), else null.
pub fn mixed(t: *const Table, names: Names) ?[]const u8 {
    var it = t.keys();
    while (it.next()) |k| {
        const key = k.*;
        const head = std.mem.startsWith(u8, key, names.head) and key.len > names.head.len and key[names.head.len] == '.';
        if (!std.mem.startsWith(u8, key, names.text) and !head) continue;
        const w = t.peek(key) orelse return key;
        if (w.dtype != .bf16) return key;
    }
    return null;
}

fn subConv(a: std.mem.Allocator, t: *const Table, base: []const u8) !Tensor {
    var buf: [192]u8 = undefined;
    return projection.conv(a, t, projection.join(&buf, &.{ base, "conv1d.weight" }));
}

/// A layer's routed experts, refusing one whose shared expert runs beside the stack: this bridge stacks it in `fused`.
fn expertStack(a: std.mem.Allocator, t: *const Table, mlp: []const u8, s: config.Spec) !host.Routed {
    const r = try experts.routed(a, t, mlp, .{ .experts = s.experts, .hidden = s.hidden, .top_k = s.top_k });
    if (r.experts.separate != null) {
        std.log.warn("{s}: a shared expert beside the routed stack is unsupported here", .{mlp});
        return error.UnexpectedTensor; // this bridge stacks the shared expert
    }
    return r;
}

/// The routed MLP when the config has experts, else gate, up and down.
fn readMlp(a: std.mem.Allocator, t: *const Table, mlp: []const u8, s: config.Spec) !host.Mlp {
    if (s.experts != 0) return .{ .routed = try expertStack(a, t, mlp, s) };
    return .{ .dense = .{
        .gate = try sub(a, t, mlp, "gate_proj"),
        .up = try sub(a, t, mlp, "up_proj"),
        .down = try sub(a, t, mlp, "down_proj"),
    } };
}

/// The head's tensors under `mtp.`: the Qwen3 shape (`pre_fc_norm_embedding`) or the Flash Next one (`norm_e`).
fn readMtp(a: std.mem.Allocator, t: *const Table, s: config.Spec) !host.Mtp {
    const head: ?host.Projection = if (t.has("mtp.head_proj.weight")) try projection.projection(a, t, "mtp.head_proj") else null;
    if (!t.has("mtp.pre_fc_norm_embedding.weight")) {
        return .{
            .arena = undefined,
            .io = undefined,
            .fc_e_norm = try projection.float(a, t, "mtp.norm_e.weight"),
            .fc_h_norm = try projection.float(a, t, "mtp.norm_h.weight"),
            .fc_e = try projection.projection(a, t, "mtp.fc_e"),
            .fc_h = try projection.projection(a, t, "mtp.fc_h"),
            .q_norm = try projection.float(a, t, "mtp.q_norm.weight"),
            .k_norm = try projection.float(a, t, "mtp.k_norm.weight"),
            .q = try projection.projection(a, t, "mtp.q_proj"),
            .k = try projection.projection(a, t, "mtp.k_proj"),
            .v = try projection.projection(a, t, "mtp.v_proj"),
            .o = try projection.projection(a, t, "mtp.o_proj"),
            .final_norm = try projection.float(a, t, "mtp.final_norm.weight"),
            .head = head,
            .input_norm = null,
            .post_norm = null,
            .mlp = null,
            .gated = false,
        };
    }
    const layer = "mtp.layers.0.";
    const attn = layer ++ "self_attn.";
    const mlp = layer ++ "mlp.";
    const halves = try projection.halves(a, try projection.projection(a, t, "mtp.fc"));
    const routed = t.has(mlp ++ "switch_mlp.up_proj.weight") or t.has(mlp ++ "switch_mlp.up_proj.qweight");
    var m: host.Mtp = .{
        .arena = undefined,
        .io = undefined,
        .fc_e_norm = try projection.float(a, t, "mtp.pre_fc_norm_embedding.weight"),
        .fc_h_norm = try projection.float(a, t, "mtp.pre_fc_norm_hidden.weight"),
        .fc_e = halves[0],
        .fc_h = halves[1],
        .q_norm = try projection.float(a, t, attn ++ "q_norm.weight"),
        .k_norm = try projection.float(a, t, attn ++ "k_norm.weight"),
        .q = try projection.projection(a, t, attn ++ "q_proj"),
        .k = try projection.projection(a, t, attn ++ "k_proj"),
        .v = try projection.projection(a, t, attn ++ "v_proj"),
        .o = try projection.projection(a, t, attn ++ "o_proj"),
        .final_norm = try projection.float(a, t, "mtp.norm.weight"),
        .head = head,
        .input_norm = try projection.float(a, t, layer ++ "input_layernorm.weight"),
        .post_norm = try projection.float(a, t, layer ++ "post_attention_layernorm.weight"),
        .mlp = if (routed) .{ .routed = try expertStack(a, t, mlp, s) } else .{ .dense = .{
            .gate = try projection.projection(a, t, mlp ++ "gate_proj"),
            .up = try projection.projection(a, t, mlp ++ "up_proj"),
            .down = try projection.projection(a, t, mlp ++ "down_proj"),
        } },
        .gated = true,
    };
    try uncenter(a, &m);
    return m;
}

/// Norms averaging under 0.5 are zero-centered (mlx-serve bakes only the trunk's `1 + w`): add the 1.
fn uncenter(a: std.mem.Allocator, m: *host.Mtp) !void {
    const norms = [_]*Tensor{ &m.fc_e_norm, &m.fc_h_norm, &m.q_norm, &m.k_norm, &m.final_norm, &m.input_norm.?, &m.post_norm.? };
    var sum: f64 = 0;
    var n: usize = 0;
    for (norms) |t| for (std.mem.bytesAsSlice(f32, t.bytes)) |w| {
        sum += w;
        n += 1;
    };
    if (sum >= 0.5 * @as(f64, @floatFromInt(n))) return;
    for (norms) |t| {
        const out = try a.alloc(f32, t.numel());
        for (out, std.mem.bytesAsSlice(f32, t.bytes)) |*o, w| o.* = w + 1;
        t.bytes = std.mem.sliceAsBytes(out);
    }
}
