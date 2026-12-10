//! Bind the selected Gemma EXLR8 profile, recorded BF16 matrices and tied vocabulary without re-quantization.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
const ex = @import("cuda_exlr8.zig");
const weights = @import("cuda_weights.zig");
const B = struct {
    w: *weights.Weights,
    d: *const cuda.Driver,
    r: *ex.Reader,
    why: @import("exlr8_plan.zig").Problem = .{},
    fn tensor(b: *B, name: []const u8) !u64 {
        return b.w.upload(b.d, (try b.r.tensor(try b.r.entry(name, &b.why))).bytes);
    }
    fn matrix(b: *B, name: []const u8) !weights.Proj {
        const e = try b.r.entry(name, &b.why);
        const n = e.shape[0];
        const k = e.shape[1];
        if (e.format == .plain) return .{ .bf = .{ .w = try b.tensor(name), .n = n, .k = k } };
        const m = try b.r.matrix(e, &b.why);
        if (e.format == .bf16) return .{ .bf = .{ .w = try b.w.upload(b.d, m.data[0].bytes), .n = n, .k = k } };
        var p = core.exlr8.pack.Pack.init(b.w.gpa);
        defer p.deinit();
        const t = (try p.linear(m, .{ 0, n }, .{ 0, k })).trellis;
        return .{ .x8 = .{ .n = n, .k = k, .layout = t, .weights = try b.w.upload(b.d, p.bytes.items), .bases = try b.w.upload(b.d, std.mem.sliceAsBytes(p.bases.items)), .halves = try b.w.upload(b.d, std.mem.sliceAsBytes(p.halves.items)), .signs = try b.w.upload(b.d, std.mem.sliceAsBytes(p.signs.items)), .jobs = (try b.w.upload(b.d, std.mem.sliceAsBytes(p.jobs.items))) + t.jobs.lo * @sizeOf(core.exlr8.job.Job) } };
    }
    fn named(b: *B, p: []const u8, s: []const u8, comptime T: type) !T {
        const name = try std.mem.concat(b.w.gpa, u8, &.{ p, s });
        defer b.w.gpa.free(name);
        return if (T == weights.Proj) b.matrix(name) else b.tensor(name);
    }
};
pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, k: *const @import("cuda_kernels.zig").Kernels, dir: []const u8, r: *ex.Reader, limit: ?usize) !weights.Weights {
    var raw_owned = true;
    errdefer if (raw_owned) r.deinit(io);
    const c = try @import("exlr8_config.zig").read(cfg, a, io, dir);
    var w: weights.Weights = .{ .gpa = a, .config = c };
    w.exlr8 = try ex.Kit.init(a, io, d, k.ple.mod, r);
    raw_owned = false;
    errdefer w.deinit();
    var b: B = .{ .w = &w, .d = d, .r = r };
    w.head = try b.matrix("language_model.model.embed_tokens.weight");
    w.embed_w = w.head.bf.w;
    w.embed_bits = 16;
    w.final_norm = try b.tensor("language_model.model.norm.weight");
    const table = try r.matrix(try r.entry("language_model.model.embed_tokens_per_layer.weight", &b.why), &b.why);
    var pack = core.exlr8.pack.Pack.init(a);
    defer pack.deinit();
    const row = (try pack.linear(table, .{ 0, cfg.vocab }, .{ 0, 10752 })).rows;
    w.ple = .{ .table_w = 0, .table_s = 0, .table_b = 0, .table_bits = 0, .project = try b.matrix("language_model.model.per_layer_model_projection.weight"), .norm = try b.tensor("language_model.model.per_layer_projection_norm.weight"), .table_x8 = .{ .weights = try w.upload(d, pack.bytes.items), .job = pack.dense_jobs.items[row.job] } };
    w.layers = try a.alloc(weights.Layer, @min(limit orelse 42, 42));
    for (w.layers, 0..) |*l, i| {
        var buf: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.", .{i});
        l.* = .{ .q = try b.named(p, "self_attn.q_proj.weight", weights.Proj), .k = if (i < 24) try b.named(p, "self_attn.k_proj.weight", weights.Proj) else null, .v = if (i < 24) try b.named(p, "self_attn.v_proj.weight", weights.Proj) else null, .o = try b.named(p, "self_attn.o_proj.weight", weights.Proj), .gate = try b.named(p, "mlp.gate_proj.weight", weights.Proj), .up = try b.named(p, "mlp.up_proj.weight", weights.Proj), .down = try b.named(p, "mlp.down_proj.weight", weights.Proj), .q_norm = try b.named(p, "self_attn.q_norm.weight", u64), .k_norm = if (i < 24) try b.named(p, "self_attn.k_norm.weight", u64) else 0, .input_norm = try b.named(p, "input_layernorm.weight", u64), .post_attention = try b.named(p, "post_attention_layernorm.weight", u64), .pre_feedforward = try b.named(p, "pre_feedforward_layernorm.weight", u64), .post_feedforward = try b.named(p, "post_feedforward_layernorm.weight", u64), .scalar = try b.named(p, "layer_scalar", u64), .ple = .{ .gate = try b.named(p, "per_layer_input_gate.weight", weights.Proj), .project = try b.named(p, "per_layer_projection.weight", weights.Proj), .post_norm = try b.named(p, "post_per_layer_input_norm.weight", u64) } };
    }
    return w;
}
