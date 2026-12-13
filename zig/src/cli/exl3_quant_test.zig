//! Unit tests for `tensorfold exl3 quant|inspect` argument parsing, skip filters, and aux file promotion.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const format = core.exl3_format;
const eq = @import("exl3_quant.zig");

test "parseArgs validates exl3 quant, expert-bits, and inspect subcommands" {
    const q = eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--bits", "3.5", "--expert-bits", "2.5", "--max-experts", "2", "--codebook", "mul1", "--fast", "--no-refit" }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(eq.Mode.quant, q.mode);
    try std.testing.expectEqual(@as(u16, 7), q.halves);
    try std.testing.expectEqual(@as(?u16, 5), q.expert_halves);
    try std.testing.expectEqual(@as(?usize, 2), q.max_experts);
    try std.testing.expectEqual(format.Codebook.mul1, q.codebook);
    try std.testing.expect(q.fast_sram and !q.refit_svh);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "d", "--bits", "4", "--expert-bits", "2.5", "--codebook", "mcg" }) == null);
    const ins = eq.parseArgs(&.{ "inspect", "some-dir" }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(eq.Mode.inspect, ins.mode);
}

test "parseArgs supports v3 algorithmic and batch flags" {
    const q = eq.parseArgs(&.{
        "quant",         "m",                    "--out",            "/tmp/o",          "--bits", "4", "--suh-alpha", "0.125", "--refine-pass",
        "--per-group-g", "--intra-tile-weights", "--block-actorder", "--batch-experts", "16",
    }) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), q.suh_alpha, 1e-6);
    try std.testing.expect(q.refine_pass and q.per_group_g and q.intra_tile_weights and q.block_actorder);
    try std.testing.expectEqual(@as(usize, 16), q.batch_experts);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--suh-alpha", "0.9" }) == null);
    try std.testing.expect(eq.parseArgs(&.{ "quant", "m", "--out", "/tmp/o", "--batch-experts", "0" }) == null);
}

test "Qwen4 skip filters, min_dim=64, and stacked 3D MoE expert detection" {
    const t2d: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 128, 128, 1, 1, 1 }, .bytes = &.{} };
    const t_small: st.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 32, 128, 1, 1, 1 }, .bytes = &.{} };
    try std.testing.expect(eq.shouldQuantize("model.layers.0.mlp.gate_proj.weight", t2d));
    try std.testing.expect(eq.shouldQuantize("model.layers.0.linear_attn.in_proj_z.weight", t2d));
    try std.testing.expect(!eq.shouldQuantize("model.layers.0.self_attn.q_proj.weight", t_small));
    for ([_][]const u8{
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.0.hyper_connection.weight",
        "model.layers.0.block_inject_weight.weight",
        "model.layers.0.input_mix_weight.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.indexer.wq.weight",
        "model.ngram_embedding.weight",
        "output.weight",
    }) |skipped| try std.testing.expect(!eq.shouldQuantize(skipped, t2d));

    const t3d_gu: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 256, 128, 1, 1 }, .bytes = &.{} };
    const gu = eq.parseStackedExpert("model.layers.0.mlp.experts.gate_up_proj", t3d_gu) orelse return error.TestUnexpectedResult;
    try std.testing.expect(gu.split_gate_up);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts", gu.base);

    const t3d_dn: st.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 128, 128, 1, 1 }, .bytes = &.{} };
    const dn = eq.parseStackedExpert("model.layers.0.mlp.experts.down_proj.weight", t3d_dn) orelse return error.TestUnexpectedResult;
    try std.testing.expect(!dn.split_gate_up);
    try std.testing.expectEqualStrings("down_proj", dn.proj);
}

test "copyAuxFiles promotes missing tokenizer-compat files to root without clobbering root files" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const src = try std.fs.path.join(a, &.{ base, "src" });
    defer a.free(src);
    const compat = try std.fs.path.join(a, &.{ src, "tokenizer-compat" });
    defer a.free(compat);
    const out = try std.fs.path.join(a, &.{ base, "out" });
    defer a.free(out);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, compat);
    try cwd.createDirPath(io, out);
    const io_h = struct {
        fn put(alloc: std.mem.Allocator, io_in: std.Io, dir: []const u8, name: []const u8, body: []const u8) !void {
            const p = try std.fs.path.join(alloc, &.{ dir, name });
            defer alloc.free(p);
            try std.Io.Dir.cwd().writeFile(io_in, .{ .sub_path = p, .data = body });
        }
        fn get(alloc: std.mem.Allocator, io_in: std.Io, dir: []const u8, name: []const u8) ![]u8 {
            const p = try std.fs.path.join(alloc, &.{ dir, name });
            defer alloc.free(p);
            return std.Io.Dir.cwd().readFileAlloc(io_in, p, alloc, .limited(1024));
        }
    };
    try io_h.put(a, io, src, "tokenizer_config.json", "root-cfg");
    try io_h.put(a, io, compat, "tokenizer_config.json", "compat-cfg");
    try io_h.put(a, io, compat, "tokenizer.json", "compat-tok");
    try io_h.put(a, io, compat, "chat_template.jinja", "compat-tpl");
    eq.copyAuxFiles(a, io, src, out);

    const got_cfg = try io_h.get(a, io, out, "tokenizer_config.json");
    defer a.free(got_cfg);
    const got_tok = try io_h.get(a, io, out, "tokenizer.json");
    defer a.free(got_tok);
    const got_tpl = try io_h.get(a, io, out, "chat_template.jinja");
    defer a.free(got_tpl);
    const out_compat = try std.fs.path.join(a, &.{ out, "tokenizer-compat" });
    defer a.free(out_compat);
    const got_sub = try io_h.get(a, io, out_compat, "tokenizer_config.json");
    defer a.free(got_sub);
    try std.testing.expectEqualStrings("root-cfg", got_cfg);
    try std.testing.expectEqualStrings("compat-tok", got_tok);
    try std.testing.expectEqualStrings("compat-tpl", got_tpl);
    try std.testing.expectEqualStrings("compat-cfg", got_sub);
}
