//! The landed CUDA forward with optional learner taps and pocket contributions.
const std = @import("std");
const E = @import("cuda_engine.zig");
const tap_window = @import("cuda_cache.zig").tap_window;
const cuda = @import("cuda");
const mhc = @import("cuda_mhc.zig");
const schedule = @import("loop_schedule.zig");
const sig = @import("cuda_signatures.zig");
const attention = @import("cuda_attention.zig");
const hooks = @import("cuda_learn_hooks.zig");
const geometry = @import("cuda_geometry.zig");
const modelopt = @import("cuda_modelopt.zig");
const merge_wide = @import("cuda_merge_wide.zig");
const mlp_seg = @import("cuda_mlp_seg.zig");
const explain = @import("cuda_explain.zig");
const lever7 = @import("cuda_lever7.zig");
const looped = @import("cuda_looped.zig");
const peft_lora = @import("cuda_lora.zig");
const head_dim = geometry.head_dim;
const max_chunks = 64;
/// Prompt experts keep the shipped arithmetic boundary, independently of verification capacity.
pub const prompt_moe_cutoff: usize = 16;
/// qwen35_attn_tc.cuh's bf16 tile buffers: two of a 32-key tile's keys and values, 512 bytes a row each.
pub const attn_tiles = 4 * 32 * 512;
const ids_at = E.Engine.ids_at;
const segs_at = E.Engine.segs_at;
const rowseg_at = E.Engine.rowseg_at;
const rowpar_at = E.Engine.rowpar_at;
const rowanc_at = E.Engine.rowanc_at;
const params_at = E.Engine.params_at;
const mpos_at = E.Engine.mpos_at;
const src_at = E.Engine.src_at;

pub fn promptTapKeepRows(prompt: bool, total: usize, mode: E.PromptTapMode, tap_from: ?usize) c_int {
    if (!prompt) return 0;
    if (mode == .mtp_direct) return 1; // The final prompt row is fetched after the first target token.
    if (mode == .mtp) if (tap_from) |from| {
        if (from > 0) return @intCast(total - from);
    };
    return switch (mode) {
        // Shared tap consumers may need any live ring row; only MTP narrows to its computed prompt suffix.
        .normal => 0,
        .mtp => @intCast(tap_window + 1),
        .mtp_direct => 1,
        .none => 0,
    };
}

test "MTP tap boundary includes the first of its 2048 rows plus the separately absorbed prompt row" {
    const keep: usize = @intCast(promptTapKeepRows(true, 4096, .mtp, null));
    try std.testing.expectEqual(@as(usize, 2049), keep);
    try std.testing.expectEqual(@as(usize, 6143), 8192 - keep);
    try std.testing.expectEqual(@as(usize, 2047), 4096 - keep);
    try std.testing.expectEqual(@as(c_int, 1145), promptTapKeepRows(true, 4096, .mtp, 2951));
    try std.testing.expectEqual(@as(c_int, 0), promptTapKeepRows(true, 4096, .normal, null));
    try std.testing.expectEqual(@as(c_int, 1), promptTapKeepRows(true, 4096, .mtp_direct, null));
    try std.testing.expectEqual(@as(c_int, 1), promptTapKeepRows(true, 4096, .mtp_direct, 2048));
    try std.testing.expectEqual(@as(c_int, 0), promptTapKeepRows(false, 4096, .mtp, null));
    try std.testing.expectEqual(@as(c_int, 0), promptTapKeepRows(true, 4096, .none, null));
}

pub fn promptMoe(prompt: bool, rows: usize) bool {
    return prompt and rows > prompt_moe_cutoff;
}

pub fn body(e: *E.Engine, shape: anytype) !void {
    const g = e.g;
    const total: usize = shape.total;
    const nseg: usize = shape.nseg;
    const record = shape.record;
    const prompt = shape.prompt;
    const heads: usize = if (record) total else 1;
    const t_ids = e.tables.ptr + ids_at;
    const t_segs = e.tables.ptr + segs_at;
    const t_rows = e.tables.ptr + rowseg_at;
    const t_par = e.tables.ptr + rowpar_at;
    const t_anc = e.tables.ptr + rowanc_at;
    const t_params = e.tables.ptr + params_at;
    const geo = e.geo;
    const group = g.q_heads / g.kv_heads;
    if (shape.part == .head) return finish(e, total, heads, shape.hidden, shape.rows, true); // the stage head

    if (prompt and e.int8.on) @import("cuda_prompt_int8.zig").chunkStart(e);
    if (g.embeds) try e.embed(t_ids, e.h, total, t_params); // a later stage's h and r came over the ring
    // the producers of the out, o and down inputs write their group sums; a prompt GEMM past 16 rows needs none
    const sums = lever7.groupSums(e, prompt, total);
    // an image chunk's rows take the tower's features, and rotate at their staged t, h, w positions
    const mpos: u64 = if (e.features != 0) e.tables.ptr + mpos_at else 0;
    if (e.features != 0) try e.run(e.fns.splice, .{ total, 1, 1 }, .{ 256, 1, 1 }, .{ e.h, e.features, e.tables.ptr + src_at, @as(c_int, @intCast(g.hidden)), t_params });
    var pending = g.first != 0;
    // a prompt chunk keeps its last row: past the last layer's keys and values, the kept row's tile runs alone
    const ends = g.whole == 0 or g.first + g.layers == g.whole; // an earlier stage sends every row on: no tail
    const unread = prompt and ends and shape.unread; // nothing reads this chunk: its last layer stops after its keys and values
    const tail_at: ?usize = if (prompt and ends and !unread and !e.steps[e.steps.len - 1].inside) @import("cuda_prompt_tail.zig").first(e, total, nseg, shape.hidden or shape.rows, shape.taps, shape.tap_from) else null;
    for (e.steps, 0..) |st, si| {
        const i = st.layer;
        const l = e.layers[i];
        const last_layer = si + 1 == e.steps.len;
        const tail = last_layer and tail_at != null;
        const t0: usize = if (tail) tail_at.? else 0;
        const rows: usize = total - t0;
        if (e.lp) |*lp| pending = try looped.before(e, lp.steps[si], pending, total, t_params);
        const d = schedule.decide(st, pending);
        @import("std").debug.assert(!st.inside or !tail);
        if (d.enter) try mhc.enter(e, pending, total, t_params);
        if (d.route) {
            const router = l.mhc orelse return error.MissingSenseNovaRouter;
            try mhc.route(e, router.attn_weight, router.attn_bias, total, t_params);
        }
        try e.norm(d.first_add, l.input_norm, total);
        if (e.learning) |k| try k.input(i, e.h, total);
        switch (l.mixer) {
            .delta => |m| {
                const di = st.delta.?;
                const layer: c_int = @intCast(di);
                try e.projManyPrompt(&.{ m.qkv, m.z, m.a, m.b }, e.x, &.{ e.qkv, e.z, e.a, e.b }, total, prompt);
                if (e.lora != null) {
                    try peft_lora.apply(e, i, .qkv, e.x, e.qkv, total, t_params);
                    try peft_lora.apply(e, i, .z, e.x, e.z, total, t_params);
                    try peft_lora.apply(e, i, .a, e.x, e.a, total, t_params);
                    try peft_lora.apply(e, i, .b, e.x, e.b, total, t_params);
                }
                if (e.lp) |*lp| {
                    const ls = lp.steps[si];
                    try looped.add(e, ls, .first, e.x, g.hidden, e.qkv, g.convWidth(), g.convWidth(), total, t_params);
                    try looped.add(e, ls, .second, e.x, g.hidden, e.a, g.v_heads, g.v_heads, total, t_params);
                    try looped.add(e, ls, .third, e.x, g.hidden, e.b, g.v_heads, g.v_heads, total, t_params);
                }
                if (e.learning) |k| try k.delta(i, e.qkv, e.z, e.b, e.a, total);
                try e.runPdl(if (shape.table) e.fns.gdn_pre_table else e.fns.gdn_pre, .{ 1, 2 * g.k_heads + g.v_heads, total }, .{ 32, 1, 1 }, .{ geo, e.qkv, t_segs, t_rows, t_par, layer, m.conv, e.a, e.b, m.a_log, m.dt_bias, @as(c_int, @intFromBool(g.arith == .sensenova)), e.q, e.k, e.v, e.g_, e.beta, t_params });
                // one recorded window of 2+ rows: gdn_pre logged its tails, conv_commit would only return
                if (!(record and nseg == 1 and total > 1)) try e.run(if (shape.table) e.fns.conv_commit_table else e.fns.conv_commit, .{ (g.convWidth() + 255) / 256, nseg, 1 }, .{ 256, 1, 1 }, .{ geo, e.qkv, t_segs, t_par, layer, t_params });
                if (prompt and nseg == 1) {
                    try @import("cuda_prompt.zig").delta(e, di, total);
                    explain.reportRecurrence(.prompt_chain, total, nseg, shape.slots);
                } else try e.deltaScan(record, shape.slots, nseg, total, layer, shape.table);
                try e.runPdl(e.fns.gdn_post, .{ 1, g.v_heads, total }, .{ 32, 1, 1 }, .{ geo, e.y, e.z, m.norm, g.eps, e.mix, t_params, sums });
                try e.projAgain(m.out, e.mix, e.r, total, prompt);
                if (e.lora != null) try peft_lora.apply(e, i, .out, e.mix, e.r, total, t_params);
                if (e.lp) |*lp| try looped.add(e, lp.steps[si], .fourth, e.mix, g.valueWidth(), e.r, g.hidden, g.hidden, total, t_params);
            },
            .attention => |m| {
                const ai: c_int = @intCast(st.attention.?);
                const aw = g.attnWidth();
                if (tail or (unread and last_layer)) {
                    try e.projManyPrompt(&.{ m.k, m.v }, e.x, &.{ e.kraw, e.vraw }, total, prompt);
                    if (e.lora != null) {
                        try peft_lora.apply(e, i, .k, e.x, e.kraw, total, t_params);
                        try peft_lora.apply(e, i, .v, e.x, e.vraw, total, t_params);
                    }
                    if (tail) {
                        try e.projAgain(m.q, e.x + t0 * g.hidden * 2, e.qraw + t0 * 2 * aw * 2, rows, prompt);
                        if (e.lora != null) try peft_lora.apply(e, i, .q, e.x + t0 * g.hidden * 2, e.qraw + t0 * 2 * aw * 2, rows, 0);
                    }
                } else {
                    try e.projManyPrompt(&.{ m.q, m.k, m.v }, e.x, &.{ e.qraw, e.kraw, e.vraw }, total, prompt);
                    if (e.lora != null) {
                        try peft_lora.apply(e, i, .q, e.x, e.qraw, total, t_params);
                        try peft_lora.apply(e, i, .k, e.x, e.kraw, total, t_params);
                        try peft_lora.apply(e, i, .v, e.x, e.vraw, total, t_params);
                    }
                }
                if (e.lp) |*lp| {
                    const ls = lp.steps[si];
                    std.debug.assert(!(tail or (unread and last_layer)) or ls.core == null and ls.coda == null);
                    try looped.add(e, ls, .first, e.x, g.hidden, e.qraw, 2 * aw, 2 * aw, total, t_params);
                    try looped.add(e, ls, .second, e.x, g.hidden, e.kraw, g.kv_heads * head_dim, g.kv_heads * head_dim, total, t_params);
                    try looped.add(e, ls, .third, e.x, g.hidden, e.vraw, g.kv_heads * head_dim, g.kv_heads * head_dim, total, t_params);
                }
                if (e.learning) |k| try k.attention(i, e.qraw, e.kraw, e.vraw, total);
                const head_norm = if (g.bf16) e.fns.head_norm_shift else e.fns.head_norm;
                try e.runPdl(head_norm, .{ total * g.q_heads, 1, 1 }, .{ 64, 1, 1 }, .{ e.qraw, m.q_norm, e.qn, @as(c_int, @intCast(g.q_heads)), @as(c_int, @intCast(2 * aw)), @as(c_int, 2 * head_dim), g.eps, t_params });
                try e.runPdl(head_norm, .{ total * g.kv_heads, 1, 1 }, .{ 64, 1, 1 }, .{ e.kraw, m.k_norm, e.kn, @as(c_int, @intCast(g.kv_heads)), @as(c_int, @intCast(g.kv_heads * head_dim)), @as(c_int, head_dim), g.eps, t_params });
                try launchPdl(e, if (e.kv8) e.fp8.rope else e.fns.rope, sig.rope, .{ total, g.q_heads + g.kv_heads, 1 }, .{ head_dim, 1, 1 }, .{ geo, e.qn, e.kn, e.vraw, t_segs, t_rows, t_anc, @as(c_int, ai), t_params, mpos, e.rope_table });
                if (unread and last_layer) return; // the keys, values and their rotary rows are all this chunk keeps
                if (prompt and nseg == 1 and (g.q_heads / g.kv_heads) % 2 == 0) {
                    // a prompt chunk's rows over its own cache: tensor-core tiles in place of the decode partials
                    explain.reportAttention(.prompt, total, nseg, shape.paged, shape.join);
                    try e.promptAttention(@intCast(ai), t0, total);
                } else {
                    const args = .{ geo, e.qn, t_segs, t_rows, t_anc, @as(c_int, ai), t_params, @as(f32, 1.0 / 16.0), e.pm, e.pl, e.po };
                    const tile_rows = attention.tileRows(shape, group);
                    const groups = (total + tile_rows - 1) / tile_rows;
                    const rows_args = .{ geo, e.qn, t_segs, t_rows, t_anc, @as(c_int, ai), t_params, @as(f32, 1.0 / 16.0), @as(c_int, @intCast(total)), e.pm, e.pl, e.po };
                    if (e.kv8) {
                        const path = attention.rows8(shape, explain.fp8_paths);
                        explain.reportAttention(path, total, nseg, shape.paged, shape.join);
                        const partial_fn = attention.partial8(shape, .{ .paged = e.fp8.attn_partial, .whole = e.fp8.attn_partial8_whole });
                        try launch(e, partial_fn, sig.attn_partial8, .{ total, max_chunks, g.kv_heads }, .{ 128, 1, 1 }, args);
                        const rows_fn = attention.rows8(shape, .{ .w2whole = e.mt2.w2whole, .mt2_paged = e.mt2.paged, .mt2_whole = e.mt2.whole, .join = e.fp8.attn_rows_join, .paged = e.fp8.attn_rows, .whole = e.fp8.attn_rows8_whole });
                        try launch(e, rows_fn, sig.attn_rows8, .{ groups, max_chunks, g.kv_heads }, .{ attention.rows8Threads(shape), 1, 1 }, rows_args);
                    } else {
                        const rows_only = attention.rowsOnly(e.attention_all_rows, prompt, total);
                        explain.reportAttention(if (rows_only) .bf16_all_rows else .bf16_rows, total, nseg, shape.paged, shape.join);
                        const bf16_rows_args = .{ geo, e.qn, t_segs, t_rows, t_anc, @as(c_int, ai), t_params, @as(f32, 1.0 / 16.0), @as(c_int, @intCast(total)), e.pm, e.pl, e.po, rows_only };
                        if (!rows_only) try shared(e, if (shape.paged) e.fns.attn_partial else e.fns.attn_partial_whole, sig.attn_partial, .{ total, max_chunks, g.kv_heads }, 128, args);
                        try shared(e, if (shape.join) e.fns.attn_rows_join else if (shape.paged) e.fns.attn_rows else e.fns.attn_rows_whole, sig.attn_rows, .{ groups, max_chunks, g.kv_heads }, 256, bf16_rows_args);
                    }
                    const wide = merge_wide.on();
                    const merge_fn = merge_wide.kernel(wide, e.fns.attn_merge, e.fns.attn_merge_wide);
                    try launch(e, merge_fn, sig.attn_merge, .{ g.q_heads, total, 1 }, .{ merge_wide.threads(wide), 1, 1 }, .{ geo, e.pm, e.pl, e.po, t_segs, t_rows, t_anc, t_params, e.y });
                }
                // the tail's rows from their own pointers, so no device row count (0: the launch's rows are real)
                const gp: u64 = if (tail) 0 else t_params;
                const y0 = e.y + t0 * aw * 2;
                const mix0 = e.mix + t0 * aw * 2;
                const gate_args = .{ geo, y0, e.qraw + t0 * 2 * aw * 2, mix0, @as(c_int, @intCast(rows)), gp, sums };
                const gate_grid = .{ (rows * aw + 255) / 256, 1, 1 };
                try launchPdl(e, e.fns.attn_gate, sig.attn_gate, gate_grid, .{ 256, 1, 1 }, gate_args);
                if (e.learning) |k| try k.gated(i, e.mix, total);
                try e.projAgain(m.o, mix0, e.r + t0 * g.hidden * 2, rows, prompt);
                if (e.lora != null) try peft_lora.apply(e, i, .o, mix0, e.r + t0 * g.hidden * 2, rows, gp);
                if (e.lp) |*lp| try looped.add(e, lp.steps[si], .fourth, mix0, aw, e.r, g.hidden, g.hidden, total, t_params);
            },
        }
        if (d.merge) try mhc.merge(e, total, t_params);
        if (d.route) {
            const router = l.mhc orelse return error.MissingSenseNovaRouter;
            try mhc.route(e, router.ffn_weight, router.ffn_bias, total, t_params);
        }
        try e.norm(d.second_add, l.post_norm, total);
        if (e.learning) |k| try k.post(i, e.h, e.x, total);
        // the tail: its rows' MLP at buffer row 0, their outputs into r at their own rows
        const x0 = e.x + t0 * g.hidden * 2;
        const r0 = e.r + t0 * g.hidden * 2;
        const rp: u64 = if (tail) 0 else t_params;
        switch (l.mlp) {
            .dense => |m| {
                // NVFP4 prompt rows: gate, up and the act in one lean pair launch, the same act bytes
                const paired = e.learning == null and e.lora == null and sums == 0 and try modelopt.swiglu(e, m.gate, m.up, x0, e.act, rows, prompt, rp);
                if (paired) {} else if (m.gate == .x3) {
                    try e.projMany(&.{ m.gate, m.up }, x0, &.{ e.gate, e.up }, rows, prompt); // one EXL3 group launch
                } else if (!prompt and e.learning == null and m.gate == .a4 and m.up == .a4 and mlp_seg.takes(mlp_seg.on(), e.affine.pdl, e.affine.split != null, total)) {
                    try e.projMany(&.{ m.gate, m.up }, e.x, &.{ e.gate, e.up }, total, false);
                } else if (try @import("cuda_group_proj.zig").run(e, &.{ m.gate, m.up }, x0, &.{ e.gate, e.up }, rows, prompt)) {} else {
                    try e.projAgain(m.gate, x0, e.gate, rows, prompt);
                    try e.projAgain(m.up, x0, e.up, rows, prompt);
                }
                if (e.lora != null) {
                    try peft_lora.apply(e, i, .gate, x0, e.gate, rows, rp);
                    try peft_lora.apply(e, i, .up, x0, e.up, rows, rp);
                }
                if (e.lp) |*lp| try looped.add(e, lp.steps[si], .up, x0, g.hidden, e.up, g.intermediate, g.intermediate, total, t_params);
                if (e.learning) |k| try k.mlp(i, e.gate, e.up, total);
                const n: c_longlong = @intCast(rows * g.intermediate);
                const act_args = .{ e.gate, e.up, e.act, n, rp, @as(c_int, @intCast(g.intermediate)), sums };
                if (!paired) try e.run(e.fns.mlp_act, .{ (rows * g.intermediate + 1023) / 1024, 1, 1 }, .{ 256, 1, 1 }, act_args);
                try e.projAgain(m.down, e.act, r0, rows, prompt);
                if (e.lora != null) try peft_lora.apply(e, i, .down, e.act, r0, rows, rp);
                if (e.lp) |*lp| try looped.add(e, lp.steps[si], .down, e.act, g.intermediate, r0, g.hidden, g.hidden, total, t_params);
                if (e.mlp) |k| try k.f(k.ctx, i, e.x, e.r, total, e.taught) else try e.pockets.add(e.stream, i, e.x, e.r, total, e.taught);
            },
            .moe => |m| try e.routedRows(m.router, m.experts, x0, r0, rows, promptMoe(prompt, rows), rp),
        }
        if (d.merge) try mhc.merge(e, total, t_params);
        if (d.leave) try mhc.leave(e, total, t_params);
        pending = d.pending;
        if (e.lp) |*lp| pending = try looped.after(e, lp.steps[si], pending, total, t_params);
        if (shape.taps) for (e.taps[0..e.n_taps], 0..) |t, ti| if (t == i) {
            const keep_rows = promptTapKeepRows(prompt, total, e.mtp_prompt.mode, shape.tap_from);
            try captureTap(e, total, ti, pending, t_segs, t_rows, keep_rows, t_params);
        };
    }
    if (prompt and e.int8.on) @import("cuda_prompt_int8.zig").chunkEnd(e, total);
    if (shape.part == .whole) try finish(e, total, heads, shape.hidden, shape.rows, pending);
}

pub fn captureTap(e: anytype, total: usize, ti: usize, pending: bool, segs: u64, rowseg: u64, keep_rows: c_int, params: u64) !void {
    try e.run(e.fns.tap, .{ total, (e.g.hidden + 2047) / 2048, 1 }, .{ 256, 1, 1 }, .{ e.h, if (pending) e.r else @as(u64, 0), segs, rowseg, @as(c_int, @intCast(ti)), @as(c_int, @intCast(e.g.hidden)), keep_rows, params });
}

/// A launch whose arguments are checked against the kernel's .cu signature: a wrong count or kind does not build.
fn launch(e: *E.Engine, f: cuda.Function, comptime s: sig.Sig, grid: [3]usize, block: [3]usize, args: anytype) !void {
    sig.check(s, @TypeOf(args));
    return e.run(f, grid, block, args);
}

/// A glue launch with a qwen_pdl::enter() prologue, dependent under TF_QWEN_PDL.
fn launchPdl(e: *E.Engine, f: cuda.Function, comptime s: sig.Sig, grid: [3]usize, block: [3]usize, args: anytype) !void {
    sig.check(s, @TypeOf(args));
    return e.runPdl(f, grid, block, args);
}

/// A bf16 decode attention launch with its two tile buffers of dynamic shared memory.
fn shared(e: *E.Engine, f: cuda.Function, comptime s: sig.Sig, grid: [3]usize, threads: u32, args: anytype) !void {
    sig.check(s, @TypeOf(args));
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = attn_tiles };
    try cuda.launch.launch(f, cfg, e.stream, &a);
}

/// Layer inputs are already kept: hidden reads need no final norm or head, and a readout piece's rows no head.
pub fn finish(e: anytype, total: usize, heads: usize, hidden: bool, rows: bool, pending: bool) !void {
    if (hidden) return;
    const g = e.g;
    try e.norm(pending, e.final_norm, total);
    if (rows) return;
    if (e.learning) |k| try k.final(e.h, total);
    // the head over the kept rows
    try e.proj(e.head, e.x + (total - heads) * g.hidden * 2, e.logits, heads, false);
    if (e.learning) |k| try hooks.logits(k, e.logits, e.stream);
}

test "prompt MoE precision: target piece arithmetic keeps the shipped 16-row boundary" {
    try std.testing.expectEqual(@as(usize, 64), E.most_window);
    var mismatches: usize = 0;
    for ([_]usize{ 16, 17, 32, 64, 65 }) |rows| {
        const expected = rows > 16;
        if (promptMoe(true, rows) != expected) {
            std.debug.print("prompt piece {d}: expected prompt experts {any}\n", .{ rows, expected });
            mismatches += 1;
        }
        if (promptMoe(false, rows)) {
            std.debug.print("verify window {d}: expected decode experts\n", .{rows});
            mismatches += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "prompt MoE precision: every prompt piece through 128 and admitted verify width keeps its recipe" {
    for (1..129) |rows| try std.testing.expectEqual(rows > 16, promptMoe(true, rows));
    for (1..E.most_window + 1) |rows| try std.testing.expect(!promptMoe(false, rows));
}

/// The same scan selected by body, exposed for host launch-contract fixtures.
pub fn deltaScan(e: anytype, record: bool, slot_count: u8, segments: usize, rows: usize, layer: c_int, table: bool) !void {
    const Choice = struct { f: cuda.Function, path: explain.Recurrence };
    const selected: Choice = if (!record) .{ .f = if (table) e.fns.gdn_chain_table else e.fns.gdn_chain, .path = .delta_chain } else switch (slot_count) {
        1 => .{ .f = if (table) e.fns.gdn_slots_1_table else e.fns.gdn_slots_1, .path = .slots_1 },
        2 => .{ .f = if (table) e.fns.gdn_slots_2_table else e.fns.gdn_slots_2, .path = .slots_2 },
        4 => .{ .f = if (table) e.fns.gdn_slots_4_table else e.fns.gdn_slots_4, .path = .slots_4 },
        8 => .{ .f = if (table) e.fns.gdn_slots_8_table else e.fns.gdn_slots_8, .path = .slots_8 },
        16 => .{ .f = if (table) e.fns.gdn_slots_16_table else e.fns.gdn_slots_16, .path = .slots_16 },
        else => return error.InvalidGdnSlots,
    };
    const input = e.tables.ptr + @as(usize, if (record) @import("cuda_round.zig").steps_at else rowpar_at);
    // qwen35_slots.cuh: up to four slots scan two value rows a warp, so a block covers eight
    const rows_a_warp: usize = if (record and slot_count <= 4) 2 else 1;
    const scan = selected.f; // the reviewed launch text (dense_serving_test.zig hashes it)
    try e.run(scan, .{ 1, geometry.dk / (4 * rows_a_warp), e.g.v_heads * segments }, .{ 32, 4, 1 }, .{ e.geo, e.q, e.k, e.v, e.g_, e.beta, e.tables.ptr + segs_at, input, layer, e.y, e.tables.ptr + params_at });
    explain.reportRecurrence(selected.path, rows, segments, slot_count);
}
