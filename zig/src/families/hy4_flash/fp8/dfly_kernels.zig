//! CUDA kernel wrappers for Hy4-flash's built-in DFly2 and DFly2.1 speculative drafters.
const std = @import("std");
const cuda = @import("cuda");
const draft_config = @import("dfly_config.zig");

const Stream = cuda.Stream;
const Function = cuda.Function;

pub const hidden: usize = 3072;
pub const max_drafts: usize = draft_config.drafts;
pub const max_qw: usize = max_drafts + 1;
pub const topk_pad: usize = 2176;
pub const target_topk: usize = draft_config.target_topk;

pub const DflyRows = extern struct {
    base: u64,
    ids: u64 = 0,
    ld: i64,
    ids_stride: i32 = 1,
    nrows: i32 = 0,

    comptime {
        std.debug.assert(@sizeOf(DflyRows) == 32);
    }
};

pub const TopkArgs = extern struct {
    mode: i32 = 0, // HY4D_SRC_TOK = 0
    src: u64 = 0,
    src_slot_stride: i64 = 0,
    src_row_stride: i64 = 0,
    src_rows_cap: i32 = 0,
    dense_below: i32 = 2048,
    layer_slot: u64 = 0,
    num_layers: i32 = 1,
    active: u64 = 0,
    source_rows: u64 = 0,
    anchors: u64 = 0,
    b: i32 = 1,
    qw: i32 = max_qw,
    target_topk: i32 = target_topk,
    local_window: i32 = 0,
    k_pad: i32 = topk_pad,
    out: u64 = 0,
    out_layer_stride: i64 = 0,
    slot_out: u64 = 0,
    row_pos_out: u64 = 0,
    block_table: u64 = 0,
    bt_stride: i64 = 0,
    blocks_per_req: i32 = 0,
    block_size: i32 = 0,
    max_model_len: i32 = 0,
    req_stream: u64 = 0,
    ctx: i64 = 0,
    pad_slot: i64 = -1,

    comptime {
        std.debug.assert(@sizeOf(TopkArgs) == 192);
    }
};

pub const Kernels = struct {
    mod: cuda.Module,
    dual: Function,
    fusion: Function,
    fusion012: Function,
    boundary: Function,
    extend_topk: Function,
    pick_argmax: Function,
    gather_hidden: Function,
    lc_prep: Function,
    add_scaled_logits: Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.hy4_dfly2_glue);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .dual = try mod.function("hy4_dfly_dual_rmsnorm_cat_s1"),
            .fusion = try mod.function("hy4_dfly_fusion_gated_add_s1"),
            .fusion012 = try mod.function("hy4_dfly_fusion_gated_add_012_s1"),
            .boundary = try mod.function("hy4_dfly_sublayer_boundary_s1"),
            .extend_topk = try mod.function("hy4_dfly_extend_topk_k"),
            .pick_argmax = try mod.function("hy4_dfly_pick_argmax"),
            .gather_hidden = try mod.function("hy4_dfly_gather_hidden"),
            .lc_prep = try mod.function("hy4_dfly_lc_prep_s1"),
            .add_scaled_logits = try mod.function("hy4_dfly_add_scaled_logits_f32"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }

    pub fn runDual(k: *const Kernels, s: Stream, a: DflyRows, wa: u64, b: DflyRows, wb: u64, eps: f32, out: u64, ld_out: usize, rows: usize) !void {
        var args: cuda.Args = .{};
        args.add(a);
        args.add(wa);
        args.add(b);
        args.add(wb);
        args.add(eps);
        args.add(out);
        args.add(@as(i64, @intCast(ld_out)));
        try cuda.launch.launch(k.dual, .{ .grid = .{ .x = 1, .y = 2, .z = @intCast(rows) }, .block = .{ .x = 384 } }, s, &args);
    }

    pub fn runFusion(k: *const Kernels, s: Stream, e: DflyRows, eh: u64, gate: u64, w_norm: u64, eps: f32, width: usize, res_out: u64, norm_out: u64, n: usize) !void {
        var args: cuda.Args = .{};
        args.add(e);
        args.add(eh);
        args.add(@as(i64, hidden));
        args.add(@as(i64, 0));
        args.add(@as(i32, 1));
        args.add(gate);
        args.add(w_norm);
        args.add(eps);
        args.add(@as(i32, @intCast(width)));
        args.add(res_out);
        args.add(@as(i64, hidden));
        args.add(norm_out);
        args.add(@as(i64, hidden));
        try cuda.launch.launch(k.fusion, .{ .grid = .{ .x = 1, .y = @intCast(n), .z = 1 }, .block = .{ .x = 384 } }, s, &args);
    }

    pub fn runFusion012(k: *const Kernels, s: Stream, e: DflyRows, eh: u64, gate0: u64, gate1: u64, gate2: u64, w_norm: u64, eps: f32, width: usize, res_out: u64, norm_out: u64, n: usize) !void {
        var args: cuda.Args = .{};
        args.add(e);
        args.add(eh);
        args.add(@as(i64, hidden));
        args.add(@as(i64, 0));
        args.add(@as(i32, 1));
        args.add(gate0);
        args.add(gate1);
        args.add(gate2);
        args.add(w_norm);
        args.add(eps);
        args.add(@as(i32, @intCast(width)));
        args.add(res_out);
        args.add(@as(i64, hidden));
        args.add(norm_out);
        args.add(@as(i64, hidden));
        try cuda.launch.launch(k.fusion012, .{ .grid = .{ .x = 1, .y = @intCast(n), .z = 1 }, .block = .{ .x = 384 } }, s, &args);
    }

    pub fn runLcPrep(k: *const Kernels, s: Stream, lc_f32: u64, lc_bf16: u64, h_col: u64, ld_h: usize, normed: u64, b: usize, rank: usize) !void {
        var args: cuda.Args = .{};
        args.add(lc_f32);
        args.add(lc_bf16);
        args.add(h_col);
        args.add(@as(i64, @intCast(ld_h)));
        args.add(normed);
        args.add(@as(i32, @intCast(rank)));
        try cuda.launch.launch(k.lc_prep, .{ .grid = .{ .x = 1, .y = @intCast(b), .z = 1 }, .block = .{ .x = 384 } }, s, &args);
    }

    pub fn runAddScaledLogits(k: *const Kernels, s: Stream, logits: u64, delta: u64, scale: f32, count: usize) !void {
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(delta);
        args.add(scale);
        args.add(@as(i64, @intCast(count)));
        const gx: u32 = @intCast((count + 255) / 256);
        try cuda.launch.launch(k.add_scaled_logits, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn runBoundary(k: *const Kernels, s: Stream, part: u64, sandwich_w: u64, res_in: u64, ld_ri: usize, next_w: u64, res_out: u64, ld_ro: usize, next_out: u64, eps: f32, rows: usize) !void {
        var args: cuda.Args = .{};
        args.add(part);
        args.add(@as(i64, hidden));
        args.add(@as(i64, 0));
        args.add(@as(i32, 1));
        args.add(sandwich_w);
        args.add(res_in);
        args.add(@as(i64, @intCast(ld_ri)));
        args.add(next_w);
        args.add(res_out);
        args.add(@as(i64, @intCast(ld_ro)));
        args.add(next_out);
        args.add(@as(i64, hidden));
        args.add(eps);
        try cuda.launch.launch(k.boundary, .{ .grid = .{ .x = 1, .y = @intCast(rows), .z = 1 }, .block = .{ .x = 384 } }, s, &args);
    }

    pub fn runExtendTopk(k: *const Kernels, s: Stream, ta: TopkArgs) !void {
        var args: cuda.Args = .{};
        args.add(ta);
        const gx: u32 = @intCast(ta.b * ta.num_layers);
        const kpad_u: u32 = @intCast(ta.k_pad);
        const gy: u32 = ((kpad_u >> 2) + 127) / 128;
        try cuda.launch.launch(k.extend_topk, .{ .grid = .{ .x = gx, .y = gy, .z = 1 }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn runPickArgmax(k: *const Kernels, s: Stream, argmax_full: u64, world: usize, b: usize, step: usize, stride: usize, prev_ids: u64, draft_out: u64) !void {
        var args: cuda.Args = .{};
        args.add(argmax_full);
        args.add(@as(i32, @intCast(world)));
        args.add(@as(i32, @intCast(b)));
        args.add(@as(i32, @intCast(step)));
        args.add(@as(i32, @intCast(stride)));
        args.add(prev_ids);
        args.add(draft_out);
        try cuda.launch.launch(k.pick_argmax, .{ .grid = .{ .x = @intCast((b + 63) / 64), .y = 1, .z = 1 }, .block = .{ .x = 64 } }, s, &args);
    }

    pub fn runGatherHidden(k: *const Kernels, s: Stream, src_ptrs: u64, dst: u64, b: usize) !void {
        var args: cuda.Args = .{};
        args.add(src_ptrs);
        args.add(dst);
        args.add(@as(i32, @intCast(b)));
        try cuda.launch.launch(k.gather_hidden, .{ .grid = .{ .x = @intCast(b), .y = 1, .z = 1 }, .block = .{ .x = 384 } }, s, &args);
    }
};
