//! CUDA SM12.1 kernel launch wrappers for NemoChonk DFlash2DraftModel.
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");

const Stream = cuda.Stream;
const Function = cuda.Function;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kernels.Ref;

pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32 };
pub const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32, eps: f32 };
pub const PrepArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos0: u32,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ring: u32,
    rope: u32,
    eps: f32,
    theta: f32,
};
pub const VecArgs = extern struct {
    rows: u32,
    pos0: u32,
    heads: u32,
    groups: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
    hi: u32,
    window: u32,
    ring: u32,
    floor: u32,
};
pub const ActArgs = extern struct { rows: u32, width: u32 };
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32, chunks: u32, has_lut: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32, inv_t: f32 };
pub const TreeWalkArgs = extern struct {
    slots: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    max_nodes: u32,
    root_branch: u32,
    deep_branch: u32,
    softcap: f32,
    inv_t: f32 = 1.0,
    min_prob: f32 = 0.01,
};

pub const Funcs = struct {
    tap: Function,
    embed: Function,
    norm: Function,
    norm16: Function,
    conv: Function,
    conv_add_norm: Function,
    prep: Function,
    attend: Function,
    attend_merge: Function,
    silu: Function,
    topk32_part: Function,
    topk32_join: Function,
    walk: Function,
    tree_walk: Function,

    pub fn load(mod_df2: cuda.Module, mod_route: cuda.Module) !Funcs {
        return .{
            .tap = try mod_df2.function("nc_tap"),
            .embed = try mod_df2.function("nc_df2_embed"),
            .norm = try mod_df2.function("nc_df2_norm"),
            .norm16 = try mod_df2.function("nc_df2_norm16"),
            .conv = try mod_df2.function("nc_df2_conv"),
            .conv_add_norm = try mod_df2.function("nc_df2_conv_add_norm"),
            .prep = try mod_df2.function("nc_df2_prep"),
            .attend = try mod_df2.function("nc_df2_attend"),
            .attend_merge = try mod_df2.function("nc_df2_attend_merge"),
            .silu = try mod_df2.function("nc_df2_silu"),
            .topk32_part = try mod_df2.function("nc_df2_topk32_part"),
            .topk32_join = try mod_df2.function("nc_df2_topk32_join"),
            .walk = try mod_df2.function("nc_df2_walk"),
            .tree_walk = try mod_route.function("nc_df2_tree_walk"),
        };
    }
};

pub fn embed(f: *const Funcs, s: Stream, ids: Ref, e_lo: Ref, e_hi: Ref, half_v: u32, out: Ref, rows: u32, width: u32) !void {
    const a = NormArgs{ .rows = rows, .width = width, .eps = 0, .add = 0 };
    var args = Args{};
    args.add(ids.ptr);
    args.add(e_lo.ptr);
    args.add(e_hi.ptr);
    args.add(half_v);
    args.add(a);
    args.add(out.ptr);
    const w4 = (width + 3) / 4;
    try launch(f.embed, .{ .grid = .{ .x = (w4 + 63) / 64, .y = rows }, .block = .{ .x = 64 } }, s, &args);
}

pub fn norm(f: *const Funcs, s: Stream, resid: Ref, x: Ref, w: Ref, out: Ref, a: NormArgs) !void {
    var args = Args{};
    args.add(resid.ptr);
    args.add(x.ptr);
    args.add(w.ptr);
    args.add(a);
    args.add(out.ptr);
    try launch(f.norm, .{ .grid = .{ .x = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn norm16(f: *const Funcs, s: Stream, x: Ref, w: Ref, out: Ref, a: NormArgs) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(w.ptr);
    args.add(a);
    args.add(out.ptr);
    try launch(f.norm16, .{ .grid = .{ .x = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn conv(f: *const Funcs, s: Stream, x: Ref, d_dyn: Ref, base: Ref, out: Ref, a: ConvArgs) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(d_dyn.ptr);
    args.add(base.ptr);
    args.add(a);
    args.add(out.ptr);
    try launch(f.conv, .{ .grid = .{ .x = (a.width + 255) / 256, .y = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn convAddNorm(f: *const Funcs, s: Stream, resid: Ref, x: Ref, d_dyn: Ref, base: Ref, nw: Ref, out: Ref, a: ConvNormArgs) !void {
    var args = Args{};
    args.add(resid.ptr);
    args.add(x.ptr);
    args.add(d_dyn.ptr);
    args.add(base.ptr);
    args.add(nw.ptr);
    args.add(a);
    args.add(out.ptr);
    try launch(f.conv_add_norm, .{ .grid = .{ .x = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn prepConfig(a: PrepArgs) cuda.Config {
    return .{ .grid = .{ .x = a.heads + a.kv_heads, .y = a.rows }, .block = .{ .x = 32 } };
}

pub fn prepArgs(x: Ref, qw: Ref, kw: Ref, q: Ref, k: Ref, v: Ref, a: PrepArgs) Args {
    var args = Args{};
    args.add(x.ptr);
    args.add(qw.ptr);
    args.add(kw.ptr);
    args.add(a);
    args.add(q.ptr);
    args.add(k.ptr);
    args.add(v.ptr);
    return args;
}

pub fn prep(f: *const Funcs, s: Stream, x: Ref, qw: Ref, kw: Ref, q: Ref, k: Ref, v: Ref, a: PrepArgs) !void {
    var args = prepArgs(x, qw, kw, q, k, v, a);
    try launch(f.prep, prepConfig(a), s, &args);
}

pub fn attendConfig(a: VecArgs) cuda.Config {
    const g: u32 = a.heads / a.groups;
    return .{ .grid = .{ .x = a.groups, .y = a.rows, .z = a.blocks }, .block = .{ .x = 32, .y = g } };
}

pub fn attendArgs(q: Ref, k: Ref, v: Ref, pm: Ref, pl: Ref, po: Ref, a: VecArgs) Args {
    var args = Args{};
    args.add(q.ptr);
    args.add(k.ptr);
    args.add(v.ptr);
    args.add(a);
    args.add(pm.ptr);
    args.add(pl.ptr);
    args.add(po.ptr);
    return args;
}

pub fn attend(f: *const Funcs, s: Stream, q: Ref, k: Ref, v: Ref, pm: Ref, pl: Ref, po: Ref, a: VecArgs) !void {
    var args = attendArgs(q, k, v, pm, pl, po, a);
    try launch(f.attend, attendConfig(a), s, &args);
}

pub fn attendMergeConfig(a: VecArgs) cuda.Config {
    return .{ .grid = .{ .x = a.heads, .y = a.rows }, .block = .{ .x = 32 } };
}

pub fn attendMergeArgs(pm: Ref, pl: Ref, po: Ref, o: Ref, a: VecArgs) Args {
    var args = Args{};
    args.add(pm.ptr);
    args.add(pl.ptr);
    args.add(po.ptr);
    args.add(a);
    args.add(o.ptr);
    return args;
}

pub fn attendMerge(f: *const Funcs, s: Stream, pm: Ref, pl: Ref, po: Ref, o: Ref, a: VecArgs) !void {
    var args = attendMergeArgs(pm, pl, po, o, a);
    try launch(f.attend_merge, attendMergeConfig(a), s, &args);
}

pub fn silu(f: *const Funcs, s: Stream, gu: Ref, act: Ref, rows: u32, width: u32) !void {
    const a = ActArgs{ .rows = rows, .width = width };
    var args = Args{};
    args.add(gu.ptr);
    args.add(a);
    args.add(act.ptr);
    try launch(f.silu, .{ .grid = .{ .x = (width + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn topk32Part(f: *const Funcs, s: Stream, logits: Ref, pval: Ref, pid: Ref, lut: Ref, a: TopkArgs) !void {
    var args = Args{};
    args.add(logits.ptr);
    args.add(a);
    args.add(pval.ptr);
    args.add(pid.ptr);
    args.add(lut.ptr);
    try launch(f.topk32_part, .{ .grid = .{ .x = a.chunks, .y = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn topk32Join(f: *const Funcs, s: Stream, pval: Ref, pid: Ref, tval: Ref, tid: Ref, a: TopkArgs) !void {
    var args = Args{};
    args.add(pval.ptr);
    args.add(pid.ptr);
    args.add(a);
    args.add(tval.ptr);
    args.add(tid.ptr);
    try launch(f.topk32_join, .{ .grid = .{ .x = a.rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn walkConfig() cuda.Config {
    return .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } };
}

pub fn walkArgs(tval: Ref, tid: Ref, hid: Ref, pred_cb: Ref, succ_cb: Ref, seq: Ref, probs: Ref, a: WalkArgs) Args {
    var args = Args{};
    args.add(tval.ptr);
    args.add(tid.ptr);
    args.add(hid.ptr);
    args.add(pred_cb.ptr);
    args.add(succ_cb.ptr);
    args.add(a);
    args.add(seq.ptr);
    args.add(probs.ptr);
    return args;
}

pub fn walk(f: *const Funcs, s: Stream, tval: Ref, tid: Ref, hid: Ref, pred_cb: Ref, succ_cb: Ref, seq: Ref, probs: Ref, a: WalkArgs) !void {
    var args = walkArgs(tval, tid, hid, pred_cb, succ_cb, seq, probs, a);
    try launch(f.walk, walkConfig(), s, &args);
}

pub fn treeWalkArgs(tval: Ref, tid: Ref, hid: Ref, pred_cb: Ref, succ_cb: Ref, seq: Ref, probs: Ref, parents: Ref, a: TreeWalkArgs) Args {
    var args = Args{};
    args.add(tval.ptr);
    args.add(tid.ptr);
    args.add(hid.ptr);
    args.add(pred_cb.ptr);
    args.add(succ_cb.ptr);
    args.add(a);
    args.add(seq.ptr);
    args.add(probs.ptr);
    args.add(parents.ptr);
    return args;
}

pub fn treeWalk(f: *const Funcs, s: Stream, tval: Ref, tid: Ref, hid: Ref, pred_cb: Ref, succ_cb: Ref, seq: Ref, probs: Ref, parents: Ref, a: TreeWalkArgs) !void {
    var args = treeWalkArgs(tval, tid, hid, pred_cb, succ_cb, seq, probs, parents, a);
    try launch(f.tree_walk, walkConfig(), s, &args);
}

test "NemoChonk CUDA DFlash2 kernel ABI sizes match CUDA structs" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(NormArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(ConvArgs));
    try t.expectEqual(@as(usize, 28), @sizeOf(ConvNormArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(PrepArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(VecArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(TopkArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(WalkArgs));
    try t.expectEqual(@as(usize, 40), @sizeOf(TreeWalkArgs));
}
