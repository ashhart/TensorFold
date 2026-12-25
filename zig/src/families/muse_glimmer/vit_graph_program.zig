//! The eager ViT encode's launch program as data: rendered to its source lines, expanded to bound graph nodes.
const std = @import("std");
const vg = @import("vit_graph.zig");

const Buf = vg.Buf;
const Error = vg.Error;

/// Weights the encode copies into its slab, named as `encode` names the slab pointer it gets back.
pub const W = enum(u8) { pw_p, pe_p, ln_pre_w, ln_pre_b, n1_w, n1_b, q_w, q_b, k_w, k_b, v_w, v_b, pr_w, pr_b, n2_w, n2_b, f1_w, f1_b, f2_w, f2_b, ln_post_w, ln_post_b, af1_w, af2_w, pj_w };
const w_src = [_][]const u8{ "v.patch_w", "v.pos_emb", "v.ln_pre_w", "v.ln_pre_b", "lw.norm1_w", "lw.norm1_b", "lw.q_w", "lw.q_b", "lw.k_w", "lw.k_b", "lw.v_w", "lw.v_b", "lw.proj_w", "lw.proj_b", "lw.norm2_w", "lw.norm2_b", "lw.fc1_w", "lw.fc1_b", "lw.fc2_w", "lw.fc2_b", "v.ln_post_w", "v.ln_post_b", "v.adapter_fc1_w", "v.adapter_fc2_w", "v.proj_w" };

pub const Rows = enum { patches, out };
pub const Dim = enum { D, F, P, H, O };

pub const Step = union(enum) {
    upload: Buf,
    reset,
    put: W,
    patch_embed,
    layer_norm: struct { x: Buf, w: W, b: W, y: Buf },
    project: struct { rows: Rows, x: Buf, w: W, out: Buf, od: Dim, id: Dim },
    add_bias: struct { y: Buf, b: W },
    rope2d,
    attn,
    bias_res_add: struct { upd: Buf, b: W },
    bias_gelu: struct { y: Buf, b: W },
    permute: struct { src: Buf, dst: Buf, idx: Buf },
    video_pool,
    pixel_shuffle,
    gelu: struct { y: Buf },
    rms,
    sync,
    layers_open,
    pool_open,
    close,
    cur_init,
    cur_pool,
};

/// One line of `encode` that launches, copies, synchronizes or nests: depth 2 is the body, 3 a loop or branch.
pub const Line = struct { depth: u8, step: Step };

fn ln(x: Buf, w: W, b: W, y: Buf) Step {
    return .{ .layer_norm = .{ .x = x, .w = w, .b = b, .y = y } };
}

fn pj(rows: Rows, x: Buf, w: W, out: Buf, od: Dim, id: Dim) Step {
    return .{ .project = .{ .rows = rows, .x = x, .w = w, .out = out, .od = od, .id = id } };
}

fn at(comptime depth: u8, comptime steps: []const Step) []const Line {
    comptime var out: [steps.len]Line = undefined;
    inline for (steps, 0..) |s, i| out[i] = .{ .depth = depth, .step = s };
    const frozen = out;
    return &frozen;
}

/// `Vision.encode` from its first upload to its closing synchronize, in order (tests check it against the source).
pub const program: []const Line = at(2, &.{
    .{ .upload = .pixels },               .{ .upload = .perm },                                        .{ .upload = .inv_perm },
    .{ .upload = .seg },                  .{ .upload = .cos },                                         .{ .upload = .sin },
    .reset,                               .{ .put = .pw_p },                                           .{ .put = .pe_p },
    .{ .put = .ln_pre_w },                .{ .put = .ln_pre_b },                                       .patch_embed,
    ln(.x_a, .ln_pre_w, .ln_pre_b, .x_b), .{ .permute = .{ .src = .x_b, .dst = .x_a, .idx = .perm } }, .layers_open,
}) ++ at(3, &.{
    .reset,                                          .{ .put = .n1_w },                        .{ .put = .n1_b },
    .{ .put = .q_w },                                .{ .put = .q_b },                         .{ .put = .k_w },
    .{ .put = .k_b },                                .{ .put = .v_w },                         .{ .put = .v_b },
    .{ .put = .pr_w },                               .{ .put = .pr_b },                        .{ .put = .n2_w },
    .{ .put = .n2_b },                               .{ .put = .f1_w },                        .{ .put = .f1_b },
    .{ .put = .f2_w },                               .{ .put = .f2_b },                        ln(.x_a, .n1_w, .n1_b, .x_b),
    pj(.patches, .x_b, .q_w, .q, .D, .D),            .{ .add_bias = .{ .y = .q, .b = .q_b } }, pj(.patches, .x_b, .k_w, .k, .D, .D),
    .{ .add_bias = .{ .y = .k, .b = .k_b } },        pj(.patches, .x_b, .v_w, .v, .D, .D),     .{ .add_bias = .{ .y = .v, .b = .v_b } },
    .rope2d,                                         .attn,                                    pj(.patches, .x_b, .pr_w, .q, .D, .D),
    .{ .bias_res_add = .{ .upd = .q, .b = .pr_b } }, ln(.x_a, .n2_w, .n2_b, .x_b),             pj(.patches, .x_b, .f1_w, .mlp, .F, .D),
    .{ .bias_gelu = .{ .y = .mlp, .b = .f1_b } },    pj(.patches, .mlp, .f2_w, .q, .D, .F),    .{ .bias_res_add = .{ .upd = .q, .b = .f2_b } },
}) ++ at(2, &.{
    .close,                 .{ .permute = .{ .src = .x_a, .dst = .x_b, .idx = .inv_perm } },
    .reset,                 .{ .put = .ln_post_w },
    .{ .put = .ln_post_b }, ln(.x_b, .ln_post_w, .ln_post_b, .x_a),
    .cur_init,              .pool_open,
}) ++ at(3, &.{ .video_pool, .cur_pool }) ++ at(2, &.{
    .close,                              .pixel_shuffle,                       .reset,
    .{ .put = .af1_w },                  pj(.out, .mlp, .af1_w, .ad1, .P, .O), .{ .gelu = .{ .y = .ad1 } },
    .reset,                              .{ .put = .af2_w },                   pj(.out, .ad1, .af2_w, .ad2, .P, .P),
    .{ .gelu = .{ .y = .ad2 } },         .reset,                               .{ .put = .pj_w },
    pj(.out, .ad2, .pj_w, .mlp, .H, .P), .rms,                                 .sync,
});

fn bufName(b: Buf) []const u8 {
    return switch (b) {
        .pixels => "pixels_dev.ptr",
        .x_a => "x_a.ptr",
        .x_b => "x_b.ptr",
        .q => "q_dev.ptr",
        .k => "k_dev.ptr",
        .v => "v_dev.ptr",
        .mlp => "mlp_dev.ptr",
        .ad1 => "ad1_dev.ptr",
        .ad2 => "ad2_dev.ptr",
        .perm => "perm_dev.ptr",
        .inv_perm => "inv_perm_dev.ptr",
        .seg => "seg_dev.ptr",
        .cos => "cos_dev.ptr",
        .sin => "sin_dev.ptr",
        .slab, .dst, .workspace => unreachable,
    };
}

fn hostName(b: Buf) []const u8 {
    return switch (b) {
        .pixels => "pixels",
        .perm => "perm",
        .inv_perm => "inv_perm",
        .seg => "bounds",
        .cos => "cos_tbl",
        .sin => "sin_tbl",
        else => unreachable,
    };
}

fn dimName(d: Dim) []const u8 {
    return switch (d) {
        .D => "D_u32",
        .F => "F_u32",
        .P => "P_u32",
        .H => "H_u32",
        .O => "v.cfg.out_hidden_size",
    };
}

fn rowsName(r: Rows) []const u8 {
    return if (r == .patches) "n_patches" else "out_tokens";
}

/// The exact source text of one program line, without its indentation.
pub fn render(buf: []u8, s: Step) ![]const u8 {
    const f = std.fmt.bufPrint;
    return switch (s) {
        .upload => |b| f(buf, "try uploadAsync(v.d, s, {s}, std.mem.sliceAsBytes({s}));", .{ bufName(b), hostName(b) }),
        .reset => "slab.reset();",
        .put => |w| f(buf, "const {s} = try slab.put({s});", .{ @tagName(w), w_src[@backingInt(w)] }),
        .patch_embed => "try v.ops.launchPatchEmbed(s, pixels_dev.ptr, pw_p, pe_p, x_a.ptr, n_patches, K_p, D_u32, gh, gw, v.cfg.pos_emb_height, v.cfg.pos_emb_width, v.cfg.use_ij_pos_encoding);",
        .layer_norm => |l| f(buf, "try v.ops.launchLayerNorm(s, {s}, {s}, {s}, {s}, n_patches, D_u32, v.cfg.layer_norm_eps);", .{ bufName(l.x), @tagName(l.w), @tagName(l.b), bufName(l.y) }),
        .project => |p| f(buf, "try lin.project(s, {s}, {s}, {s}, {s}, {s}, {s}, false);", .{ rowsName(p.rows), bufName(p.x), @tagName(p.w), bufName(p.out), dimName(p.od), dimName(p.id) }),
        .add_bias => |a| f(buf, "try v.ops.launchAddBias(s, {s}, {s}, n_patches, D_u32);", .{ bufName(a.y), @tagName(a.b) }),
        .rope2d => "try v.ops.launchRope2d(s, q_dev.ptr, k_dev.ptr, cos_dev.ptr, sin_dev.ptr, n_patches, v.cfg.num_attention_heads, v.cfg.headDim(), @intCast(half_d));",
        .attn => "try v.ops.launchAttn(s, q_dev.ptr, k_dev.ptr, v_dev.ptr, x_b.ptr, seg_dev.ptr, n_patches, v.cfg.num_attention_heads, v.cfg.headDim(), v.cfg.is_full_layer[li], sm_scale);",
        .bias_res_add => |a| f(buf, "try v.ops.launchBiasResAdd(s, x_a.ptr, {s}, {s}, n_patches, D_u32);", .{ bufName(a.upd), @tagName(a.b) }),
        .bias_gelu => |a| f(buf, "try v.ops.launchBiasGelu(s, {s}, {s}, n_patches, F_u32);", .{ bufName(a.y), @tagName(a.b) }),
        .permute => |p| f(buf, "try v.ops.launchPermute(s, {s}, {s}, {s}, n_patches, D_u32);", .{ bufName(p.src), bufName(p.dst), bufName(p.idx) }),
        .video_pool => "try v.ops.launchVideoPool(s, x_a.ptr, x_b.ptr, gh, gw, D_u32);",
        .pixel_shuffle => "try v.ops.launchPixelShuffle(s, cur_ptr, mlp_dev.ptr, cur_gh, cur_gw, D_u32);",
        .gelu => |g| f(buf, "try v.ops.launchGelu(s, {s}, out_tokens, P_u32);", .{bufName(g.y)}),
        .rms => "try v.ops.launchRmsNormWeightless(s, mlp_dev.ptr, dst_ptr, out_tokens, H_u32, v.cfg.perception_norm_eps);",
        .sync => "try s.synchronize();",
        .layers_open => "for (v.layers, 0..) |lw, li| {",
        .pool_open => "if (pool_factor == 2) {",
        .close => "}",
        .cur_init => "var cur_ptr = x_a.ptr;",
        .cur_pool => "cur_ptr = x_b.ptr;",
    };
}

fn kept(line: []const u8) bool {
    const prefixes = [_][]const u8{ "try uploadAsync(", "try v.ops.", "try lin.project(", "try s.synchronize();", "slab.reset();", "for (v.layers", "if (pool_factor == 2)", "var cur_ptr", "cur_ptr = " };
    for (prefixes) |p| if (std.mem.startsWith(u8, line, p)) return true;
    return std.mem.eql(u8, line, "}") or std.mem.indexOf(u8, line, " = try slab.put(") != null;
}

/// The launch, copy, sync and nesting lines of `encode` in a source file, each with its leading spaces kept.
pub fn eagerLines(src: []const u8, out: [][]const u8) ![][]const u8 {
    const start = std.mem.indexOf(u8, src, "\n    pub fn encode(") orelse return error.NoEncode;
    const stop = std.mem.indexOfPos(u8, src, start, "\n        return out_tokens;") orelse return error.NoEncode;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, src[start + 1 .. stop], '\n');
    while (it.next()) |raw| {
        if (!kept(std.mem.trim(u8, raw, " "))) continue;
        if (n == out.len) return error.NoRoom;
        out[n] = raw;
        n += 1;
    }
    return out[0..n];
}

/// A weight's bf16 bytes as `Vision.open` expects its tensor's shape.
pub fn wBytes(g: *const vg.Geometry, w: W) Error!u64 {
    const d: u64 = g.hidden;
    const f: u64 = g.inter;
    const p: u64 = g.proj;
    return vg.mul(&.{ 2, switch (w) {
        .pw_p => try vg.mul(&.{ d, g.patch_in }),
        .pe_p => try vg.mul(&.{ g.pos_h, g.pos_w, d }),
        .ln_pre_w, .ln_pre_b, .n1_w, .n1_b, .q_b, .k_b, .v_b, .pr_b, .n2_w, .n2_b, .f2_b, .ln_post_w, .ln_post_b => d,
        .q_w, .k_w, .v_w, .pr_w => try vg.mul(&.{ d, d }),
        .f1_w, .f2_w => try vg.mul(&.{ f, d }),
        .f1_b => f,
        .af1_w => try vg.mul(&.{ p, g.out }),
        .af2_w => try vg.mul(&.{ p, p }),
        .pj_w => try vg.mul(&.{ g.text, p }),
    } });
}

/// `Vision.open`'s slab: the widest of the stem, one layer and the tail, rounded to 4 KiB.
pub fn slabBytes(g: *const vg.Geometry) Error!u64 {
    var layer: u64 = 0;
    for (@backingInt(W.n1_w)..@backingInt(W.f2_b) + 1) |i| layer = try vg.add(try vg.alignUp(layer, 256), try wBytes(g, @fromBackingInt(@intCast(i))));
    var stem: u64 = 1024;
    for ([_]W{ .pw_p, .pe_p, .ln_pre_w, .ln_pre_b }) |w| stem = try vg.add(stem, try vg.alignUp(try wBytes(g, w), 256));
    const tail = try vg.add(@max(try wBytes(g, .af1_w), try wBytes(g, .af2_w), try wBytes(g, .pj_w)), 1024);
    return vg.alignUp(@max(layer, stem, tail), 4096);
}

pub const Kind = enum { upload, copy, patch_embed, layer_norm, project, add_bias, rope2d, attn, bias_res_add, bias_gelu, permute, video_pool, pixel_shuffle, gelu, rms, sync };
pub const Ext = struct { buf: Buf, off: u64 = 0, bytes: u64 };

/// One bound launch or copy: its parameter words in launch order and the byte ranges it reads or writes.
pub const Node = struct {
    kind: Kind,
    layer: u16 = 0,
    words: [12]u64 = @splat(0),
    n: u8 = 0,
    ext: [5]Ext = @splat(.{ .buf = .pixels, .bytes = 0 }), // zeroed past n_ext, so nodes compare whole
    n_ext: u8 = 0,
    out_word: ?u8 = null, // the word holding `dst`: the one parameter a replay patches

    pub fn word(x: *Node, v: u64) void {
        x.words[x.n] = v;
        x.n += 1;
    }

    pub fn touch(x: *Node, b: Buf, off: u64, bytes: u64) void {
        x.ext[x.n_ext] = .{ .buf = b, .off = off, .bytes = bytes };
        x.n_ext += 1;
    }
};

/// A program's nodes as a replay runs them: input uploads first (outside the graph), the body, then the sync.
pub const Split = struct { inputs: []const Node, body: []const Node, tail: []const Node };

pub fn split(nodes: []const Node) error{VisionGraphBody}!Split {
    var first: usize = 0;
    while (first < nodes.len and nodes[first].kind == .upload) first += 1;
    if (nodes.len == first or nodes[nodes.len - 1].kind != .sync) return error.VisionGraphBody;
    const body = nodes[first .. nodes.len - 1];
    for (body) |x| if (x.kind == .upload or x.kind == .sync) return error.VisionGraphBody; // a host step mid-graph
    return .{ .inputs = nodes[0..first], .body = body, .tail = nodes[nodes.len - 1 ..] };
}

pub const SlotKind = enum { input, output };

/// A parameter a replay touches: an input upload's fixed device slot (refilled first) or the patched output.
pub const Slot = struct { node: u32, word: u8, kind: SlotKind };

pub fn slots(a: std.mem.Allocator, s: Split) ![]Slot {
    var out: std.ArrayList(Slot) = .empty;
    errdefer out.deinit(a);
    for (s.inputs, 0..) |_, i| try out.append(a, .{ .node = @intCast(i), .word = 0, .kind = .input });
    for (s.body, 0..) |x, i| if (x.out_word) |w| try out.append(a, .{ .node = @intCast(i), .word = w, .kind = .output });
    return out.toOwnedSlice(a);
}

/// A held body made ready for another encode of its key: only output slots change.
pub fn rebind(body: []Node, table: []const Slot, dst: u64) void {
    for (table) |s| if (s.kind == .output) {
        body[s.node].words[s.word] = dst;
    };
}
