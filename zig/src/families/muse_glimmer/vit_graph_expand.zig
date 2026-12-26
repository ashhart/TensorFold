//! Runs the ViT launch program for one shape and bindings: every node's parameter words and byte ranges, in order.
const std = @import("std");
const vg = @import("vit_graph.zig");
const vp = @import("vit_graph_program.zig");

const Buf = vg.Buf;
const Node = vp.Node;

const Ctx = struct {
    g: *const vg.Geometry,
    s: vg.Shape,
    b: vg.Bindings,
    arena: vg.Arena,
    slab_cap: u64,
    n: u64,
    out_tok: u64,
    woff: [std.enums.values(vp.W).len]u64 = @splat(0),
    slab_at: u64 = 0,
    cur: Buf = .x_a,

    fn ptr(c: *const Ctx, b: Buf) u64 {
        return switch (b) {
            .slab, .workspace => unreachable,
            .dst => c.b.dst,
            else => c.b.arena + c.arena.part(b).offset,
        };
    }

    fn wptr(c: *const Ctx, w: vp.W) u64 {
        return c.b.slab + c.woff[@backingInt(w)];
    }

    fn weight(c: *const Ctx, x: *Node, w: vp.W) void {
        x.word(c.wptr(w));
        x.touch(.slab, c.woff[@backingInt(w)], vp.wBytes(c.g, w) catch unreachable); // bounded by slabBytes
    }

    fn rows(c: *const Ctx, r: vp.Rows) u64 {
        return if (r == .patches) c.n else c.out_tok;
    }

    fn dim(c: *const Ctx, d: vp.Dim) u64 {
        return switch (d) {
            .D => c.g.hidden,
            .F => c.g.inter,
            .P => c.g.proj,
            .H => c.g.text,
            .O => c.g.out,
        };
    }
};

fn bits(v: f32) u64 {
    return @as(u32, @bitCast(v));
}

/// The nodes `encode` issues for shape `s` with buffers at `b`; a copy past the slab is refused, as eagerly.
pub fn expand(a: std.mem.Allocator, g: *const vg.Geometry, s: vg.Shape, b: vg.Bindings) ![]Node {
    const arena = try vg.Arena.init(g, s);
    var c: Ctx = .{ .g = g, .s = s, .b = b, .arena = arena, .slab_cap = try vp.slabBytes(g), .n = try s.patches(), .out_tok = s.outTokens() };
    var out: std.ArrayList(Node) = .empty;
    errdefer out.deinit(a);
    try run(a, &c, vp.program, 0, &out);
    return out.toOwnedSlice(a);
}

/// The index just past the `close` matching the opener at `open`.
fn closeOf(prog: []const vp.Line, open: usize) usize {
    var i = open + 1;
    while (i < prog.len) : (i += 1) if (prog[i].step == .close and prog[i].depth == prog[open].depth) return i;
    unreachable;
}

fn run(a: std.mem.Allocator, c: *Ctx, prog: []const vp.Line, layer: u16, out: *std.ArrayList(Node)) !void {
    var i: usize = 0;
    while (i < prog.len) : (i += 1) {
        switch (prog[i].step) {
            .layers_open => {
                const end = closeOf(prog, i);
                for (0..c.g.layers) |li| try run(a, c, prog[i + 1 .. end], @intCast(li), out);
                i = end;
            },
            .pool_open => {
                const end = closeOf(prog, i);
                if (c.s.pool == 2) try run(a, c, prog[i + 1 .. end], layer, out);
                i = end;
            },
            .close => unreachable,
            .reset => c.slab_at = 0,
            .cur_init => c.cur = .x_a,
            .cur_pool => c.cur = .x_b,
            else => |st| try out.append(a, try node(c, st, layer)),
        }
    }
}

fn node(c: *Ctx, st: vp.Step, layer: u16) !Node {
    const g = c.g;
    const n = c.n;
    const d: u64 = g.hidden;
    const row = n * d * 2;
    const half: u64 = g.head_dim / 2;
    var x: Node = .{ .kind = .sync, .layer = layer };
    switch (st) {
        .upload => |b| {
            x.kind = .upload;
            const bytes = c.arena.part(b).size;
            x.word(c.ptr(b));
            x.word(bytes);
            x.touch(b, 0, bytes);
        },
        .put => |w| {
            x.kind = .copy;
            const off = try vg.alignUp(c.slab_at, 256);
            const bytes = try vp.wBytes(g, w);
            if (try vg.add(off, bytes) > c.slab_cap) return error.VisionGraphSlab;
            c.slab_at = off + bytes;
            c.woff[@backingInt(w)] = off;
            x.word(c.b.slab + off);
            x.word(@as(u64, @backingInt(w)) | @as(u64, layer) << 8); // the host tensor copied: weight and layer
            x.word(bytes);
            x.touch(.slab, off, bytes);
        },
        .patch_embed => {
            x.kind = .patch_embed;
            x.word(c.ptr(.pixels));
            x.touch(.pixels, 0, n * g.patch_in * 4);
            c.weight(&x, .pw_p);
            c.weight(&x, .pe_p);
            x.word(c.ptr(.x_a));
            x.touch(.x_a, 0, row);
            for ([_]u64{ n, g.patch_in, d, c.s.gh, c.s.gw, g.pos_h, g.pos_w, @intFromBool(g.use_ij) }) |v| x.word(v);
        },
        .layer_norm => |l| {
            x.kind = .layer_norm;
            x.word(c.ptr(l.x));
            x.touch(l.x, 0, row);
            c.weight(&x, l.w);
            c.weight(&x, l.b);
            x.word(c.ptr(l.y));
            x.touch(l.y, 0, row);
            for ([_]u64{ n, d, bits(g.ln_eps) }) |v| x.word(v);
        },
        .project => |p| {
            x.kind = .project;
            const r = c.rows(p.rows);
            const od = c.dim(p.od);
            const id = c.dim(p.id);
            x.word(r);
            x.word(c.ptr(p.x));
            x.touch(p.x, 0, r * id * 2);
            c.weight(&x, p.w);
            x.word(c.ptr(p.out));
            x.touch(p.out, 0, r * od * 2);
            for ([_]u64{ od, id, c.b.workspace }) |v| x.word(v);
        },
        .add_bias => |ab| {
            x.kind = .add_bias;
            x.word(c.ptr(ab.y));
            x.touch(ab.y, 0, row);
            c.weight(&x, ab.b);
            for ([_]u64{ n, d }) |v| x.word(v);
        },
        .rope2d => {
            x.kind = .rope2d;
            for ([_]Buf{ .q, .k }) |b| {
                x.word(c.ptr(b));
                x.touch(b, 0, row);
            }
            for ([_]Buf{ .cos, .sin }) |b| {
                x.word(c.ptr(b));
                x.touch(b, 0, n * half * 4);
            }
            for ([_]u64{ n, g.heads, g.head_dim, half }) |v| x.word(v);
        },
        .attn => {
            x.kind = .attn;
            for ([_]Buf{ .q, .k, .v, .x_b }) |b| {
                x.word(c.ptr(b));
                x.touch(b, 0, row);
            }
            x.word(c.ptr(.seg));
            x.touch(.seg, 0, n * 2 * 4);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.head_dim)));
            for ([_]u64{ n, g.heads, g.head_dim, @intFromBool(g.full[layer]), bits(scale) }) |v| x.word(v);
        },
        .bias_res_add => |r| {
            x.kind = .bias_res_add;
            x.word(c.ptr(.x_a));
            x.touch(.x_a, 0, row);
            x.word(c.ptr(r.upd));
            x.touch(r.upd, 0, row);
            c.weight(&x, r.b);
            for ([_]u64{ n, d }) |v| x.word(v);
        },
        .bias_gelu => |bg| {
            x.kind = .bias_gelu;
            x.word(c.ptr(bg.y));
            x.touch(bg.y, 0, n * g.inter * 2);
            c.weight(&x, bg.b);
            for ([_]u64{ n, g.inter }) |v| x.word(v);
        },
        .permute => |p| {
            x.kind = .permute;
            for ([_]Buf{ p.src, p.dst }) |b| {
                x.word(c.ptr(b));
                x.touch(b, 0, row);
            }
            x.word(c.ptr(p.idx));
            x.touch(p.idx, 0, n * 4);
            for ([_]u64{ n, d }) |v| x.word(v);
        },
        .video_pool => {
            x.kind = .video_pool;
            x.word(c.ptr(.x_a));
            x.touch(.x_a, 0, row);
            x.word(c.ptr(.x_b));
            x.touch(.x_b, 0, (c.s.gh / 2) * (c.s.gw / 2) * d * 2);
            for ([_]u64{ c.s.gh, c.s.gw, d }) |v| x.word(v);
        },
        .pixel_shuffle => {
            x.kind = .pixel_shuffle;
            const p = c.s.pooled();
            x.word(c.ptr(c.cur));
            x.touch(c.cur, 0, @as(u64, p[0]) * p[1] * d * 2);
            x.word(c.ptr(.mlp));
            x.touch(.mlp, 0, c.out_tok * 4 * d * 2);
            for ([_]u64{ p[0], p[1], d }) |v| x.word(v);
        },
        .gelu => |gl| {
            x.kind = .gelu;
            x.word(c.ptr(gl.y));
            x.touch(gl.y, 0, c.out_tok * g.proj * 2);
            for ([_]u64{ c.out_tok, g.proj }) |v| x.word(v);
        },
        .rms => {
            x.kind = .rms;
            const bytes = c.out_tok * g.text * 2;
            x.word(c.ptr(.mlp));
            x.touch(.mlp, 0, bytes);
            x.out_word = x.n;
            x.word(c.ptr(.dst));
            x.touch(.dst, 0, bytes);
            for ([_]u64{ c.out_tok, g.text, bits(g.norm_eps) }) |v| x.word(v);
        },
        .sync => x.kind = .sync,
        .reset, .layers_open, .pool_open, .close, .cur_init, .cur_pool => unreachable,
    }
    return x;
}
