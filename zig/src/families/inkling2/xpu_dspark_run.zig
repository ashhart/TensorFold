//! Inkling 2's DSpark drafter on the Intel GPU: absorbing tapped rows into a slot's rings, and the block pass.
const std = @import("std");
const dsp = @import("xpu_dspark.zig");
const dw = @import("xpu_dspark_weights.zig");
const ds = @import("xpu_dspark_state.zig");
const fwd = @import("xpu_forward.zig");
const glue = @import("xpu_glue.zig");
const proj = @import("xpu_proj.zig");

pub const Ptr = glue.Ptr;
const at = glue.at;
const block = dsp.block;
const gamma = dsp.gamma;
const rows_max = dsp.win_rows;
const query = dsp.heads * dsp.head_dim;
const kv = dsp.kv_heads * dsp.head_dim;

fn p(a: u64) Ptr {
    return @ptrFromInt(a);
}

fn cdiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// The target's tensors the drafter shares: its embedding table and norm, unembedding and the unembedding's tiles.
pub const Target = struct { embed: u64, embed_norm: u64, unembed: u64, head_tiles: u64 };

/// What a draft leaves: the tokens and the chance each lands (the running product of the steps' best probabilities).
pub const Drafts = struct { tokens: [gamma]u32 = @splat(0), chances: [gamma]f64 = @splat(0), n: u32 = 0 };

/// Dev: the forward's (xpu_dev), with Pool; `Scratch` comes from `a.alloc(bytes) !Ptr`.
pub fn Drafter(comptime Dev: type) type {
    const F = fwd.Forward(Dev);
    const D = dsp.Dspark(Dev);
    const St = ds.State(Dev.Pool);
    return struct {
        const Self = @This();
        pub const State = St;
        pub const Kernels = D.Kernels;

        const Buffers = struct {
            ctx: Ptr,
            kvp: Ptr,
            h0: Ptr,
            resid: Ptr,
            a: Ptr,
            qkv: Ptr,
            qo: Ptr,
            ao: Ptr,
            oo: Ptr,
            gu: Ptr,
            act: Ptr,
            mm: Ptr,
            hid: Ptr,
            base: Ptr,
            fb: Ptr,
            pv: Ptr,
            pid: Ptr,
            ps: Ptr,
            tok: Ptr,
            conf: Ptr,
            state: Ptr,
            latent: Ptr,
            rx: Ptr,
            rpr: Ptr,
            po: Ptr,
            pml: Ptr,
        };

        ctx: *const Dev.Context,
        stream: Dev.Stream,
        fk: *const F.Kernels,
        g: dsp.Geometry,
        k: D.Kernels,
        head: dw.Head,
        st: St,
        t: Target,
        b: Buffers,
        /// First position a slot's rings hold (a context that began past 0: its keys before are not there).
        from: [ds.max_slots]u32 = @splat(0),
        /// Host staging the card reads from and writes to: the anchor, then the block's tokens and chances.
        pin: [24]u32 = @splat(0),
        /// The taps of a prompt chunk wider than a slot's window: four planes of `prompt_rows` rows (0: none).
        prompt_taps: Ptr = null,
        prompt_rows: u32 = 0,

        /// The drafter over `head` (its weights are the caller's) for `nslots` slots of `cap` tokens; scratch from `a`.
        pub fn init(gpa: std.mem.Allocator, ctx: *const Dev.Context, stream: Dev.Stream, fk: *const F.Kernels, image: []const u8, g: dsp.Geometry, target: Target, head: dw.Head, cap: u32, nslots: u32, a: anytype) !Self {
            var k = try D.Kernels.load(ctx, image, g);
            errdefer k.unload();
            var st = try St.init(gpa, .{ .ctx = ctx, .stream = stream }, g, cap, nslots);
            errdefer st.deinit();
            const v: usize = g.vocab;
            const c: usize = g.hidden;
            const splits = dsp.Geometry.splits(cap);
            const b: Buffers = .{
                .ctx = try a.alloc(rows_max * c * 2),
                .kvp = try a.alloc(rows_max * 2 * kv * 2),
                .h0 = try a.alloc(block * c * 2),
                .resid = try a.alloc(block * c * 2),
                .a = try a.alloc(block * c * 2),
                .qkv = try a.alloc(block * (query + 2 * kv) * 2),
                .qo = try a.alloc(block * query * 2),
                .ao = try a.alloc(block * query * 2),
                .oo = try a.alloc(block * c * 2),
                .gu = try a.alloc(2 * block * g.inter * 2),
                .act = try a.alloc(block * g.inter * 2),
                .mm = try a.alloc(block * c * 2),
                .hid = try a.alloc(block * c * 2),
                .base = try a.alloc(gamma * v * 2),
                .fb = try a.alloc(v * 2),
                .pv = try a.alloc(g.chunks() * 4),
                .pid = try a.alloc(g.chunks() * 4),
                .ps = try a.alloc(g.chunks() * 4),
                .tok = try a.alloc(32),
                .conf = try a.alloc(32),
                .state = try a.alloc(g.rank * 2),
                .latent = try a.alloc(g.rank * 2),
                .rx = try a.alloc((2 * g.rank + 2 * c) * 2),
                .rpr = try a.alloc(3 * g.rank * 2),
                .po = try a.alloc(@as(usize, dsp.kv_heads) * splits * block * 3 * dsp.head_dim * 4),
                .pml = try a.alloc(@as(usize, dsp.kv_heads) * splits * block * 3 * 2 * 4),
            };
            return .{ .ctx = ctx, .stream = stream, .fk = fk, .g = g, .k = k, .head = head, .st = st, .t = target, .b = b };
        }

        /// The taps of a prompt chunk wider than a window: its four planes from `prompt_taps`, whatever its slot.
        pub fn wideTaps(d: *const Self) fwd.Taps {
            const plane = @as(usize, d.prompt_rows) * d.g.hidden * 2;
            return .{ .base = @intFromPtr(d.prompt_taps), .plane = plane, .rows = d.prompt_rows, .visits = d.g.tap_ids[0..3].*, .flat = true };
        }

        /// Rows [p0, p0 + n) of a wide chunk's taps into the rings, a window's rows at a time.
        pub fn absorbWide(d: *Self, slot: u32, p0: u32, n: u32) !void {
            var off: u32 = 0;
            while (off < n) : (off += rows_max) {
                try d.absorb(slot, p0 + off, @min(rows_max, n - off), at(d.prompt_taps, @as(usize, off) * d.g.hidden * 2), d.prompt_rows);
            }
        }

        /// The rows of a wide chunk's last window into the slot's tap window, as a chunk of that window leaves them.
        pub fn keepWindow(d: *Self, slot: u32, p0: u32, n: u32) !void {
            const row = @as(usize, d.g.hidden) * 2;
            const last = (n - 1) / rows_max * rows_max;
            for (0..dsp.taps) |t| {
                const from = at(d.prompt_taps, (t * d.prompt_rows + last) * row);
                try Dev.copy(d.stream, p(d.st.window(slot, @intCast(t))), from, (n - last) * row);
            }
            d.st.tapped(slot, p0 + last, n - last);
        }

        pub fn deinit(d: *Self) void {
            d.st.deinit();
            d.k.unload();
        }

        fn weight(w: dw.Joined) glue.Weight {
            return .{ .w = p(w.w), .tiles = p(w.tiles), .n_tiles = w.n_tiles };
        }

        /// One matrix over `rows` input rows of width `cols` from `x`, its output slices as the tile table says.
        fn gemm(d: *Self, w: glue.Weight, x: Ptr, out: Ptr, cols: u32, rows: u32) !void {
            var buf: [8]proj.Run = undefined;
            try F.project(d.fk, d.stream, w, .{ x, x, x }, out, cols, rows, proj.whole(w.n_tiles, &buf));
        }

        fn ringAt(d: *const Self, layer: u32, side: u1, slot: u32) Ptr {
            return p(d.st.ring(layer, side, slot));
        }

        /// The slot starts again: nothing absorbed.
        pub fn reset(d: *Self, slot: u32) void {
            d.st.reset(slot);
            d.from[slot] = 0;
        }

        /// Rows [p0, p0 + n) into the slot's rings from taps (tap t, row r at (t * tstride + r) * hidden).
        pub fn absorb(d: *Self, slot: u32, p0: u32, n: u32, taps: Ptr, tstride: u32) !void {
            if (n == 0 or n > rows_max or slot >= d.st.nslots) return error.Inkling2Rows;
            if (p0 + n > d.st.cap) return error.DraftContextGap;
            if (p0 > d.st.end[slot]) {
                d.st.end[slot] = p0;
                d.from[slot] = p0;
            }
            const s = d.stream;
            const c = d.g.hidden;
            const end = p0 + n;
            for (0..d.g.layers) |l| {
                const y = &d.head.layers[l];
                const layer: u32 = @intCast(l);
                try D.mix(&d.k, s, .{ .rows = n, .taps = taps, .tap_stride = tstride, .alpha = p(d.head.alpha + l * 16), .w = p(y.dflare), .out = d.b.ctx });
                try d.gemm(weight(y.kv), d.b.ctx, d.b.kvp, c, n);
                try D.prep(&d.k, s, .{
                    .rows = n,
                    .nq = 0,
                    .q = d.b.kvp,
                    .k = d.b.kvp,
                    .v = at(d.b.kvp, @as(usize, n) * kv * 2),
                    .qw = p(y.knc),
                    .kw = p(y.knc),
                    .q_out = d.b.kvp,
                    .kc = d.ringAt(layer, 0, slot),
                    .vc = d.ringAt(layer, 1, slot),
                    .pos0 = p0,
                    .ring = d.g.ring(layer, d.st.cap),
                    .keep_from = d.g.keepFrom(layer, end),
                });
            }
            const last = at(taps, @as(usize, n - 1) * c * 2);
            try D.mix(&d.k, s, .{ .rows = 1, .taps = last, .tap_stride = tstride, .alpha = p(d.head.alpha + 3 * 16), .w = p(d.head.f_dflare), .out = p(d.st.frnn(slot)) });
            d.st.end[slot] = @max(d.st.end[slot], end);
        }

        /// Up to `depth` (at most 7) tokens after `anchor` at `pos` (the rings cover below it); none past the context.
        pub fn draft(d: *Self, slot: u32, pos: u32, anchor: u32, depth: u32, out: *Drafts) !void {
            out.n = 0;
            const steps: u32 = @min(depth, gamma);
            if (slot >= d.st.nslots) return error.DraftContextGap;
            if (steps == 0 or pos + block > d.st.cap) return;
            if (d.st.end[slot] != pos) return error.DraftContextGap;
            const s = d.stream;
            const b = &d.b;
            const hw = &d.head;
            const c = d.g.hidden;
            d.pin[0] = anchor;
            try Dev.copy(s, b.tok, &d.pin, 4);
            try Dev.Pool.zero(d.ctx, s, @intFromPtr(b.state), @as(u64, d.g.rank) * 2);
            try D.embed(&d.k, s, .{ .tok = b.tok, .table = p(d.t.embed), .norm = p(d.t.embed_norm), .mask = p(hw.mask), .out = b.h0 });
            for (0..d.g.layers) |l| {
                const y = &hw.layers[l];
                const layer: u32 = @intCast(l);
                try D.addnorm(&d.k, s, .{ .rows = block, .x = if (l == 0) b.h0 else b.mm, .resid = b.resid, .w = p(y.ln_in), .out = b.a, .add = l != 0 });
                try d.gemm(weight(y.qkv), b.a, b.qkv, c, block);
                const kc = d.ringAt(layer, 0, slot);
                const vc = d.ringAt(layer, 1, slot);
                const ring = d.g.ring(layer, d.st.cap);
                try D.prep(&d.k, s, .{
                    .rows = block,
                    .nq = dsp.heads,
                    .q = b.qkv,
                    .k = at(b.qkv, block * query * 2),
                    .v = at(b.qkv, block * (query + kv) * 2),
                    .qw = p(y.qn),
                    .kw = p(y.kn),
                    .q_out = b.qo,
                    .kc = kc,
                    .vc = vc,
                    .pos0 = pos,
                    .ring = ring,
                    .keep_from = 0,
                });
                const lo = @max(d.g.lowKey(layer, pos), d.from[slot]);
                const hi = pos + block;
                try D.attn(&d.k, s, .{ .q = b.qo, .kc = kc, .vc = vc, .ring = ring, .lo = lo, .hi = hi, .po = b.po, .pml = b.pml });
                try D.merge(&d.k, s, b.po, b.pml, cdiv(hi - lo, dsp.key_chunk), b.ao);
                try d.gemm(weight(y.o), b.ao, b.oo, query, block);
                try D.addnorm(&d.k, s, .{ .rows = block, .x = b.oo, .resid = b.resid, .w = p(y.ln_post), .out = b.a, .add = true });
                try d.gemm(weight(y.gu), b.a, b.gu, c, block);
                try D.silu(&d.k, s, b.gu, at(b.gu, block * d.g.inter * 2), b.act, block * d.g.inter);
                try d.gemm(weight(y.down), b.act, b.mm, d.g.inter, block);
            }
            try D.addnorm(&d.k, s, .{ .rows = block, .x = b.mm, .resid = b.resid, .w = p(hw.fnorm), .out = b.hid, .add = true });
            const head: glue.Weight = .{ .w = p(d.t.unembed), .tiles = p(d.t.head_tiles), .n_tiles = d.g.vocab / 16 };
            const fold: glue.Weight = .{ .w = p(hw.fold_w), .tiles = p(d.t.head_tiles), .n_tiles = d.g.vocab / 16 };
            // the base logits of rows 1..7 through the target's head
            try d.gemm(head, at(b.hid, c * 2), b.base, c, gamma);
            for (0..steps) |t| {
                try D.rnnIn(&d.k, s, .{ .prev = at(b.tok, t * 4), .w1 = p(hw.w1), .state = b.state, .hid = at(b.hid, (t + 1) * c * 2), .f = p(d.st.frnn(slot)), .x = b.rx });
                try d.gemm(weight(hw.rnn), b.rx, b.rpr, 2 * d.g.rank + 2 * c, 1);
                try D.gates(&d.k, s, b.rpr, p(hw.rnn_b), b.state, b.latent);
                try d.gemm(fold, b.latent, b.fb, d.g.rank, 1);
                try D.step(&d.k, s, .{ .base = at(b.base, t * d.g.vocab * 2), .fold = b.fb, .fold_b = p(hw.fold_b), .pv = b.pv, .pid = b.pid, .ps = b.ps, .tok = at(b.tok, (t + 1) * 4), .conf = at(b.conf, t * 4) });
            }
            try Dev.copy(s, &d.pin[8], b.tok, 32);
            try Dev.copy(s, &d.pin[16], b.conf, 32);
            try Dev.Pool.sync(d.ctx, s);
            var reach: f64 = 1.0;
            for (0..steps) |t| {
                out.tokens[t] = d.pin[9 + t];
                reach *= @min(1.0, @max(0.0, @as(f64, @as(f32, @bitCast(d.pin[16 + t])))));
                out.chances[t] = reach;
            }
            out.n = steps;
        }

        /// A kept prompt state: `from` at `at` onto `to`; a slot not holding `at` rows hands over an empty context.
        pub fn copy(d: *Self, from: u32, to: u32, at_: u32) !void {
            if (d.st.end[from] == at_) {
                _ = try d.st.copy(from, to, at_);
                d.from[to] = d.from[from];
                return;
            }
            d.st.reset(to);
            d.st.end[to] = at_;
            d.from[to] = at_;
        }
    };
}

test {
    _ = @import("xpu_dspark_run_test.zig");
}
