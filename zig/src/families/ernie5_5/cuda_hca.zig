//! ERNIE 5.5's HCA kernels: compressor, VHA, inverse rope and output gate (ernie5_5/hca.cu), attention (hca_attn.cu).
const cuda = @import("cuda");
pub const hca = @import("hca.zig");

pub const threads = 256;

/// common/mla.cuh's wide_smem<16>(): 16 heads' q, two 32-key tiles and p, 512 wide, and the reductions' floats.
pub const attn_smem: u32 = (16 * hca.head_dim + 2 * 32 * hca.head_dim + 16 * 32) * 2 + (16 * 4 + 2 * 16) * 4;

/// The attention: one launch for lists of one chunk, else chunk tiles and then the mla image's sink merge.
pub const Attn = struct {
    mod: cuda.Module,
    chunks_fn: cuda.Function,
    rows_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Attn {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_hca_attn);
        errdefer mod.unload();
        const x: Attn = .{ .mod = mod, .chunks_fn = try mod.function("tf_ernie55_hca_chunks"), .rows_fn = try mod.function("tf_ernie55_hca_rows") };
        for ([_]cuda.Function{ x.chunks_fn, x.rows_fn }) |f| try f.allowDynamicShared(attn_smem);
        return x;
    }

    pub fn unload(x: *Attn) void {
        x.mod.unload();
    }

    /// q [rows][heads][512] and 512-wide key rows (bf16), row r's keys tok[r w ..][0..cnt[r]], fp32 sinks [heads].
    pub fn attend(x: *const Attn, m: *const cuda.mla.Mla, s: cuda.Stream, q: u64, keys: u64, tok: u64, cnt: u64, sinks: u64, p: cuda.mla.Partials, out: u64, sh: hca.Attn, scale: f32) !void {
        if (sh.nch == 1) return rowsWith(x.rows_fn, s, q, keys, tok, cnt, sinks, out, sh, scale);
        try attendWith(x.chunks_fn, m, s, q, keys, tok, cnt, sinks, p, out, sh, scale);
    }
};

/// `f`, tf_ernie55_hca_rows or an entry with its arguments: lists of at most one chunk, their sinks merged in it.
pub fn rowsWith(f: cuda.Function, s: cuda.Stream, q: u64, keys: u64, tok: u64, cnt: u64, sinks: u64, out: u64, sh: hca.Attn, scale: f32) !void {
    try hca.attnCheck(sh);
    if (sh.nch != 1) return error.HcaShape;
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ q, keys, tok, cnt, sinks, out }) |v| a.add(v);
    inline for (.{ sh.rows, sh.heads, sh.w }) |v| a.add(@as(i64, @intCast(v)));
    a.add(scale);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows), .y = @intCast((sh.heads + 15) / 16) }, .block = .{ .x = threads }, .shared = attn_smem }, s, &a);
}

/// `f`, tf_ernie55_hca_chunks or an entry with its arguments, over nch chunks of listed keys, then the sink merge.
pub fn attendWith(f: cuda.Function, m: *const cuda.mla.Mla, s: cuda.Stream, q: u64, keys: u64, tok: u64, cnt: u64, sinks: u64, p: cuda.mla.Partials, out: u64, sh: hca.Attn, scale: f32) !void {
    try hca.attnCheck(sh);
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ q, keys, @as(u64, 0), tok, cnt, p.po, p.pm, p.pl }) |v| a.add(v);
    inline for (.{ sh.rows, sh.heads, sh.w }) |v| a.add(@as(i64, @intCast(v)));
    a.add(scale);
    a.add(@as(c_int, 1)); // sparse: the keys as `tok` lists them
    a.add(@as(u64, 0));
    a.add(@as(i64, 0));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows), .y = @intCast((sh.heads + 15) / 16), .z = @intCast(sh.nch) }, .block = .{ .x = threads }, .shared = attn_smem }, s, &a);
    try m.mergeSink(s, p, sinks, out, sh.rows, sh.heads, sh.nch);
}

pub const Hca = struct {
    mod: cuda.Module,
    compress_fn: cuda.Function,
    vha_fn: cuda.Function,
    inv_fn: cuda.Function,
    gate_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Hca {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_hca);
        errdefer mod.unload();
        return .{ .mod = mod, .compress_fn = try mod.function("tf_ernie55_hca_compress"), .vha_fn = try mod.function("tf_ernie55_vha"), .inv_fn = try mod.function("tf_ernie55_inv_rope"), .gate_fn = try mod.function("tf_ernie55_out_gate") };
    }

    pub fn unload(x: *Hca) void {
        x.mod.unload();
    }

    /// Blocks of 128 token rows (kv, score fp32), ape f32 [128][512], bf16 w, freq [32], pos: bf16 rows (hca.compress).
    pub fn compress(x: *const Hca, s: cuda.Stream, st: u64, ape: u64, w: u64, freq: u64, pos: u64, out: u64, sh: hca.Shape, eps: f32) !void {
        try launch(x.compress_fn, s, st, ape, w, freq, pos, out, sh, eps);
    }

    /// rows tokens of 64 heads at d dims (bf16 [rows][64][d]) mixed by U and V (bf16 [64][16]): bf16 out (hca.vha).
    pub fn vha(x: *const Hca, s: cuda.Stream, o: u64, u: u64, v: u64, out: u64, rows: usize, d: usize) !void {
        try vhaWith(x.vha_fn, s, o, u, v, out, rows, d);
    }

    /// rows tokens of 64 heads (bf16 [rows][64][512], row r at pos[0] + r), freq [32]: bf16 out (hca.turnBack).
    pub fn invRope(x: *const Hca, s: cuda.Stream, in: u64, freq: u64, pos: u64, out: u64, rows: usize) !void {
        try invRopeWith(x.inv_fn, s, in, freq, pos, out, rows);
    }

    /// n bf16 values of z and its gate logits g (n % 8 == 0): bf16(z bf16(sigmoid(g))) into out, HCA's and DSA's.
    pub fn outGate(x: *const Hca, s: cuda.Stream, z: u64, g: u64, out: u64, n: usize) !void {
        try outGateWith(x.gate_fn, s, z, g, out, n);
    }
};

/// `f`, tf_ernie55_hca_compress or an entry of the image with its arguments, one compressed row a block.
pub fn launch(f: cuda.Function, s: cuda.Stream, st: u64, ape: u64, w: u64, freq: u64, pos: u64, out: u64, sh: hca.Shape, eps: f32) !void {
    try hca.check(sh);
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    a.add(st);
    a.add(@as(i64, @intCast(sh.ts)));
    inline for (.{ ape, w, freq, pos, out }) |v| a.add(v);
    a.add(@as(i64, @intCast(sh.os)));
    a.add(eps);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_vha or an entry of the image with its arguments, a column (a token's dim) a thread, 256 a block.
pub fn vhaWith(f: cuda.Function, s: cuda.Stream, o: u64, u: u64, v: u64, out: u64, rows: usize, d: usize) !void {
    try wholeLaunch(f, s, .{ o, u, v, out }, rows, d);
}

/// `f`, tf_ernie55_vha_halves(_back): rows with both halves of their heads (o: [rows][32][d] each), in place.
pub fn halvesWith(f: cuda.Function, s: cuda.Stream, o: [2]u64, u: u64, v: u64, rows: usize, d: usize, back: ?Turn) !void {
    const t = back orelse return wholeLaunch(f, s, .{ o[0], o[1], u, v }, rows, d);
    if (d != hca.head_dim) return error.HcaShape;
    try wholeLaunch(f, s, .{ o[0], o[1], u, v, t.freq, t.pos }, rows, d);
}

fn wholeLaunch(f: cuda.Function, s: cuda.Stream, ptrs: anytype, rows: usize, d: usize) !void {
    try hca.vhaCheck(rows, d);
    const cols = rows * d;
    if (cols == 0) return;
    var a: cuda.Args = .{};
    inline for (ptrs) |p| a.add(p);
    a.add(@as(i64, @intCast(cols)));
    a.add(@as(c_int, @intCast(d)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((cols + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_vha_z_part: n heads' o ([rows][n][d]) and U into z (fp32 [rows x d][16]) from 0, vhaWith's grid.
pub fn vhaZPartWith(f: cuda.Function, s: cuda.Stream, o: u64, u: u64, z: u64, rows: usize, d: usize, n: usize) !void {
    try partLaunch(f, s, .{ o, u, z }, rows, d, n);
}

/// `f`, tf_ernie55_vha_out_part: n heads' outputs ([rows][n][d]) from the summed z and their V rows, as vhaWith's grid.
pub fn vhaOutPartWith(f: cuda.Function, s: cuda.Stream, o: u64, v: u64, z: u64, out: u64, rows: usize, d: usize, n: usize) !void {
    try partLaunch(f, s, .{ o, v, z, out }, rows, d, n);
}

/// What a rank's back half starts from: the summed z, both ranks' z slots, or rows already mixed (halvesWith).
pub const Mixed = union(enum) { sum: u64, slots, done };

/// A rank's VHA and inverse RoPE entries: single z inputs, gathered pairs, both halves at once.
pub const SplitKernels = struct {
    z: cuda.Function,
    out: cuda.Function,
    inv: cuda.Function,
    gathered: cuda.Function,
    back: cuda.Function,
    halves: cuda.Function,
    halves_back: cuda.Function,

    pub fn load(h: *const Hca) !SplitKernels {
        return .{
            .z = try h.mod.function("tf_ernie55_vha_z_part"),
            .out = try h.mod.function("tf_ernie55_vha_out_part"),
            .inv = try h.mod.function("tf_ernie55_inv_rope_heads"),
            .gathered = try h.mod.function("tf_ernie55_vha_gathered"),
            .back = try h.mod.function("tf_ernie55_vha_gathered_back"),
            .halves = try h.mod.function("tf_ernie55_vha_halves"),
            .halves_back = try h.mod.function("tf_ernie55_vha_halves_back"),
        };
    }
};

/// Both ranks' fp32 z slots (16 consecutive values per col); HCA may turn its bf16 result back in one call.
pub fn gatheredWith(f: cuda.Function, s: cuda.Stream, o: u64, v: u64, parts: u64, out: u64, rows: usize, d: usize, n: usize, back: ?Turn) !void {
    if (parts % 16 != 0) return error.HcaShape;
    if (back) |t| {
        if (d != hca.head_dim) return error.HcaShape;
        return partLaunch(f, s, .{ o, v, parts, t.freq, t.pos, out }, rows, d, n);
    }
    return partLaunch(f, s, .{ o, v, parts, out }, rows, d, n);
}

pub const Turn = struct { freq: u64, pos: u64 };

fn partLaunch(f: cuda.Function, s: cuda.Stream, ptrs: anytype, rows: usize, d: usize, n: usize) !void {
    try hca.vhaPartCheck(rows, d, n);
    const cols = rows * d;
    if (cols == 0) return;
    var a: cuda.Args = .{};
    inline for (ptrs) |p| a.add(p);
    a.add(@as(i64, @intCast(cols)));
    a.add(@as(c_int, @intCast(d)));
    a.add(@as(c_int, @intCast(n)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((cols + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_inv_rope or an entry of the image with its arguments, a token a block.
pub fn invRopeWith(f: cuda.Function, s: cuda.Stream, in: u64, freq: u64, pos: u64, out: u64, rows: usize) !void {
    try hca.invCheck(rows);
    if (rows == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ in, freq, pos, out }) |p| a.add(p);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_inv_rope_heads: rows of n heads (bf16 [rows][n][512]) turned back, a token a block.
pub fn invRopeHeadsWith(f: cuda.Function, s: cuda.Stream, in: u64, freq: u64, pos: u64, out: u64, rows: usize, n: usize) !void {
    try hca.invHeadsCheck(rows, n);
    if (rows == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ in, freq, pos, out }) |p| a.add(p);
    a.add(@as(c_int, @intCast(n)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_out_gate or an entry of the image with its arguments, 8 values a thread.
pub fn outGateWith(f: cuda.Function, s: cuda.Stream, z: u64, g: u64, out: u64, n: usize) !void {
    try hca.gateCheck(n);
    if (n == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ z, g, out }) |p| a.add(p);
    a.add(@as(i64, @intCast(n)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n / 8 + threads - 1) / threads) }, .block = .{ .x = threads } }, s, &a);
}
