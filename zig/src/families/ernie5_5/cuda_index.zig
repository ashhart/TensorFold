//! ERNIE 5.5's indexer kernels (ernie5_5/index.cu): its keys, the sparse MLA's key lists, and HCA's key lists.
const cuda = @import("cuda");
const state = @import("state.zig");
pub const window = @import("window.zig");
pub const key = @import("key.zig");

pub const threads = 256;
/// Keys from which a verify window reads each key once; above the start-up timing's 2,048, so its prices stay.
pub const long_keys = 2304;

pub const Index = struct {
    mod: cuda.Module,
    merge_fn: cuda.Function,
    key_fn: cuda.Function,
    hca_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Index {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_index);
        errdefer mod.unload();
        return .{ .mod = mod, .merge_fn = try mod.function("tf_ernie55_window_merge"), .key_fn = try mod.function("tf_ernie55_index_key"), .hca_fn = try mod.function("tf_ernie55_hca_lists") };
    }

    pub fn unload(x: *Index) void {
        x.mod.unload();
    }

    /// topk_rows' out and picked, pos into tok and cnt as window.merge (window.onPages with a table, ids < pool_pages).
    pub fn merge(x: *const Index, s: cuda.Stream, picks: u64, picked: u64, pos: u64, tok: u64, cnt: u64, sh: window.Shape, pages: window.Pages, pool_pages: usize) !void {
        try launch(x.merge_fn, s, picks, picked, pos, tok, cnt, sh, pages, pool_pages);
    }

    /// bf16 k rows, k_norm's w and b into bf16 keys as key.key: row r at pos[0] + r, inv fp32 theta^(-2i/64).
    pub fn keys(x: *const Index, s: cuda.Stream, k: u64, w: u64, b: u64, out: u64, pos: u64, inv: u64, sh: key.Shape) !void {
        try launchKey(x.key_fn, s, k, w, b, out, pos, inv, sh);
    }

    /// HCA's lists of rows p0 .. p0 + rows - 1 into tok (`st.width()` wide) and cnt, as st.lists makes them.
    pub fn hcaLists(x: *const Index, s: cuda.Stream, st: state.Store, p0: u64, rows: usize, tok: u64, cnt: u64) !void {
        try launchHca(x.hca_fn, s, st, p0, rows, tok, cnt);
    }
};

/// `f`, tf_ernie55_window_merge or an entry of the image with its arguments, one row a block.
pub fn launch(f: cuda.Function, s: cuda.Stream, picks: u64, picked: u64, pos: u64, tok: u64, cnt: u64, sh: window.Shape, pages: window.Pages, pool_pages: usize) !void {
    try window.check(sh);
    try window.checkPages(pages, pool_pages);
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ picks, picked, pos, tok, cnt }) |v| a.add(v);
    a.add(@as(c_int, @intCast(sh.k)));
    a.add(@as(c_int, @intCast(sh.window)));
    a.add(@as(i64, @intCast(sh.w)));
    a.add(pages.pt);
    a.add(@as(i64, @intCast(pages.rows)));
    a.add(@as(i64, @intCast(pages.step)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_index_key or an entry of the image with its arguments, one row a warp.
pub fn launchKey(f: cuda.Function, s: cuda.Stream, k: u64, w: u64, b: u64, out: u64, pos: u64, inv: u64, sh: key.Shape) !void {
    try key.check(sh);
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    a.add(k);
    a.add(@as(i64, @intCast(sh.ks)));
    inline for (.{ w, b, out }) |v| a.add(v);
    a.add(@as(i64, @intCast(sh.os)));
    a.add(pos);
    a.add(key.eps);
    a.add(inv);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = 32 } }, s, &a);
}

/// `f`, tf_ernie55_hca_lists or a control, one row a block; a row past the store is refused as st.lists refuses it.
pub fn launchHca(f: cuda.Function, s: cuda.Stream, st: state.Store, p0: u64, rows: usize, tok: u64, cnt: u64) !void {
    if (p0 + rows > st.positions) return error.StoreFull;
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(@as(i64, @intCast(p0)));
    a.add(tok);
    a.add(cnt);
    inline for (.{ st.width(), st.compressed(), st.windowRing() }) |v| a.add(@as(i64, v));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
}
