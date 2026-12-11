//! ERNIE 5.5's DSpark kernels (ernie5_5/dspark.cu): the target's taps for the drafter.
const cuda = @import("cuda");

pub const threads = 256;

pub const Dspark = struct {
    mod: cuda.Module,
    tap_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Dspark {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_dspark);
        errdefer mod.unload();
        return .{ .mod = mod, .tap_fn = try mod.function("tf_ernie55_dsp_tap") };
    }

    pub fn unload(x: *Dspark) void {
        x.mod.unload();
    }

    /// `rows` rows of `streams` bf16 streams (x, xs bytes a row) averaged into bf16 rows at out (os bytes a row).
    pub fn tap(x: *const Dspark, s: cuda.Stream, rows_x: u64, xs: usize, out: u64, os: usize, rows: usize, hidden: usize, streams: usize) !void {
        try launchTap(x.tap_fn, s, rows_x, xs, out, os, rows, hidden, streams);
    }
};

/// `f`, tf_ernie55_dsp_tap or an entry of the image with its arguments, one row a block.
pub fn launchTap(f: cuda.Function, s: cuda.Stream, x: u64, xs: usize, out: u64, os: usize, rows: usize, hidden: usize, streams: usize) !void {
    if (streams == 0 or hidden == 0 or xs % 2 != 0 or os % 2 != 0 or xs < streams * hidden * 2 or os < hidden * 2) return error.TapShape;
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(xs / 2)));
    a.add(out);
    a.add(@as(i64, @intCast(os / 2)));
    a.add(@as(c_int, @intCast(hidden)));
    a.add(@as(c_int, @intCast(streams)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a);
}
