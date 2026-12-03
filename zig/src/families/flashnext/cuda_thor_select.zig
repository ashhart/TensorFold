//! AGX Thor's (sm_110) QSA block selection for prompt rows (thor_select.cu): fn_qsa_select's lists, bit for bit, as a
//! radix select with each row's keys in registers (three digit steps instead of four passes over the scores in memory;
//! the chosen blocks placed by warp ballots). Same arguments as fn_qsa_select, one CTA a row; the CTA's size and keys a
//! thread follow the widest row's complete blocks, which changes no list. The default on compute capability 11.0 for
//! attnRows calls of min_rows rows or more (prompt passes); TF_THOR_SELECT=0, shared decode rounds, any other GPU or
//! build keep fn_qsa_select.
const std = @import("std");
const cuda = @import("cuda");

pub const env = "TF_THOR_SELECT";
pub const capability = 110;
/// attnRows calls from this many rows: a prompt pass (shared decode rounds keep fn_qsa_select).
pub const min_rows = 256;

/// A launch config: threads a CTA and keys a thread (a tile of threads x kpt blocks; a wider row is read in tiles).
pub const Config = struct { threads: u32, kpt: u32, symbol: [:0]const u8 };
pub const configs = [_]Config{
    .{ .threads = 128, .kpt = 8, .symbol = "tf_thor_select_128_8" },
    .{ .threads = 128, .kpt = 16, .symbol = "tf_thor_select_128_16" },
    .{ .threads = 256, .kpt = 16, .symbol = "tf_thor_select_256_16" },
    .{ .threads = 256, .kpt = 32, .symbol = "tf_thor_select_256_32" },
    .{ .threads = 512, .kpt = 32, .symbol = "tf_thor_select_512_32" },
    .{ .threads = 512, .kpt = 64, .symbol = "tf_thor_select_512_64" },
};

/// The config for rows of up to `blocks` complete blocks (the Thor Python recipe's choice).
pub fn pick(blocks: usize) usize {
    return if (blocks <= 1024) 0 else if (blocks <= 2048) 1 else if (blocks <= 4096) 2 else if (blocks <= 8192) 3 else if (blocks <= 16384) 4 else 5;
}

/// On unless TF_THOR_SELECT=0 (the kill switch: fn_qsa_select).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub const ThorSelect = struct {
    mod: cuda.Module,
    fns: [configs.len]cuda.Function,

    /// The kernels on compute capability 11.0 unless TF_THOR_SELECT=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorSelect {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_select.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_select);
        errdefer mod.unload();
        var fns: [configs.len]cuda.Function = undefined;
        for (configs, &fns) |c, *f| f.* = try mod.function(c.symbol);
        return .{ .mod = mod, .fns = fns };
    }

    pub fn unload(t: *ThorSelect) void {
        t.mod.unload();
    }

    /// fn_qsa_select's launch with its arguments `a` for `rows` rows, the widest of them `blocks` complete blocks.
    pub fn run(t: ThorSelect, stream: cuda.Stream, a: *cuda.Args, rows: usize, blocks: usize) !void {
        const i = pick(blocks);
        try cuda.launch.launch(t.fns[i], .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = configs[i].threads } }, stream, a);
    }
};

test "TF_THOR_SELECT: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}

test "a picked config's tile holds its widest row up to 32,768 blocks; wider rows take the widest config" {
    for ([_]usize{ 1, 1024, 1025, 2048, 2049, 4096, 8192, 8193, 16384, 16385, 32768 }) |b| {
        const c = configs[pick(b)];
        try std.testing.expect(c.threads * c.kpt >= b);
    }
    try std.testing.expectEqual(@as(usize, configs.len - 1), pick(1 << 20));
}
