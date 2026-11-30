//! Host and Metal ABI for one-token Q/K/V/relative/sink/gate projection launches.

pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const Args = extern struct { group_starts: [7]u32, mv: [6]DenseArgs };

pub fn makeArgs(ns: [6]u32, ks: [6]u32) Args {
    var out: Args = undefined;
    var groups: u32 = 0;
    for (ns, ks, 0..) |n, k, i| {
        out.group_starts[i] = groups;
        groups += (n + 7) / 8;
        out.mv[i] = .{ .rows = 1, .n = n, .k = k, .ldy = n };
    }
    out.group_starts[6] = groups;
    return out;
}
