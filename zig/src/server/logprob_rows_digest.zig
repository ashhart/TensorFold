//! SHA-256 over a reply's engine log-probability rows: one per generated token, in order, as their f32 bits.
const std = @import("std");
const api = @import("engine_api");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const domain = "tensorfold-logprob-rows-v1\n";

fn word(h: *Sha256, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}

/// Each position's index, token, logprob bits, flags and listed alternatives; null unless the rows cover every token.
pub fn digest(tokens: []const u32, rows: []const api.LogprobRow) ?[64]u8 {
    if (rows.len != tokens.len) return null;
    var h = Sha256.init(.{});
    h.update(domain);
    word(&h, tokens.len);
    for (tokens, rows, 0..) |t, r, i| {
        if (r.token != t or r.count > r.ids.len) return null;
        word(&h, i);
        word(&h, t);
        word(&h, @as(u32, @bitCast(r.logprob)));
        word(&h, r.count);
        word(&h, @intFromBool(r.forced));
        word(&h, r.rank);
        for (r.ids[0..r.count], r.logprobs[0..r.count]) |id, lp| {
            word(&h, id);
            word(&h, @as(u32, @bitCast(lp)));
        }
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}
