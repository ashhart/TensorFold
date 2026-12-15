const std = @import("std");
const Conn = @import("http_conn.zig").Conn;

/// Room for any f32 as `{d}` prints it: the longest over all 2^32 bit patterns is 48 bytes, as -0.(37 zeros)11754942.
pub const gamma_text_bytes = 64;

pub const Metadata = struct {
    enabled: bool,
    redraws: u8 = 0,
    register_on: bool = false,
    register_tripped: bool = false,
    register_redrawn: bool = false,
    cfg_gamma: ?f32 = null,
    /// The decoder that made the audio, for a family that serves several.
    decoder: ?[]const u8 = null,

    pub fn add(m: Metadata, c: *Conn) !void {
        if (m.decoder) |d| try c.addHeader("X-Decoder", d);
        if (m.cfg_gamma) |gamma| {
            var gamma_buf: [gamma_text_bytes]u8 = undefined;
            try c.addHeader("X-Cfg-Gamma", std.fmt.bufPrint(&gamma_buf, "{d}", .{gamma}) catch unreachable);
        }
        if (!m.enabled) return;
        var buf: [3]u8 = undefined;
        try c.addHeader("X-Silence-Redraws", std.fmt.bufPrint(&buf, "{d}", .{m.redraws}) catch unreachable);
    }

    pub fn addWhole(m: Metadata, c: *Conn) !void {
        try m.add(c);
        if (m.register_on) {
            try c.addHeader("X-Register-Trip", if (m.register_tripped) "1" else "0");
            try c.addHeader("X-Register-Redraws", if (m.register_redrawn) "1" else "0");
        }
    }
};
