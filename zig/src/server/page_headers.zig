//! What every HTML reply carries: no page may frame it, so its controls cannot be clicked through a disguise.

pub const no_frame = "frame-ancestors 'none'";

/// `policy` is the page's whole Content-Security-Policy, which must itself forbid framing.
pub fn add(conn: anytype, policy: []const u8) !void {
    try conn.addHeader("X-Frame-Options", "DENY");
    try conn.addHeader("Content-Security-Policy", policy);
    try conn.addHeader("X-Content-Type-Options", "nosniff");
}
