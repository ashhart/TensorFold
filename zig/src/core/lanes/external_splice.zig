//! Request-local external BF16 KV/state splice and exact-state capture controls.

pub const ExternalSplice = struct {
    dir: []const u8 = "",
    splice_name: []const u8 = "",
    capture_name: []const u8 = "",
    capture_begin: u32 = 0,
    capture_cnt: u32 = 0,
    capture_flags: ?u32 = null,

    /// True when the request asks for either an external splice or a native capture.
    pub fn active(e: ExternalSplice) bool {
        return e.splice_name.len > 0 or (e.capture_name.len > 0 and e.capture_cnt > 0);
    }
};
