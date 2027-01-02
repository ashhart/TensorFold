//! MongrelKV CLI flag application and orphan-policy validation extracted from cli.zig.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Args = @import("cli_args.zig").Args;

/// Validate that MongrelKV policy flags are only accepted when a page source is enabled.
pub fn validate(out: *const Args) ?[]const u8 {
    if (out.mongrel_kv_dirs.len == 0 and !out.mongrel_kv_allow_inline) {
        if (out.mongrel_kv_hmac_key_file != null or
            out.mongrel_kv_base_fingerprint != null or
            out.mongrel_kv_system_prompt_sha256 != null or
            out.mongrel_kv_require_base_fingerprint or
            out.mongrel_kv_require_system_prompt_sha256 or
            out.mongrel_kv_immutable_page_cache)
        {
            return "MongrelKV policy flags require --enable-mongrel-kv-dir DIR or --mongrel-kv-allow-inline";
        }
    }
    return null;
}

/// Apply one MongrelKV CLI flag; returns true if handled, or an error message string on invalid value.
pub fn apply(a: Allocator, out: *Args, dirs: *std.ArrayList([]const u8), name: []const u8, v: []const u8) error{OutOfMemory}!union(enum) { unmatched, handled, err: []const u8 } {
    if (std.mem.eql(u8, name, "--enable-mongrel-kv-dir")) {
        const dir = std.mem.trim(u8, v, " \t");
        if (dir.len == 0) return .{ .err = "argument --enable-mongrel-kv-dir: directory must not be empty" };
        try dirs.append(a, dir);
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-hmac-key-file")) {
        if (v.len == 0) return .{ .err = "argument --mongrel-kv-hmac-key-file: path must not be empty" };
        out.mongrel_kv_hmac_key_file = v;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-base-fingerprint")) {
        if (v.len == 0) return .{ .err = "argument --mongrel-kv-base-fingerprint: path must not be empty" };
        out.mongrel_kv_base_fingerprint = v;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-system-prompt-sha256")) {
        var norm_sp: [64]u8 = undefined;
        if (!@import("mongrelkv").normalizeHex64(v, &norm_sp)) {
            return .{ .err = "argument --mongrel-kv-system-prompt-sha256: expected 64 hex characters" };
        }
        out.mongrel_kv_system_prompt_sha256 = v;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-require-base-fingerprint")) {
        out.mongrel_kv_require_base_fingerprint = true;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-require-system-prompt-sha256")) {
        out.mongrel_kv_require_system_prompt_sha256 = true;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-allow-inline")) {
        out.mongrel_kv_allow_inline = true;
        return .handled;
    }
    if (std.mem.eql(u8, name, "--mongrel-kv-immutable-page-cache")) {
        out.mongrel_kv_immutable_page_cache = true;
        return .handled;
    }
    return .unmatched;
}
