//! Portable block paths and bounded-memory verification of complete persisted envelopes.
const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");
const merkle = @import("merkle.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Digest = merkle.Digest;
const BlockHeader = manifest.BlockHeader;

pub const block_filename_len: usize = 64 + 4;

pub const ScannedBlock = struct {
    header: BlockHeader,
    file_bytes: u64,
    mtime_ns: i128,
};

/// Formats the canonical Windows/POSIX-portable `<64-hex>.kvb` filename for one Merkle block digest.
pub fn blockFileName(digest: Digest) [block_filename_len]u8 {
    var out: [block_filename_len]u8 = undefined;
    const hex = std.fmt.bytesToHex(digest, .lower);
    @memcpy(out[0..64], &hex);
    @memcpy(out[64..68], ".kvb");
    return out;
}

/// Joins a store root directory and leaf filename using the host OS `std.fs.path.sep`.
pub fn joinStorePath(a: Allocator, root: []const u8, leaf: []const u8) Allocator.Error![]u8 {
    return std.fs.path.join(a, &.{ root, leaf });
}

pub fn parseBlockFileName(name: []const u8) ?Digest {
    if (name.len != block_filename_len) return null;
    if (!std.mem.eql(u8, name[64..68], ".kvb")) return null;
    for (name[0..64]) |ch| {
        const is_digit = ch >= '0' and ch <= '9';
        const is_lower_hex = ch >= 'a' and ch <= 'f';
        if (!is_digit and !is_lower_hex) return null;
    }
    var out: Digest = undefined;
    _ = std.fmt.hexToBytes(&out, name[0..64]) catch return null;
    return out;
}

pub fn openNoFollow(io: Io, dir: Io.Dir, name: []const u8) !Io.File {
    const st = try dir.statFile(io, name, .{ .follow_symlinks = false });
    if (st.kind != .file) return error.NotRegularFile;
    if (builtin.os.tag == .windows or builtin.os.tag == .wasi) {
        return dir.openFile(io, name, .{ .allow_directory = false, .follow_symlinks = false, .resolve_beneath = true });
    }
    return dir.openFile(io, name, .{ .allow_directory = false, .follow_symlinks = false });
}

/// Checks the header and streams every payload byte before admitting a file into the cache.
pub fn inspectBlockFile(io: Io, dir: Io.Dir, name: []const u8, name_digest: Digest) ?ScannedBlock {
    const file = openNoFollow(io, dir, name) catch return null;
    defer file.close(io);
    const st = file.stat(io) catch return null;
    if (st.kind != .file or st.size < manifest.header_size) return null;
    var hdr_buf: [manifest.header_size]u8 = undefined;
    const n = file.readPositionalAll(io, &hdr_buf, 0) catch return null;
    if (n != manifest.header_size) return null;
    const hdr = switch (manifest.verifyHeaderBytes(&hdr_buf, st.size, null, null)) {
        .valid => |h| h,
        .miss_corrupt, .miss_stale => return null,
    };
    if (!std.mem.eql(u8, &hdr.key.digest, &name_digest)) return null;
    var hash = manifest.initPayloadHasher(hdr.kv_bytes_len, hdr.recurrent_bytes_len);
    var buffer: [16 * 1024]u8 = undefined;
    defer std.crypto.secureZero(u8, &buffer);
    var offset: u64 = manifest.header_size;
    while (offset < st.size) {
        const take: usize = @intCast(@min(buffer.len, st.size - offset));
        const got = file.readPositionalAll(io, buffer[0..take], offset) catch return null;
        if (got != take) return null;
        hash.update(buffer[0..take]);
        offset += take;
    }
    if (!std.mem.eql(u8, &hash.finalResult(), &hdr.payload_sha256)) return null;
    return .{ .header = hdr, .file_bytes = st.size, .mtime_ns = st.mtime.toNanoseconds() };
}
