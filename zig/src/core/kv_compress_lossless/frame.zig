const std = @import("std");

pub const HEADER_BYTES: usize = 56;
pub const max_page_bytes: usize = 64 * 1024;
pub const magic: [4]u8 = "TFKV".*;
pub const version: u16 = 1;
pub const CodecMode = enum(u8) {
    raw_passthrough = 0,
    byte_plane_rle = 1,
    exp_plane_pack = 2,
};
pub const KvDtype = enum(u8) {
    bf16 = 0,
    fp16 = 1,
};

pub const Error = error{
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    InvalidMode,
    InvalidDtype,
    InvalidRawLength,
    PageTooLarge,
    InvalidPayloadLength,
    OutputTooSmall,
};

// The wire layout is explicit; callers must never cast unaligned frame bytes to this type.
pub const Header = extern struct {
    magic: [4]u8 = magic,
    version: u16 = version,
    mode: CodecMode,
    dtype: KvDtype,
    raw_byte_len: u32,
    payload_byte_len: u32,
    raw_sha256: [32]u8,
    metadata_tag: u64,

    pub fn read(bytes: []const u8) Error!Header {
        if (bytes.len < HEADER_BYTES) return error.TruncatedHeader;
        const header: Header = .{
            .magic = bytes[0..4].*,
            .version = std.mem.readInt(u16, bytes[4..6], .little),
            .mode = std.enums.fromInt(CodecMode, bytes[6]) orelse return error.InvalidMode,
            .dtype = std.enums.fromInt(KvDtype, bytes[7]) orelse return error.InvalidDtype,
            .raw_byte_len = std.mem.readInt(u32, bytes[8..12], .little),
            .payload_byte_len = std.mem.readInt(u32, bytes[12..16], .little),
            .raw_sha256 = bytes[16..48].*,
            .metadata_tag = std.mem.readInt(u64, bytes[48..56], .little),
        };
        try header.validate();
        return header;
    }

    pub fn write(self: Header, bytes: []u8) Error!void {
        try self.validate();
        if (bytes.len < HEADER_BYTES) return error.OutputTooSmall;
        bytes[0..4].* = self.magic;
        std.mem.writeInt(u16, bytes[4..6], self.version, .little);
        bytes[6] = @backingInt(self.mode);
        bytes[7] = @backingInt(self.dtype);
        std.mem.writeInt(u32, bytes[8..12], self.raw_byte_len, .little);
        std.mem.writeInt(u32, bytes[12..16], self.payload_byte_len, .little);
        bytes[16..48].* = self.raw_sha256;
        std.mem.writeInt(u64, bytes[48..56], self.metadata_tag, .little);
    }

    pub fn validate(self: Header) Error!void {
        if (!std.mem.eql(u8, &self.magic, &magic)) return error.InvalidMagic;
        if (self.version != version) return error.UnsupportedVersion;
        try validateRawLength(self.raw_byte_len);
        if (self.payload_byte_len == 0) return error.InvalidPayloadLength;
        switch (self.mode) {
            .raw_passthrough => {
                if (self.payload_byte_len != self.raw_byte_len) return error.InvalidPayloadLength;
            },
            .byte_plane_rle, .exp_plane_pack => {
                if (self.payload_byte_len >= self.raw_byte_len) return error.InvalidPayloadLength;
            },
        }
    }

    pub fn elementCount(self: Header) usize {
        return self.raw_byte_len / 2;
    }
};

pub fn validateRawLength(len: usize) Error!void {
    if (len == 0 or len % 2 != 0) return error.InvalidRawLength;
    if (len > max_page_bytes or len > std.math.maxInt(u32)) return error.PageTooLarge;
}

comptime {
    std.debug.assert(@sizeOf(Header) == HEADER_BYTES);
    std.debug.assert(@offsetOf(Header, "metadata_tag") == 48);
}
