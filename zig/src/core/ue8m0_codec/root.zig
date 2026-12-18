pub const ue8m0 = @import("ue8m0.zig");
pub const codec = @import("codec.zig");
pub const decodeF32 = ue8m0.decodeF32;
pub const isSentinel = ue8m0.isSentinel;
pub const RowEncoding = codec.RowEncoding;
pub const Error = codec.Error;
pub const max_row_len = codec.max_row_len;
pub const encodedSize = codec.encodedSize;
pub const encodeRow = codec.encodeRow;
pub const decodeRow = codec.decodeRow;
pub const PackedMatrix = codec.PackedMatrix;
pub const Telemetry = codec.Telemetry;
pub const packMatrix = codec.packMatrix;
pub const unpackRow = codec.unpackRow;

test {
    _ = @import("ue8m0_codec_test.zig");
}
