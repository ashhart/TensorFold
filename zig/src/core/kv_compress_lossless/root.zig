pub const frame = @import("frame.zig");
pub const codec = @import("codec.zig");
pub const Header = frame.Header;
pub const CodecMode = frame.CodecMode;
pub const KvDtype = frame.KvDtype;
pub const HEADER_BYTES = frame.HEADER_BYTES;
pub const max_page_bytes = frame.max_page_bytes;
pub const Error = codec.Error;
pub const EncodeReceipt = codec.EncodeReceipt;
pub const DecodeReceipt = codec.DecodeReceipt;
pub const maxEncodedSize = codec.maxEncodedSize;
pub const encodePage = codec.encodePage;
pub const decodePage = codec.decodePage;

test {
    _ = @import("kv_compress_lossless_test.zig");
}
