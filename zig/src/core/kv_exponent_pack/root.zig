//! Lossless bit-exact BF16/FP16 exponent-plane KV compression with random-access tiles.
pub const bf16_plane = @import("bf16_plane.zig");
pub const fp16_plane = @import("fp16_plane.zig");
pub const page_codec = @import("page_codec.zig");

pub const Dtype = page_codec.Dtype;
pub const BlockMode = page_codec.BlockMode;
pub const CodecStats = page_codec.CodecStats;
pub const PageHeader = page_codec.PageHeader;
pub const Error = page_codec.Error;
pub const EncodedAlloc = page_codec.EncodedAlloc;
pub const DecodedAlloc = page_codec.DecodedAlloc;

pub const magic = page_codec.magic;
pub const version = page_codec.version;
pub const header_bytes = page_codec.header_bytes;
pub const block_elems = page_codec.block_elems;
pub const max_page_elems = page_codec.max_page_elems;

pub const maxEncodedSize = page_codec.maxEncodedSize;
pub const encodePage = page_codec.encodePage;
pub const encodePageAlloc = page_codec.encodePageAlloc;
pub const inspectHeader = page_codec.inspectHeader;
pub const decodePage = page_codec.decodePage;
pub const decodePageAlloc = page_codec.decodePageAlloc;
pub const decodeBlock = page_codec.decodeBlock;
pub const decodeRange = page_codec.decodeRange;

test {
    _ = @import("kv_exponent_pack_test.zig");
}
