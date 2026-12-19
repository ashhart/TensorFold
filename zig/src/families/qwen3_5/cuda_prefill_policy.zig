/// Whether `TF_QWEN_KV_SHARE` may serve a stream: images require content-keyed words so identities never alias.
pub fn canShare(has_prefix: bool, stream: anytype) bool {
    return has_prefix and stream.chunks.len == 0 and (stream.images.len == 0 or stream.key.len == stream.prompt_len);
}

pub fn PrefixType(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .pointer => |ptr| ptr.child,
        else => T,
    };
}

/// A table-first share failure must stop this stream when ownership did not commit.
pub fn prefixPublicationMustAbort(err: anyerror) bool {
    return err == error.QwenLaneTable or err == error.PoolQuarantined;
}

test "Qwen3.5 prefix publication quarantine aborts the current pass" {
    try @import("std").testing.expect(prefixPublicationMustAbort(error.PoolQuarantined));
    try @import("std").testing.expect(prefixPublicationMustAbort(error.QwenLaneTable));
    try @import("std").testing.expect(!prefixPublicationMustAbort(error.NoCachePages));
}
