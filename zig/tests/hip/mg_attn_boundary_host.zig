//! Host verification of Muse Glimmer attention 32-key online softmax, chunk boundaries, and CUDA math parity.
const std = @import("std");

extern fn tf_host_mg_exp_matches_cuda() bool;
extern fn tf_host_mg_witness_key32(out4: *[4]u16) void;
extern fn tf_host_mg_witness_key256(out4: *[4]u16) void;
extern fn tf_host_mg_multichunk_exact() bool;
extern fn tf_host_mg_merge_edge_exact() bool;

test "mg_attn boundary host: tf_exp and tf_sigmoid match CUDA glue_math.cuh bit-for-bit" {
    try std.testing.expect(tf_host_mg_exp_matches_cuda());
}

test "mg_attn boundary host: key-32 witness yields 0x3c71 across CUDA, HIP prefill and HIP decode (old 64-key: 0x3c70)" {
    var out: [4]u16 = undefined;
    tf_host_mg_witness_key32(&out);
    try std.testing.expectEqual(@as(u16, 0x3c71), out[0]); // CUDA 32-key prompt
    try std.testing.expectEqual(@as(u16, 0x3c71), out[1]); // HIP prefill (32-key half-tile)
    try std.testing.expectEqual(@as(u16, 0x3c71), out[2]); // HIP decode + merge
    try std.testing.expectEqual(@as(u16, 0x3c70), out[3]); // negative control: old 64-key HIP prefill
}

test "mg_attn boundary host: key-256 witness yields 0x3afd across CUDA, HIP prefill and HIP decode (old decode: 0x3afe)" {
    var out: [4]u16 = undefined;
    tf_host_mg_witness_key256(&out);
    try std.testing.expectEqual(@as(u16, 0x3afd), out[0]); // CUDA 32-key prompt
    try std.testing.expectEqual(@as(u16, 0x3afd), out[1]); // HIP prefill (chunk-aligned fold)
    try std.testing.expectEqual(@as(u16, 0x3afd), out[2]); // HIP decode + prefix_max + merge
    try std.testing.expectEqual(@as(u16, 0x3afe), out[3]); // negative control: old unprefixed chunked HIP decode
}

test "mg_attn boundary host: multi-chunk HIP prefill and decode/merge are bit-exact across full and sliding windows" {
    try std.testing.expect(tf_host_mg_multichunk_exact());
}

test "mg_attn boundary host: merge fold scales preserve +Inf, -Inf, NaN and -0.0 semantics" {
    try std.testing.expect(tf_host_mg_merge_edge_exact());
}
