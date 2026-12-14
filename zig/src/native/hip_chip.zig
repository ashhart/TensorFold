//! Public HIP chip labels preserve the RDNA gate identities and name CDNA separately.
pub fn name(generation: anytype) []const u8 {
    return switch (generation) {
        .cdna3 => "cdna3",
        .rdna2 => "rdna2",
        .rdna3, .rdna3_5, .rdna4 => "rdna3",
    };
}
