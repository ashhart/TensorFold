//! CUDA device capability checks required before Gemma 4 mapped-host allocation.
const cuda = @import("cuda");

fn check(integrated: bool, can_map_host_memory: bool) !void {
    if (integrated) return error.GemmaEmbeddingHostUnavailableOnUnifiedMemory;
    if (!can_map_host_memory) return error.GemmaEmbeddingHostMappingUnsupported;
}

pub fn require(ctx: *const cuda.Context) !void {
    const integrated = (try ctx.attribute(.integrated)) != 0;
    const can_map_host_memory = if (integrated) false else (try ctx.attribute(.can_map_host_memory)) != 0;
    try check(integrated, can_map_host_memory);
}

test "Gemma 4 mapped host preflight rejects unified and non-mappable devices" {
    try check(false, true);
    try @import("std").testing.expectError(error.GemmaEmbeddingHostMappingUnsupported, check(false, false));
    try @import("std").testing.expectError(error.GemmaEmbeddingHostUnavailableOnUnifiedMemory, check(true, false));
}
