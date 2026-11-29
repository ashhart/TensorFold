//! ERNIE 5.5 CUDA contract metadata and references, without device execution.
test {
    _ = @import("contract_ernie5_5_head.zig");
    _ = @import("contract_ernie5_5_index.zig");
    _ = @import("contract_ernie5_5_mhc.zig");
    _ = @import("contract_ernie5_5_hca.zig");
}
