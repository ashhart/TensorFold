//! Native CUDA prefill wrapper tests, split from cuda_native.zig to keep it under the cap.
const Lanes = @import("cuda_native.zig").Lanes;

test "Qwen stepped prefill: cancel between host iterations retains only the last completed cut" {
    try @import("cuda_prefill_test.zig").cancelled(Lanes, Lanes.backend);
}

test "Qwen stepped prefill: a cap (the flag's or fcfs's) cuts on the 128 grid in cold chunks; marks keep at cold cuts" {
    try @import("cuda_prefill_test.zig").capped(Lanes, Lanes.backend);
}

test "Qwen stepped prefill: quarantine between cuts prevents another engine forward" {
    try @import("cuda_prefill_quarantine_test.zig").quarantineStopsForward();
}

test "CUDA prefill adapter: native off vtable and first-before-absorb lifecycle" {
    try @import("cuda_prefill_adapter_test.zig").backend(Lanes, Lanes.backend);
}

test {
    _ = @import("cuda_record_readback.zig");
}
