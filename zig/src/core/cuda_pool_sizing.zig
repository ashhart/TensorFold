/// Free bytes are sampled at different phases: before pool allocation, then with the old pool still resident.
pub const CudaPoolSizing = struct {
    estimated_free_bytes: u64,
    measured_free_bytes: u64,
    final_free_bytes: u64,
    reserve_bytes: u64,
    growth_room_bytes: u64,
    estimated_pages: u64,
    measured_pages: u64,
    page_bytes: u64,
    page_tokens: u32,
};
