pub const SlotPolicy = struct {
    max_slots: u16,
    reserved_decode_slots: u16,
    max_step_tokens: u32,
    decode_token_cost_per_slot: u32,
    prefill_chunk_cap_tokens: u32,
    kv_page_capacity: u32,
    min_free_kv_pages_for_prefill: u32,

    pub fn validate(self: SlotPolicy) !void {
        if (self.max_slots == 0 or self.max_slots > 256) return error.InvalidSlotCount;
        if (self.reserved_decode_slots > self.max_slots) return error.InvalidDecodeReservation;
        if (self.max_step_tokens == 0) return error.InvalidStepBudget;
        if (self.decode_token_cost_per_slot == 0) return error.InvalidDecodeCost;
        if (self.prefill_chunk_cap_tokens == 0) return error.InvalidPrefillCap;
        if (self.kv_page_capacity == 0) return error.InvalidPageCapacity;
        if (self.min_free_kv_pages_for_prefill > self.kv_page_capacity) return error.InvalidPageReserve;
    }
};
