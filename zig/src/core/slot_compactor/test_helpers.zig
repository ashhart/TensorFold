const sc = @import("root.zig");

pub fn policy() sc.SlotPolicy {
    return .{
        .max_slots = 6,
        .reserved_decode_slots = 2,
        .max_step_tokens = 12,
        .decode_token_cost_per_slot = 2,
        .prefill_chunk_cap_tokens = 4,
        .kv_page_capacity = 100,
        .min_free_kv_pages_for_prefill = 10,
    };
}

pub fn request(id: u64, phase: sc.Phase) sc.AdmitReq {
    return .{
        .request_id = id,
        .phase = phase,
        .committed_tokens = if (phase == .decode) 11 else 0,
        .total_prompt_tokens = 10,
        .kv_pages_held = 5,
        .priority_rank = @intCast(id),
        .admitted_tick = id,
        .exactness_seal = @splat(@truncate(id)),
    };
}

pub const Snapshot = struct {
    slots: [256]?sc.Slot = @splat(null),
    active: u16,
    decodes: u16,
    pages: u32,
    counters: sc.Counters,

    pub fn take(table: *const sc.SlotTable) Snapshot {
        var snapshot: Snapshot = .{
            .active = table.active_count,
            .decodes = table.decode_count,
            .pages = table.pages_held,
            .counters = table.counters,
        };
        @memcpy(snapshot.slots[0..table.slots.len], table.slots);
        return snapshot;
    }
};
