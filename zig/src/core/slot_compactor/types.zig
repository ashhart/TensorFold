pub const SlotId = u16;
pub const Phase = enum { prefill, decode };

pub const AdmitReq = struct {
    request_id: u64,
    phase: Phase = .prefill,
    committed_tokens: u64 = 0,
    total_prompt_tokens: u64,
    kv_pages_held: u32,
    priority_rank: u32 = 0,
    admitted_tick: u64,
    exactness_seal: [32]u8,
    pinned: bool = false,
};

pub const Slot = struct {
    slot_id: SlotId,
    request_id: u64,
    phase: Phase,
    committed_tokens: u64,
    total_prompt_tokens: u64,
    kv_pages_held: u32,
    priority_rank: u32,
    admitted_tick: u64,
    exactness_seal: [32]u8,
    pinned: bool,
};

pub const StepAction = struct {
    request_id: u64,
    slot_id: SlotId,
    phase: Phase,
    token_count: u32,
    budget_cost: u32,
};

pub const StepPlan = struct {
    action_count: u16 = 0,
    decode_count: u16 = 0,
    prefill_count: u16 = 0,
    token_cost: u32 = 0,
};

pub const PreemptReceipt = struct {
    request_id: u64,
    slot_id: SlotId,
    preserved_committed_tokens: u64,
    released_kv_pages: u32,
    exactness_seal: [32]u8,
};

pub const PreemptSummary = struct {
    victim_count: u16 = 0,
    released_kv_pages: u32 = 0,
    preserved_committed_tokens: u64 = 0,
};

pub const SlotMove = struct { request_id: u64, from: SlotId, to: SlotId };
pub const CompactSummary = struct { move_count: u16, active_count: u16 };

pub const Counters = struct {
    admitted: u64 = 0,
    transitioned: u64 = 0,
    finished: u64 = 0,
    finished_tokens: u64 = 0,
    preempted: u64 = 0,
    preserved_tokens: u64 = 0,
    released_pages: u64 = 0,
    compactions: u64 = 0,
    moved_slots: u64 = 0,
    planned_steps: u64 = 0,
    planned_token_cost: u64 = 0,
    committed_tokens: u64 = 0,
};
