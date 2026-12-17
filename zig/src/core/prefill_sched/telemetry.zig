pub const Telemetry = struct {
    preemptions: u64 = 0,
    committed_tokens_preserved: u64 = 0,
    uncommitted_tokens_discarded: u64 = 0,
    spf_reorders: u64 = 0,
    aging_promotions: u64 = 0,
};
