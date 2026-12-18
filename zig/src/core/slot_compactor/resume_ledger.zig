const std = @import("std");
const SlotTable = @import("compactor.zig").SlotTable;
const types = @import("types.zig");

pub const KvPageSpan = struct {
    page_offset: u32,
    committed_pages: u32,
    tokens_per_page: u32,

    pub fn requiredPages(committed_tokens: u64, tokens_per_page: u32) !u32 {
        if (tokens_per_page == 0) return error.InvalidPageStride;
        if (committed_tokens == 0) return 0;
        const pages = try std.math.add(u64, (committed_tokens - 1) / tokens_per_page, 1);
        if (pages > std.math.maxInt(u32)) return error.Overflow;
        return @intCast(pages);
    }

    pub fn validate(self: KvPageSpan, committed_tokens: u64) !void {
        const needed = try requiredPages(committed_tokens, self.tokens_per_page);
        if (self.committed_pages < needed) return error.KvPageCoverageShort;
        _ = try std.math.add(u32, self.page_offset, self.committed_pages);
    }

    pub fn endPageOffset(self: KvPageSpan) !u32 {
        return std.math.add(u32, self.page_offset, self.committed_pages);
    }
};

pub const ResumeCheckpoint = struct {
    request_id: u64,
    phase: types.Phase,
    committed_tokens: u64,
    total_prompt_tokens: u64,
    kv_span: KvPageSpan,
    priority_rank: u32,
    admitted_tick: u64,
    exactness_seal: [32]u8,
    pinned: bool,
    preempt_count: u32,
    resume_count: u32,
    generation: u64,
    parked: bool,
};

pub const ResumeResult = struct {
    slot_id: types.SlotId,
    checkpoint: ResumeCheckpoint,
};

pub const LedgerCounters = struct {
    checkpoints_recorded: u64 = 0,
    resumes_completed: u64 = 0,
    multi_cycle_resumes: u64 = 0,
    tokens_checkpointed: u64 = 0,
    tokens_restored: u64 = 0,
    kv_pages_restored: u64 = 0,
    evictions_discarded: u64 = 0,
};

pub const ResumeLedger = struct {
    allocator: std.mem.Allocator,
    entries: []?ResumeCheckpoint,
    active_entries: u16 = 0,
    parked_count: u16 = 0,
    next_generation: u64 = 1,
    counters: LedgerCounters = .{},

    pub fn init(allocator: std.mem.Allocator, max_entries: u16) !ResumeLedger {
        if (max_entries == 0 or max_entries > 256) return error.InvalidLedgerCapacity;
        const entries = try allocator.alloc(?ResumeCheckpoint, max_entries);
        @memset(entries, null);
        return .{ .allocator = allocator, .entries = entries };
    }

    pub fn deinit(self: *ResumeLedger) void {
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    pub fn get(self: *const ResumeLedger, request_id: u64) ?ResumeCheckpoint {
        const idx = self.find(request_id) orelse return null;
        return self.entries[idx];
    }

    // Records a sealed preemption checkpoint while enforcing monotonic progress and stable KV offsets.
    pub fn recordPreemption(
        self: *ResumeLedger,
        receipt: types.PreemptReceipt,
        phase: types.Phase,
        total_prompt_tokens: u64,
        priority_rank: u32,
        admitted_tick: u64,
        pinned: bool,
        kv_page_offset: u32,
        tokens_per_page: u32,
    ) !ResumeCheckpoint {
        if (phase == .prefill and receipt.preserved_committed_tokens > total_prompt_tokens)
            return error.InvalidProgress;
        if (phase == .decode and receipt.preserved_committed_tokens < total_prompt_tokens)
            return error.PromptIncomplete;
        const span: KvPageSpan = .{
            .page_offset = kv_page_offset,
            .committed_pages = receipt.released_kv_pages,
            .tokens_per_page = tokens_per_page,
        };
        try span.validate(receipt.preserved_committed_tokens);
        const existing = self.find(receipt.request_id);
        var slot_idx: usize = 0;
        var preempt_count: u32 = 1;
        var resume_count: u32 = 0;
        var next_active = self.active_entries;
        if (existing) |idx| {
            const prev = self.entries[idx].?;
            if (prev.parked) return error.AlreadyParked;
            if (total_prompt_tokens != prev.total_prompt_tokens) return error.PromptLengthMismatch;
            if (prev.phase == .decode and phase == .prefill) return error.PhaseRegression;
            if (kv_page_offset != prev.kv_span.page_offset) return error.KvPageOffsetDrift;
            if (tokens_per_page != prev.kv_span.tokens_per_page) return error.KvPageStrideMismatch;
            if (receipt.preserved_committed_tokens < prev.committed_tokens) return error.ProgressRegression;
            preempt_count = try std.math.add(u32, prev.preempt_count, 1);
            resume_count = prev.resume_count;
            slot_idx = idx;
        } else {
            slot_idx = self.freeIndex() orelse return error.LedgerFull;
            next_active = try std.math.add(u16, self.active_entries, 1);
        }
        const generation = self.next_generation;
        const next_gen = try std.math.add(u64, self.next_generation, 1);
        const next_parked = try std.math.add(u16, self.parked_count, 1);
        var counters = self.counters;
        counters.checkpoints_recorded = try std.math.add(u64, counters.checkpoints_recorded, 1);
        counters.tokens_checkpointed = try std.math.add(u64, counters.tokens_checkpointed, receipt.preserved_committed_tokens);
        const ckpt: ResumeCheckpoint = .{
            .request_id = receipt.request_id,
            .phase = phase,
            .committed_tokens = receipt.preserved_committed_tokens,
            .total_prompt_tokens = total_prompt_tokens,
            .kv_span = span,
            .priority_rank = priority_rank,
            .admitted_tick = admitted_tick,
            .exactness_seal = receipt.exactness_seal,
            .pinned = pinned,
            .preempt_count = preempt_count,
            .resume_count = resume_count,
            .generation = generation,
            .parked = true,
        };
        self.entries[slot_idx] = ckpt;
        self.active_entries = next_active;
        self.parked_count = next_parked;
        self.next_generation = next_gen;
        self.counters = counters;
        return ckpt;
    }

    // Executes preemption and checkpointing atomically across both table and ledger using stack staging.
    pub fn preemptAndCheckpoint(
        self: *ResumeLedger,
        table: *SlotTable,
        needed_pages: u32,
        kv_page_offset: u32,
        tokens_per_page: u32,
        out_victims: []types.PreemptReceipt,
    ) !types.PreemptSummary {
        if (tokens_per_page == 0) return error.InvalidPageStride;
        if (needed_pages == 0) return .{};
        var probe_slots: [256]?types.Slot = @splat(null);
        @memcpy(probe_slots[0..table.slots.len], table.slots);
        var probe_table = table.*;
        probe_table.slots = probe_slots[0..table.slots.len];
        var probe_victims: [256]types.PreemptReceipt = undefined;
        const summary = try probe_table.preemptForMemory(needed_pages, &probe_victims);
        if (out_victims.len < summary.victim_count) return error.OutputTooSmall;
        var probe_entries: [256]?ResumeCheckpoint = @splat(null);
        @memcpy(probe_entries[0..self.entries.len], self.entries);
        var probe_ledger = self.*;
        probe_ledger.entries = probe_entries[0..self.entries.len];
        for (probe_victims[0..summary.victim_count]) |victim| {
            const orig = table.slots[victim.slot_id] orelse return error.UnknownRequest;
            _ = try probe_ledger.recordPreemption(
                victim,
                orig.phase,
                orig.total_prompt_tokens,
                orig.priority_rank,
                orig.admitted_tick,
                orig.pinned,
                kv_page_offset,
                tokens_per_page,
            );
        }
        @memcpy(out_victims[0..summary.victim_count], probe_victims[0..summary.victim_count]);
        @memcpy(table.slots, probe_slots[0..table.slots.len]);
        table.active_count = probe_table.active_count;
        table.decode_count = probe_table.decode_count;
        table.pages_held = probe_table.pages_held;
        table.counters = probe_table.counters;
        @memcpy(self.entries, probe_entries[0..self.entries.len]);
        self.active_entries = probe_ledger.active_entries;
        self.parked_count = probe_ledger.parked_count;
        self.next_generation = probe_ledger.next_generation;
        self.counters = probe_ledger.counters;
        return summary;
    }

    pub fn resumeIntoTable(
        self: *ResumeLedger,
        table: *SlotTable,
        request_id: u64,
        kv_pages_allocated: u32,
        expected_seal: [32]u8,
        expected_generation: u64,
        resume_tick: u64,
    ) !ResumeResult {
        const idx = self.find(request_id) orelse return error.UnknownCheckpoint;
        var ckpt = self.entries[idx].?;
        if (!ckpt.parked) return error.CheckpointNotParked;
        if (ckpt.generation != expected_generation) return error.StaleCheckpoint;
        if (!std.mem.eql(u8, &ckpt.exactness_seal, &expected_seal)) return error.SealMismatch;
        const needed = try KvPageSpan.requiredPages(ckpt.committed_tokens, ckpt.kv_span.tokens_per_page);
        if (kv_pages_allocated < needed or kv_pages_allocated < ckpt.kv_span.committed_pages)
            return error.KvPageCoverageShort;
        _ = try std.math.add(u32, ckpt.kv_span.page_offset, kv_pages_allocated);
        const next_resumes = try std.math.add(u32, ckpt.resume_count, 1);
        const next_parked = try std.math.sub(u16, self.parked_count, 1);
        var counters = self.counters;
        counters.resumes_completed = try std.math.add(u64, counters.resumes_completed, 1);
        if (ckpt.preempt_count > 1) {
            counters.multi_cycle_resumes = try std.math.add(u64, counters.multi_cycle_resumes, 1);
        }
        counters.tokens_restored = try std.math.add(u64, counters.tokens_restored, ckpt.committed_tokens);
        counters.kv_pages_restored = try std.math.add(u64, counters.kv_pages_restored, kv_pages_allocated);
        const req: types.AdmitReq = .{
            .request_id = ckpt.request_id,
            .phase = ckpt.phase,
            .committed_tokens = ckpt.committed_tokens,
            .total_prompt_tokens = ckpt.total_prompt_tokens,
            .kv_pages_held = kv_pages_allocated,
            .priority_rank = ckpt.priority_rank,
            .admitted_tick = resume_tick,
            .exactness_seal = ckpt.exactness_seal,
            .pinned = ckpt.pinned,
        };
        const slot_id = try table.admit(req);
        ckpt.parked = false;
        ckpt.resume_count = next_resumes;
        ckpt.admitted_tick = resume_tick;
        ckpt.kv_span.committed_pages = kv_pages_allocated;
        self.entries[idx] = ckpt;
        self.parked_count = next_parked;
        self.counters = counters;
        return .{ .slot_id = slot_id, .checkpoint = ckpt };
    }

    pub fn completeRequest(self: *ResumeLedger, request_id: u64) !void {
        const idx = self.find(request_id) orelse return error.UnknownCheckpoint;
        const ckpt = self.entries[idx].?;
        if (ckpt.parked) return error.CheckpointParked;
        self.active_entries = try std.math.sub(u16, self.active_entries, 1);
        self.entries[idx] = null;
    }

    pub fn discardParked(self: *ResumeLedger, request_id: u64) !void {
        const idx = self.find(request_id) orelse return error.UnknownCheckpoint;
        const ckpt = self.entries[idx].?;
        if (!ckpt.parked) return error.CheckpointNotParked;
        const next_active = try std.math.sub(u16, self.active_entries, 1);
        const next_parked = try std.math.sub(u16, self.parked_count, 1);
        const discarded = try std.math.add(u64, self.counters.evictions_discarded, 1);
        self.entries[idx] = null;
        self.active_entries = next_active;
        self.parked_count = next_parked;
        self.counters.evictions_discarded = discarded;
    }

    pub fn verifySlotLineage(self: *const ResumeLedger, slot: types.Slot) !void {
        const ckpt = self.get(slot.request_id) orelse return error.UnknownCheckpoint;
        if (ckpt.parked) return error.CheckpointParked;
        if (slot.total_prompt_tokens != ckpt.total_prompt_tokens) return error.PromptLengthMismatch;
        if (slot.committed_tokens < ckpt.committed_tokens) return error.ProgressRegression;
    }

    fn find(self: *const ResumeLedger, request_id: u64) ?usize {
        for (self.entries, 0..) |entry, i| {
            if (entry) |ckpt| {
                if (ckpt.request_id == request_id) return i;
            }
        }
        return null;
    }

    fn freeIndex(self: *const ResumeLedger) ?usize {
        for (self.entries, 0..) |entry, i| {
            if (entry == null) return i;
        }
        return null;
    }
};
