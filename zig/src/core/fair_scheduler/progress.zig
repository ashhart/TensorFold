const std = @import("std");
const PriorityClass = @import("policy.zig").PriorityClass;

pub const ProgressError = error{
    InvalidBlockSize,
    InvalidCachedTokens,
    InvalidWarmPrefix,
    InvalidProgress,
    GrantBudgetExceeded,
    CounterOverflow,
};

pub fn checkedAdd(lhs: u64, rhs: u64) error{CounterOverflow}!u64 {
    return std.math.add(u64, lhs, rhs) catch error.CounterOverflow;
}

pub const Preview = struct {
    new_done: u64,
    new_committed: u64,
    newly_committed: u64,
    discarded: u64,
    remaining: u64,
    full_completion: bool,
};

// Block-aligned committed-prefix progress; full completion seals the final tail block cleanly.
pub const Progress = struct {
    prompt_tokens: u64 = 0,
    block_tokens: u64 = 1,
    done_tokens: u64 = 0,
    committed_tokens: u64 = 0,

    pub fn init(prompt_tokens: u64, cached_tokens: u64, block_tokens: u64) ProgressError!Progress {
        if (block_tokens == 0) return error.InvalidBlockSize;
        if (cached_tokens > prompt_tokens or cached_tokens % block_tokens != 0)
            return error.InvalidCachedTokens;
        return .{
            .prompt_tokens = prompt_tokens,
            .block_tokens = block_tokens,
            .done_tokens = cached_tokens,
            .committed_tokens = cached_tokens,
        };
    }

    pub fn remaining(self: Progress) u64 {
        return self.prompt_tokens - self.done_tokens;
    }

    pub fn isComplete(self: Progress) bool {
        return self.done_tokens == self.prompt_tokens;
    }

    pub fn committedAfter(self: Progress, done_tokens: u64) u64 {
        if (done_tokens == self.prompt_tokens) return done_tokens;
        return done_tokens - (done_tokens % self.block_tokens);
    }

    pub fn previewProgress(self: Progress, done_tokens: u64, grant_limit: u64) ProgressError!Preview {
        if (done_tokens < self.done_tokens or done_tokens > self.prompt_tokens)
            return error.InvalidProgress;
        if (done_tokens > grant_limit) return error.GrantBudgetExceeded;
        const new_committed = self.committedAfter(done_tokens);
        return .{
            .new_done = done_tokens,
            .new_committed = new_committed,
            .newly_committed = new_committed - self.committed_tokens,
            .discarded = 0,
            .remaining = self.prompt_tokens - done_tokens,
            .full_completion = done_tokens == self.prompt_tokens,
        };
    }

    // Rewinds partial work to the committed block boundary while sealing completed prompts in full.
    pub fn previewRewind(self: Progress) Preview {
        if (self.done_tokens == self.prompt_tokens) {
            return .{
                .new_done = self.prompt_tokens,
                .new_committed = self.prompt_tokens,
                .newly_committed = self.prompt_tokens - self.committed_tokens,
                .discarded = 0,
                .remaining = 0,
                .full_completion = true,
            };
        }
        const aligned = self.done_tokens - (self.done_tokens % self.block_tokens);
        return .{
            .new_done = aligned,
            .new_committed = aligned,
            .newly_committed = aligned - self.committed_tokens,
            .discarded = self.done_tokens - aligned,
            .remaining = self.prompt_tokens - aligned,
            .full_completion = false,
        };
    }

    pub fn apply(self: *Progress, preview: Preview) void {
        self.done_tokens = preview.new_done;
        self.committed_tokens = preview.new_committed;
    }
};

pub const Telemetry = struct {
    admissions: u64 = 0,
    starvation_rescues: u64 = 0,
    locality_boosts: u64 = 0,
    completions: u64 = 0,
    preemptions: u64 = 0,
    preempt_completions: u64 = 0,
    cancellations: u64 = 0,
    tokens_granted: u64 = 0,
    tokens_committed: u64 = 0,
    tokens_preserved: u64 = 0,
    tokens_discarded: u64 = 0,
    class_admissions: [PriorityClass.count]u64 = @splat(0),
    class_tokens_committed: [PriorityClass.count]u64 = @splat(0),
    interactive_floor_blocks: u64 = 0,
    interactive_floor_loans: u64 = 0,
    interactive_floor_reclaims: u64 = 0,
};
