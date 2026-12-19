const Telemetry = @import("telemetry.zig").Telemetry;

pub const Error = error{ InvalidBlockSize, InvalidCachedTokens, InvalidProgress };

pub const Resume = struct {
    next_token: u64,
    remaining_tokens: u64,
};

// The caller retains KV below next_token and releases all scratch at or above that offset.
pub const Progress = struct {
    prompt_tokens: u64 = 0,
    block_tokens: u64 = 1,
    done_tokens: u64 = 0,
    committed_tokens: u64 = 0,

    pub fn init(prompt_tokens: u64, cached_tokens: u64, block_tokens: u64) Error!Progress {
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

    // Call only after the token work and corresponding KV writes have completed successfully.
    pub fn recordDone(self: *Progress, done_tokens: u64) Error!void {
        if (done_tokens < self.done_tokens or done_tokens > self.prompt_tokens) return error.InvalidProgress;
        self.done_tokens = done_tokens;
        self.committed_tokens = done_tokens - done_tokens % self.block_tokens;
    }

    pub fn remaining(self: Progress) u64 {
        return self.prompt_tokens - self.done_tokens;
    }

    // Preservation counts tokens retained at each event, including a prefix retained at multiple events.
    pub fn preempt(self: *Progress, telemetry: *Telemetry) Resume {
        telemetry.preemptions +|= 1;
        telemetry.committed_tokens_preserved +|= self.committed_tokens;
        telemetry.uncommitted_tokens_discarded +|= self.done_tokens - self.committed_tokens;
        self.done_tokens = self.committed_tokens;
        return .{ .next_token = self.done_tokens, .remaining_tokens = self.remaining() };
    }
};
