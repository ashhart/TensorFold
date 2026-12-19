//! Pure-integer hysteretic Log-Structured Context KV boundary trimming state machine.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const rounds_mod = @import("rounds.zig");

pub const Role = rounds_mod.Role;
pub const Message = rounds_mod.Message;
pub const Round = rounds_mod.Round;
pub const Grouped = rounds_mod.Grouped;

pub const ConfigError = error{
    ZeroBudget,
    InvalidWatermarkRatio,
};

pub const StepError = error{
    TokenOverflow,
    HistoryRegressed,
    OutOfMemory,
};

pub const Config = struct {
    budget: u64,
    rho_num: u32 = 3,
    rho_den: u32 = 5,
    pin_first_user_round: bool = true,

    pub fn validate(self: Config) ConfigError!void {
        if (self.budget == 0) return error.ZeroBudget;
        if (self.rho_den == 0 or self.rho_num == 0 or self.rho_num >= self.rho_den) {
            return error.InvalidWatermarkRatio;
        }
    }

    /// Pure-integer floor(budget * rho_num / rho_den) computed in u128 to prevent overflow.
    pub fn watermark(self: Config) u64 {
        const num = @as(u128, self.budget) * @as(u128, self.rho_num);
        return @intCast(num / @as(u128, self.rho_den));
    }
};

pub const TrimOutcome = enum(u8) {
    no_trim_prefix_hit,
    trimmed_to_watermark,
    pinned_exceeds_budget,
};

pub const KeptSpan = struct {
    pinned_end_msg: usize,
    suffix_start_msg: usize,
    total_msgs: usize,

    pub fn keptCount(self: KeptSpan) usize {
        const suffix_len = if (self.suffix_start_msg <= self.total_msgs) self.total_msgs - self.suffix_start_msg else 0;
        return self.pinned_end_msg + suffix_len;
    }

    pub fn isContiguous(self: KeptSpan) bool {
        return self.pinned_end_msg == self.suffix_start_msg;
    }

    /// Materializes the kept messages in exact prompt order (pinned prefix followed by retained round suffix).
    pub fn materialize(self: KeptSpan, allocator: Allocator, messages: []const Message) Allocator.Error![]Message {
        const out = try allocator.alloc(Message, self.keptCount());
        @memcpy(out[0..self.pinned_end_msg], messages[0..self.pinned_end_msg]);
        if (self.suffix_start_msg < self.total_msgs) {
            const tail = messages[self.suffix_start_msg..self.total_msgs];
            @memcpy(out[self.pinned_end_msg..][0..tail.len], tail);
        }
        return out;
    }
};

pub const StepResult = struct {
    outcome: TrimOutcome,
    cut_round: usize,
    prev_cut_round: usize,
    dropped_rounds_delta: usize,
    dropped_rounds_total: usize,
    span: KeptSpan,
    active_tokens: u64,
    pinned_tokens: u64,
    watermark_tokens: u64,
    kv_prefix_preserved: bool,
    kv_reusable_tokens: u64,
    prefix_digest: [32]u8,
};

pub const Telemetry = struct {
    turn_count: u64,
    trim_count: u64,
    prefix_hit_turns: u64,
    cut_round: usize,
    last_active_tokens: u64,
};

fn hashMessage(h: *Sha256, msg: Message) void {
    const role_byte = [_]u8{ @backingInt(msg.role), @intFromBool(msg.has_tool_calls) };
    h.update(&role_byte);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, msg.tokens, .little);
    h.update(&len_buf);
    std.mem.writeInt(u64, &len_buf, msg.tool_call_id.len, .little);
    h.update(&len_buf);
    h.update(msg.tool_call_id);
    std.mem.writeInt(u64, &len_buf, msg.bytes.len, .little);
    h.update(&len_buf);
    h.update(msg.bytes);
}

fn digestKeptPrefix(messages: []const Message, span: KeptSpan, limit: usize) [32]u8 {
    var h = Sha256.init(.{});
    h.update("tf-lsc-prefix-v1\x00");
    var count: usize = 0;
    for (messages[0..span.pinned_end_msg]) |msg| {
        if (count >= limit) break;
        hashMessage(&h, msg);
        count += 1;
    }
    if (count < limit and span.suffix_start_msg < span.total_msgs) {
        for (messages[span.suffix_start_msg..span.total_msgs]) |msg| {
            if (count >= limit) break;
            hashMessage(&h, msg);
            count += 1;
        }
    }
    return h.finalResult();
}

/// Stateful hysteretic LSC context trimmer holding the cut round fixed across turns until tokens exceed budget.
pub const Trimmer = struct {
    config: Config,
    cut_round: usize = 0,
    initialized_cut: bool = false,
    prev_kept_msgs: usize = 0,
    prev_active_tokens: u64 = 0,
    prev_prefix_digest: ?[32]u8 = null,
    turn_count: u64 = 0,
    trim_count: u64 = 0,
    prefix_hit_turns: u64 = 0,

    pub fn init(config: Config) ConfigError!Trimmer {
        try config.validate();
        return .{ .config = config };
    }

    pub fn reset(self: *Trimmer) void {
        self.cut_round = 0;
        self.initialized_cut = false;
        self.prev_kept_msgs = 0;
        self.prev_active_tokens = 0;
        self.prev_prefix_digest = null;
        self.turn_count = 0;
        self.trim_count = 0;
        self.prefix_hit_turns = 0;
    }

    pub fn telemetry(self: Trimmer) Telemetry {
        return .{
            .turn_count = self.turn_count,
            .trim_count = self.trim_count,
            .prefix_hit_turns = self.prefix_hit_turns,
            .cut_round = self.cut_round,
            .last_active_tokens = self.prev_active_tokens,
        };
    }

    /// Evaluates one turn and advances the cut strictly on complete round boundaries only when tokens > B.
    pub fn step(self: *Trimmer, allocator: Allocator, messages: []const Message) StepError!StepResult {
        var grouped = try rounds_mod.group(allocator, messages, self.config.pin_first_user_round);
        defer grouped.deinit(allocator);

        const first_droppable = grouped.firstDroppableRound();
        const prev_cut = if (self.initialized_cut) @max(self.cut_round, first_droppable) else first_droppable;
        if (prev_cut > grouped.rounds.len) return error.HistoryRegressed;

        var active_tokens = try grouped.activeTokens(prev_cut);
        const target_watermark = self.config.watermark();
        var new_cut = prev_cut;
        var outcome: TrimOutcome = .no_trim_prefix_hit;

        if (active_tokens > self.config.budget) {
            const max_cut = if (grouped.rounds.len > first_droppable) grouped.rounds.len - 1 else first_droppable;
            while (new_cut < max_cut and active_tokens > target_watermark) {
                active_tokens -= grouped.rounds[new_cut].tokens;
                new_cut += 1;
            }
            if (active_tokens > self.config.budget) {
                outcome = .pinned_exceeds_budget;
            } else if (new_cut > prev_cut) {
                outcome = .trimmed_to_watermark;
            }
        }

        const span: KeptSpan = .{
            .pinned_end_msg = grouped.pinned_end_msg,
            .suffix_start_msg = grouped.suffixStartMsg(new_cut),
            .total_msgs = grouped.total_msgs,
        };
        const kept_count = span.keptCount();
        const full_digest = digestKeptPrefix(messages, span, kept_count);

        var kv_prefix_preserved = false;
        var kv_reusable_tokens: u64 = 0;
        if (self.prev_prefix_digest) |prior_digest| {
            if (self.prev_kept_msgs > 0 and new_cut == prev_cut and kept_count >= self.prev_kept_msgs) {
                const overlap_digest = digestKeptPrefix(messages, span, self.prev_kept_msgs);
                if (std.mem.eql(u8, &overlap_digest, &prior_digest)) {
                    kv_prefix_preserved = true;
                    kv_reusable_tokens = self.prev_active_tokens;
                }
            }
        }

        self.cut_round = new_cut;
        self.initialized_cut = true;
        self.prev_kept_msgs = kept_count;
        self.prev_active_tokens = active_tokens;
        self.prev_prefix_digest = full_digest;
        self.turn_count += 1;
        if (new_cut > prev_cut) self.trim_count += 1;
        if (kv_prefix_preserved) self.prefix_hit_turns += 1;

        return .{
            .outcome = outcome,
            .cut_round = new_cut,
            .prev_cut_round = prev_cut,
            .dropped_rounds_delta = new_cut - prev_cut,
            .dropped_rounds_total = new_cut - first_droppable,
            .span = span,
            .active_tokens = active_tokens,
            .pinned_tokens = grouped.pinned_tokens,
            .watermark_tokens = target_watermark,
            .kv_prefix_preserved = kv_prefix_preserved,
            .kv_reusable_tokens = kv_reusable_tokens,
            .prefix_digest = full_digest,
        };
    }
};
