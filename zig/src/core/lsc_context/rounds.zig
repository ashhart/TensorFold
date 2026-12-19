//! Atomic round-boundary grouping for Log-Structured Context (pinned system/developer + first user round).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Role = enum(u8) {
    system = 0,
    developer = 1,
    user = 2,
    assistant = 3,
    tool = 4,

    pub fn isPromptHeader(self: Role) bool {
        return self == .system or self == .developer;
    }
};

pub const Message = struct {
    role: Role,
    tokens: u64,
    bytes: []const u8 = &.{},
    has_tool_calls: bool = false,
    tool_call_id: []const u8 = &.{},
};

pub const Round = struct {
    start_msg: usize,
    end_msg: usize,
    tokens: u64,
    pinned: bool,
    starts_with_user: bool,

    pub fn msgCount(self: Round) usize {
        return self.end_msg - self.start_msg;
    }
};

pub const GroupError = error{
    TokenOverflow,
    OutOfMemory,
};

pub const Grouped = struct {
    pinned_prefix_msgs: usize,
    pinned_prefix_tokens: u64,
    pinned_end_msg: usize,
    pinned_tokens: u64,
    rounds: []Round,
    total_msgs: usize,
    total_tokens: u64,

    pub fn deinit(self: *Grouped, allocator: Allocator) void {
        allocator.free(self.rounds);
        self.* = undefined;
    }

    pub fn firstDroppableRound(self: Grouped) usize {
        for (self.rounds, 0..) |r, i| {
            if (!r.pinned) return i;
        }
        return self.rounds.len;
    }

    pub fn droppableCount(self: Grouped) usize {
        return self.rounds.len - self.firstDroppableRound();
    }

    /// Suffix start message index for a valid round cut index (equals total_msgs when all droppable rounds drop).
    pub fn suffixStartMsg(self: Grouped, cut_round: usize) usize {
        if (cut_round >= self.rounds.len) return self.total_msgs;
        return self.rounds[cut_round].start_msg;
    }

    /// Active token count for pinned messages plus retained suffix starting at `cut_round`.
    pub fn activeTokens(self: Grouped, cut_round: usize) GroupError!u64 {
        const start = @max(cut_round, self.firstDroppableRound());
        var sum = self.pinned_tokens;
        for (self.rounds[start..]) |r| {
            sum = std.math.add(u64, sum, r.tokens) catch return error.TokenOverflow;
        }
        return sum;
    }
};

/// Groups a message sequence into leading pinned header messages and atomic user/assistant/tool rounds.
pub fn group(allocator: Allocator, messages: []const Message, pin_first_user_round: bool) GroupError!Grouped {
    var prefix_msgs: usize = 0;
    var prefix_tokens: u64 = 0;
    while (prefix_msgs < messages.len and messages[prefix_msgs].role.isPromptHeader()) : (prefix_msgs += 1) {
        prefix_tokens = std.math.add(u64, prefix_tokens, messages[prefix_msgs].tokens) catch {
            return error.TokenOverflow;
        };
    }

    var rounds_list: std.ArrayList(Round) = .empty;
    errdefer rounds_list.deinit(allocator);

    var total_tokens = prefix_tokens;
    var idx = prefix_msgs;
    var pinned_first_done = false;
    while (idx < messages.len) {
        const start = idx;
        const starts_user = messages[idx].role == .user;
        var round_tokens = messages[idx].tokens;
        idx += 1;
        while (idx < messages.len and messages[idx].role != .user) : (idx += 1) {
            round_tokens = std.math.add(u64, round_tokens, messages[idx].tokens) catch {
                return error.TokenOverflow;
            };
        }
        total_tokens = std.math.add(u64, total_tokens, round_tokens) catch return error.TokenOverflow;
        const pin_this = pin_first_user_round and !pinned_first_done and starts_user and rounds_list.items.len == 0;
        if (pin_this) pinned_first_done = true;
        try rounds_list.append(allocator, .{
            .start_msg = start,
            .end_msg = idx,
            .tokens = round_tokens,
            .pinned = pin_this,
            .starts_with_user = starts_user,
        });
    }

    const rounds_slice = try rounds_list.toOwnedSlice(allocator);
    var pinned_end_msg = prefix_msgs;
    var pinned_tokens = prefix_tokens;
    for (rounds_slice) |r| {
        if (!r.pinned) break;
        pinned_end_msg = r.end_msg;
        pinned_tokens = std.math.add(u64, pinned_tokens, r.tokens) catch return error.TokenOverflow;
    }

    return .{
        .pinned_prefix_msgs = prefix_msgs,
        .pinned_prefix_tokens = prefix_tokens,
        .pinned_end_msg = pinned_end_msg,
        .pinned_tokens = pinned_tokens,
        .rounds = rounds_slice,
        .total_msgs = messages.len,
        .total_tokens = total_tokens,
    };
}

/// Checks whether a retained suffix starting at `suffix_start_msg` begins with an orphaned tool message.
pub fn hasOrphanLeadingTool(messages: []const Message, suffix_start_msg: usize) bool {
    if (suffix_start_msg >= messages.len) return false;
    return messages[suffix_start_msg].role == .tool;
}
