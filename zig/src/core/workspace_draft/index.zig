const std = @import("std");

pub const Token = u32;
pub const absent = std.math.maxInt(u64);

pub const Identity = struct {
    workspace: [32]u8,
    tokenizer_sha: [32]u8,

    pub fn check(self: Identity, other: Identity) error{IdentityMismatch}!void {
        if (!std.mem.eql(u8, &self.workspace, &other.workspace) or
            !std.mem.eql(u8, &self.tokenizer_sha, &other.tokenizer_sha)) return error.IdentityMismatch;
    }
};

pub const Config = struct {
    token_capacity: usize,
    bucket_count: usize,
    memory_budget: usize,

    pub fn memoryRequired(self: Config) error{InvalidCapacity}!usize {
        if (self.token_capacity == 0 or self.bucket_count == 0 or self.bucket_count > self.token_capacity)
            return error.InvalidCapacity;
        const cells = std.math.mul(usize, self.token_capacity, @sizeOf(Cell)) catch return error.InvalidCapacity;
        const buckets = std.math.mul(usize, self.bucket_count, @sizeOf(Bucket)) catch return error.InvalidCapacity;
        const arrays = std.math.add(usize, cells, buckets) catch return error.InvalidCapacity;
        return std.math.add(usize, arrays, @sizeOf(Index)) catch return error.InvalidCapacity;
    }
};

const Cell = struct {
    stamp: u64 = absent,
    span_start: u64 = 0,
    previous: u64 = absent,
    token: Token = 0,
};

// Full absolute stamps encode both ring position and generation; they never wrap.
const Bucket = struct { stamp: u64 = absent };

pub const Proposal = struct {
    tokens: []const Token,
    matched: usize = 0,
};

// Owns only token IDs and metadata; callers tokenize each file or accepted turn with this exact identity.
pub const Index = struct {
    allocator: std.mem.Allocator,
    identity: Identity,
    cells: []Cell,
    buckets: []Bucket,
    next: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, identity: Identity, config: Config) !Index {
        if (try config.memoryRequired() > config.memory_budget) return error.BudgetExceeded;
        const cells = try allocator.alloc(Cell, config.token_capacity);
        errdefer allocator.free(cells);
        const buckets = try allocator.alloc(Bucket, config.bucket_count);
        @memset(cells, .{});
        @memset(buckets, .{});
        return .{ .allocator = allocator, .identity = identity, .cells = cells, .buckets = buckets };
    }

    pub fn deinit(self: *Index) void {
        self.allocator.free(self.buckets);
        self.allocator.free(self.cells);
        self.* = undefined;
    }

    // Reset clears every link before reusing generation zero, including when rebinding the tokenizer.
    pub fn reset(self: *Index, identity: Identity) void {
        @memset(self.cells, .{});
        @memset(self.buckets, .{});
        self.next = 0;
        self.identity = identity;
    }

    pub fn bucketFor(self: *const Index, token: Token) usize {
        const hash = @as(u64, token) *% 0x9e3779b97f4a7c15;
        return @intCast((hash ^ (hash >> 32)) % self.buckets.len);
    }

    pub fn count(self: *const Index) usize {
        return @intCast(@min(self.next, self.cells.len));
    }

    // One append is one span; continuations never cross a file or accepted-turn boundary.
    pub fn append(self: *Index, identity: Identity, tokens: []const Token) !void {
        try self.identity.check(identity);
        const end = std.math.add(u64, self.next, tokens.len) catch return error.GenerationExhausted;
        const start = self.next;
        for (tokens) |token| {
            const stamp = self.next;
            const slot: usize = @intCast(stamp % self.cells.len);
            const bucket = &self.buckets[self.bucketFor(token)];
            self.cells[slot] = .{ .stamp = stamp, .span_start = start, .previous = bucket.stamp, .token = token };
            bucket.stamp = stamp;
            self.next += 1;
        }
        std.debug.assert(self.next == end);
    }

    fn cellAt(self: *const Index, stamp: u64) ?*const Cell {
        if (stamp == absent or stamp >= self.next) return null;
        const cell = &self.cells[@intCast(stamp % self.cells.len)];
        return if (cell.stamp == stamp) cell else null;
    }

    pub fn propose(self: *const Index, context_tail: []const Token, max_draft_len: usize, out_buf: []Token) !Proposal {
        if (max_draft_len > out_buf.len) return error.OutputTooSmall;
        if (context_tail.len == 0 or max_draft_len == 0) return .{ .tokens = out_buf[0..0] };
        const last = context_tail[context_tail.len - 1];
        var stamp = self.buckets[self.bucketFor(last)].stamp;
        var best_stamp: u64 = absent;
        var best_match: usize = 0;
        var best_len: usize = 0;
        var visits: usize = 0;
        while (visits < self.cells.len) : (visits += 1) {
            const cell = self.cellAt(stamp) orelse break;
            const previous = cell.previous;
            if (cell.token == last) {
                var matched: usize = 1;
                while (matched < context_tail.len and matched < self.cells.len and matched <= stamp) {
                    const back = self.cellAt(stamp - matched) orelse break;
                    if (back.span_start != cell.span_start or back.token != context_tail[context_tail.len - matched - 1])
                        break;
                    matched += 1;
                }
                var len: usize = 0;
                const available: usize = @intCast(@min(self.next - stamp - 1, max_draft_len));
                while (len < available) : (len += 1) {
                    const forward = self.cellAt(stamp + 1 + len) orelse break;
                    if (forward.span_start != cell.span_start) break;
                }
                if (len > 0 and (matched > best_match or
                    (matched == best_match and (best_stamp == absent or stamp > best_stamp))))
                {
                    best_stamp = stamp;
                    best_match = matched;
                    best_len = len;
                }
            }
            if (previous == absent or previous >= stamp) break;
            stamp = previous;
        }
        for (out_buf[0..best_len], 0..) |*token, offset| {
            token.* = self.cellAt(best_stamp + 1 + offset).?.token;
        }
        return .{ .tokens = out_buf[0..best_len], .matched = best_match };
    }
};
