const std = @import("std");
const draft = @import("workspace_draft.zig");
const cache = @import("index.zig");
const Index = draft.Index;
const Gate = draft.Gate;
const Token = draft.Token;
const snapshot = draft.snapshot;
const testing = std.testing;
const identity: draft.Identity = .{ .workspace = @splat(1), .tokenizer_sha = @splat(2) };

fn config(capacity: usize, buckets: usize) draft.Config {
    var result: draft.Config = .{ .token_capacity = capacity, .bucket_count = buckets, .memory_budget = 0 };
    result.memory_budget = result.memoryRequired() catch 0;
    return result;
}

fn expectProposal(index: *const Index, context: []const Token, expected: []const Token, matched: usize) !void {
    var out: [16]Token = @splat(0xdeadbeef);
    const result = try index.propose(context, 8, out[1..9]);
    try testing.expectEqualSlices(Token, expected, result.tokens);
    try testing.expectEqual(matched, result.matched);
    try testing.expectEqual(@as(Token, 0xdeadbeef), out[0]);
    try testing.expectEqual(@as(Token, 0xdeadbeef), out[9]);
}

test "longest exact suffix wins before recency and recency breaks equal matches" {
    var index = try Index.init(testing.allocator, identity, config(64, 1));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3, 40, 41 });
    try index.append(identity, &.{ 2, 3, 50, 51 });
    try index.append(identity, &.{ 3, 60 });
    try expectProposal(&index, &.{ 9, 1, 2, 3 }, &.{ 40, 41 }, 3);
    try index.append(identity, &.{ 1, 2, 3, 70, 71 });
    for (0..10) |_| try expectProposal(&index, &.{ 1, 2, 3 }, &.{ 70, 71 }, 3);
    try expectProposal(&index, &.{3}, &.{ 70, 71 }, 1);
}

test "span boundaries stop matching and proposals across files and accepted turns" {
    var index = try Index.init(testing.allocator, identity, config(32, 7));
    defer index.deinit();
    try index.append(identity, &.{ 8, 1 });
    try index.append(identity, &.{ 2, 3 });
    try expectProposal(&index, &.{1}, &.{}, 0);
    try expectProposal(&index, &.{ 1, 2 }, &.{3}, 1);
    try index.append(identity, &.{});
    try expectProposal(&index, &.{2}, &.{3}, 1);
}

test "more than three ring generations never resolve stale bucket heads or links" {
    var index = try Index.init(testing.allocator, identity, config(8, 8));
    defer index.deinit();
    var out: [8]Token = undefined;
    for (0..40) |round| {
        const base: Token = @intCast(round * 16);
        try index.append(identity, &.{ base, base + 1, base + 2, base + 3 });
        try expectProposal(&index, &.{ base, base + 1 }, &.{ base + 2, base + 3 }, 2);
        for (0..round -| 1) |old| {
            const stale: Token = @intCast(old * 16);
            try testing.expectEqual(@as(usize, 0), (try index.propose(&.{stale}, 8, &out)).tokens.len);
        }
        for (index.buckets) |bucket| {
            if (bucket.stamp == cache.absent) continue;
            const slot: usize = @intCast(bucket.stamp % index.cells.len);
            if (index.cells[slot].stamp != bucket.stamp)
                try testing.expect(bucket.stamp < index.next - index.count());
        }
    }
    try testing.expectEqual(@as(u64, 160), index.next);
    try testing.expectEqual(@as(usize, 8), index.count());
}

test "colliding repeated tokens cannot link newer slots into an expired generation" {
    var index = try Index.init(testing.allocator, identity, config(5, 1));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 99 });
    for (0..20) |_| try index.append(identity, &.{ 1, 3, 4 });
    try expectProposal(&index, &.{ 1, 2 }, &.{}, 0);
    try expectProposal(&index, &.{1}, &.{ 3, 4 }, 1);
}

test "oversized spans retain only the live suffix and never match overwritten prefix tokens" {
    var index = try Index.init(testing.allocator, identity, config(5, 2));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 });
    try expectProposal(&index, &.{ 5, 6, 7, 8 }, &.{ 9, 10, 11 }, 2);
    try expectProposal(&index, &.{5}, &.{}, 0);
}

test "workspace and exact tokenizer SHA mismatch refuse inserts and gated proposals" {
    var index = try Index.init(testing.allocator, identity, config(16, 4));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3 });
    for (0..2) |which| {
        var wrong = identity;
        if (which == 0) wrong.tokenizer_sha[31] ^= 1 else wrong.workspace[31] ^= 1;
        try testing.expectError(error.IdentityMismatch, index.append(wrong, &.{ 4, 5 }));
        var gate = try Gate.init(wrong, 4);
        var out: [4]Token = undefined;
        try testing.expectError(error.IdentityMismatch, gate.propose(&index, &.{1}, &out));
        try testing.expectEqual(@as(u64, 3), index.next);
    }
    try expectProposal(&index, &.{1}, &.{ 2, 3 }, 1);
}

test "reset clears all generations and rebinds both identities" {
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3 });
    var rebound = identity;
    rebound.tokenizer_sha[0] ^= 1;
    index.reset(rebound);
    try testing.expectEqual(@as(u64, 0), index.next);
    try expectProposal(&index, &.{1}, &.{}, 0);
    try testing.expectError(error.IdentityMismatch, index.append(identity, &.{ 1, 2 }));
    try index.append(rebound, &.{ 4, 5 });
    try expectProposal(&index, &.{4}, &.{5}, 1);
}

test "capacities budgets generation exhaustion and output bounds refuse without mutation" {
    for ([_]draft.Config{
        config(0, 0),                                                     config(1, 0), config(1, 2), config(std.math.maxInt(usize), 1),
        config(std.math.maxInt(usize) / 32, std.math.maxInt(usize) / 32),
    }) |bad| try testing.expectError(error.InvalidCapacity, Index.init(testing.allocator, identity, bad));
    var small = config(8, 2);
    small.memory_budget -= 1;
    try testing.expectError(error.BudgetExceeded, Index.init(testing.allocator, identity, small));
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    var out: [2]Token = .{ 99, 99 };
    try testing.expectError(error.OutputTooSmall, index.propose(&.{1}, 3, &out));
    try testing.expectEqualSlices(Token, &.{ 99, 99 }, &out);
    try testing.expectEqual(@as(usize, 0), (try index.propose(&.{}, 2, &out)).tokens.len);
    try testing.expectEqual(@as(usize, 0), (try index.propose(&.{1}, 0, &.{})).tokens.len);
    index.next = std.math.maxInt(u64) - 1;
    try testing.expectError(error.GenerationExhausted, index.append(identity, &.{ 1, 2 }));
    try testing.expectEqual(std.math.maxInt(u64) - 1, index.next);
    try index.append(identity, &.{1});
    try testing.expectError(error.GenerationExhausted, index.append(identity, &.{2}));
    index.reset(identity);
    try index.append(identity, &.{ 1, 2 });
    try expectProposal(&index, &.{1}, &.{2}, 1);
}

test "bounded proposal length preserves caller canaries" {
    var index = try Index.init(testing.allocator, identity, config(16, 4));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3, 4, 5, 6 });
    var out: [4]Token = @splat(99);
    const proposed = try index.propose(&.{1}, 2, out[1..3]);
    try testing.expectEqualSlices(Token, &.{ 2, 3 }, proposed.tokens);
    try testing.expectEqualSlices(Token, &.{ 99, 2, 3, 99 }, &out);
}

test "target equality releases only matching prefix tokens and backs off on rejection" {
    var gate = try Gate.init(identity, 8);
    var out: [8]Token = @splat(99);
    const accepted = try gate.verify(&.{ 2, 3, 4, 5 }, &.{ 2, 3, 9, 5 }, out[1..5]);
    try testing.expectEqualSlices(Token, &.{ 2, 3 }, accepted);
    try testing.expectEqualSlices(Token, &.{ 99, 2, 3, 99, 99, 99, 99, 99 }, &out);
    try testing.expectEqual(@as(u32, 3), gate.draft_limit);
    try testing.expectEqual(@as(u8, 1), gate.recent_count);
    try testing.expectEqual(@as(u8, 0), gate.recent_outcomes);
    const partial = try gate.verify(&.{ 2, 3, 4 }, &.{2}, &out);
    try testing.expectEqualSlices(Token, &.{2}, partial);
    try testing.expectEqual(@as(u32, 1), gate.draft_limit);
    try testing.expect(gate.valid());
}

test "novel prose pauses then repetitive code recovers immediately to maximum draft length" {
    var index = try Index.init(testing.allocator, identity, config(32, 8));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    var gate = try Gate.init(identity, 8);
    var proposal: [8]Token = undefined;
    var verified: [8]Token = undefined;
    for (0..6) |_| {
        while (gate.cooldown > 0) {
            try testing.expectEqual(@as(usize, 0), (try gate.propose(&index, &.{1}, &proposal)).tokens.len);
        }
        const p = try gate.propose(&index, &.{1}, &proposal);
        try testing.expectEqual(@as(usize, 0), (try gate.verify(p.tokens, &.{99}, &verified)).len);
        try testing.expect(gate.valid());
    }
    try testing.expectEqual(@as(u8, 8), gate.cooldown);
    for (0..8) |_| try testing.expectEqual(@as(usize, 0), (try gate.propose(&index, &.{1}, &proposal)).tokens.len);
    const probe = try gate.propose(&index, &.{1}, &proposal);
    try testing.expectEqual(@as(usize, 1), probe.tokens.len);
    try testing.expectEqualSlices(Token, &.{2}, try gate.verify(probe.tokens, &.{2}, &verified));
    try testing.expectEqual(@as(u32, 8), gate.draft_limit);
    try testing.expectEqual(@as(usize, 8), (try gate.propose(&index, &.{1}, &proposal)).tokens.len);
    try testing.expectEqual(@as(u8, 1), gate.recent_outcomes);
    try testing.expect(gate.valid());
    gate.reset(identity);
    try testing.expectEqual(@as(u8, 0), gate.recent_count);
    try testing.expectEqual(@as(u8, 0), gate.recent_outcomes);
}

test "invalid gate requests leave feedback and output untouched" {
    try testing.expectError(error.InvalidDraftLimit, Gate.init(identity, 0));
    if (@sizeOf(usize) > 4) try testing.expectError(error.InvalidDraftLimit, Gate.init(identity, std.math.maxInt(usize)));
    var gate = try Gate.init(identity, 4);
    var out: [4]Token = @splat(99);
    try testing.expectError(error.InvalidVerification, gate.verify(&.{}, &.{1}, &out));
    try testing.expectError(error.InvalidVerification, gate.verify(&.{1}, &.{}, &out));
    try testing.expectError(error.InvalidVerification, gate.verify(&.{ 1, 2, 3, 4, 5 }, &.{1}, &out));
    try testing.expectError(error.OutputTooSmall, gate.verify(&.{ 1, 2 }, &.{ 1, 2 }, out[0..1]));
    try testing.expectEqual(@as(u8, 0), gate.recent_count);
    try testing.expectEqualSlices(Token, &.{ 99, 99, 99, 99 }, &out);
}

test "hot append propose verification and snapshot encoding never allocate" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var index = try Index.init(failing.allocator(), identity, config(16, 4));
    defer index.deinit();
    const before = failing.alloc_index;
    failing.fail_index = before;
    failing.resize_fail_index = failing.resize_index;
    var gate = try Gate.init(identity, 4);
    var out: [4]Token = undefined;
    var verified: [4]Token = undefined;
    var bytes: [512]u8 = undefined;
    for (0..100) |_| {
        try index.append(identity, &.{ 1, 2, 3, 4, 5 });
        const p = try gate.propose(&index, &.{1}, &out);
        try testing.expectEqualSlices(Token, &.{ 2, 3, 4, 5 }, try gate.verify(p.tokens, &.{ 2, 3, 4, 5 }, &verified));
        _ = try snapshot.encode(&index, gate, &bytes);
    }
    try testing.expectEqual(before, failing.alloc_index);
    try testing.expect(!failing.has_induced_failure);
}

fn allocationLifecycle(allocator: std.mem.Allocator) !void {
    var index = try Index.init(allocator, identity, config(16, 4));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3, 4 });
    var bytes: [512]u8 = undefined;
    const encoded = try snapshot.encode(&index, try Gate.init(identity, 4), &bytes);
    var restored = try snapshot.decode(allocator, identity, config(16, 4), encoded);
    defer restored.deinit();
    try expectProposal(&restored.index, &.{1}, &.{ 2, 3, 4 }, 1);
}

test "every index construction and snapshot decode OOM site releases partial allocations" {
    try testing.checkAllAllocationFailures(testing.allocator, allocationLifecycle, .{});
}

fn resign(bytes: []u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[0 .. bytes.len - 32], &digest, .{});
    @memcpy(bytes[bytes.len - 32 ..], &digest);
}

test "snapshot is deterministic across wrapped spans and continued appends after restore" {
    var index = try Index.init(testing.allocator, identity, config(9, 3));
    defer index.deinit();
    for (0..5) |_| try index.append(identity, &.{ 1, 2, 3, 4, 5 });
    var gate = try Gate.init(identity, 4);
    var accepted: [4]Token = undefined;
    _ = try gate.verify(&.{ 2, 3, 4, 5 }, &.{99}, &accepted);
    var bytes: [512]u8 = undefined;
    const encoded = try snapshot.encode(&index, gate, &bytes);
    var restored = try snapshot.decode(testing.allocator, identity, config(9, 3), encoded);
    defer restored.deinit();
    var again: [512]u8 = undefined;
    try testing.expectEqualSlices(u8, encoded, try snapshot.encode(&restored.index, restored.gate, &again));
    try testing.expectEqual(index.next, restored.index.next);
    try testing.expectEqual(gate.draft_limit, restored.gate.draft_limit);
    try expectProposal(&restored.index, &.{1}, &.{ 2, 3, 4, 5 }, 1);
    try index.append(identity, &.{ 7, 8, 9 });
    try restored.index.append(identity, &.{ 7, 8, 9 });
    try testing.expectEqualSlices(u8, try snapshot.encode(&index, gate, &bytes), try snapshot.encode(&restored.index, restored.gate, &again));
}

test "all truncations extra bytes bit corruption versions and identity mismatches fail closed" {
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3 });
    var bytes: [512]u8 = @splat(0);
    const encoded = try snapshot.encode(&index, try Gate.init(identity, 4), &bytes);
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    for (0..encoded.len) |len| try testing.expectError(error.InvalidPayload, snapshot.decode(failing.allocator(), identity, config(8, 2), bytes[0..len]));
    try testing.expectError(error.InvalidPayload, snapshot.decode(failing.allocator(), identity, config(8, 2), bytes[0 .. encoded.len + 1]));
    for (0..encoded.len) |offset| {
        bytes[offset] ^= 1;
        if (offset == 3) {
            try testing.expectError(error.UnsupportedVersion, snapshot.decode(failing.allocator(), identity, config(8, 2), encoded));
        } else {
            try testing.expectError(error.InvalidPayload, snapshot.decode(failing.allocator(), identity, config(8, 2), encoded));
        }
        bytes[offset] ^= 1;
    }
    var wrong = identity;
    wrong.tokenizer_sha[0] ^= 1;
    try testing.expectError(error.IdentityMismatch, snapshot.decode(failing.allocator(), wrong, config(8, 2), encoded));
    wrong = identity;
    wrong.workspace[0] ^= 1;
    try testing.expectError(error.IdentityMismatch, snapshot.decode(failing.allocator(), wrong, config(8, 2), encoded));
    try testing.expectError(error.ConfigurationMismatch, snapshot.decode(failing.allocator(), identity, config(8, 1), encoded));
    try testing.expect(!failing.has_induced_failure);
}

test "checksummed malformed spans gate state and forged dimensions refuse before allocation" {
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    try index.append(identity, &.{ 1, 2, 3 });
    var original: [512]u8 = undefined;
    const encoded = try snapshot.encode(&index, try Gate.init(identity, 4), &original);
    var bytes: [512]u8 = undefined;
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    for ([_]usize{ 92, 96, 100, 101, 102, 103, snapshot.header_len + 4, snapshot.header_len + 12 + 4 }) |offset| {
        @memcpy(bytes[0..encoded.len], encoded);
        bytes[offset] = 255;
        resign(bytes[0..encoded.len]);
        try testing.expectError(error.InvalidPayload, snapshot.decode(failing.allocator(), identity, config(8, 2), bytes[0..encoded.len]));
    }
    @memcpy(bytes[0..encoded.len], encoded);
    @memset(bytes[68..76], 255);
    resign(bytes[0..encoded.len]);
    try testing.expectError(error.ConfigurationMismatch, snapshot.decode(failing.allocator(), identity, config(8, 2), bytes[0..encoded.len]));
    @memcpy(bytes[0..encoded.len], encoded);
    @memset(bytes[84..92], 255);
    resign(bytes[0..encoded.len]);
    try testing.expectError(error.InvalidPayload, snapshot.decode(failing.allocator(), identity, config(8, 2), bytes[0..encoded.len]));
    try testing.expect(!failing.has_induced_failure);
}

test "empty and reset snapshots round trip deterministically and bounded output refuses" {
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    var gate = try Gate.init(identity, 4);
    var first: [512]u8 = undefined;
    const encoded = try snapshot.encode(&index, gate, &first);
    try testing.expectEqual(@as(usize, 136), encoded.len);
    var restored = try snapshot.decode(testing.allocator, identity, config(8, 2), encoded);
    defer restored.deinit();
    try testing.expectEqual(@as(usize, 0), restored.index.count());
    var out: [512]u8 = @splat(99);
    try testing.expectError(error.OutputTooSmall, snapshot.encode(&index, gate, out[0 .. encoded.len - 1]));
    try testing.expectEqual(@as(u8, 99), out[0]);
    try index.append(identity, &.{ 1, 2, 3 });
    var verified: [1]Token = undefined;
    _ = try gate.verify(&.{1}, &.{2}, &verified);
    index.reset(identity);
    gate.reset(identity);
    try testing.expectEqualSlices(u8, encoded, try snapshot.encode(&index, gate, &out));
}

const Reference = struct {
    tokens: [13]Token = undefined,
    spans: [13]u64 = undefined,
    len: usize = 0,
    span: u64 = 0,

    fn append(self: *Reference, tokens: []const Token) void {
        self.span += 1;
        for (tokens) |token| {
            if (self.len == self.tokens.len) {
                for (0..self.len - 1) |i| {
                    self.tokens[i] = self.tokens[i + 1];
                    self.spans[i] = self.spans[i + 1];
                }
                self.len -= 1;
            }
            self.tokens[self.len] = token;
            self.spans[self.len] = self.span;
            self.len += 1;
        }
    }

    fn compare(self: Reference, index: *const Index, context: []const Token, max: usize) !void {
        var wanted: [8]Token = undefined;
        var length: usize = 0;
        var matched: usize = 0;
        for (0..self.len) |end| {
            if (self.tokens[end] != context[context.len - 1]) continue;
            var n: usize = 0;
            while (n <= end and n < context.len and self.spans[end - n] == self.spans[end] and
                self.tokens[end - n] == context[context.len - n - 1]) : (n += 1)
            {}
            var continuation: usize = 0;
            for (end + 1..self.len) |pos| {
                if (self.spans[pos] != self.spans[end] or continuation == max) break;
                continuation += 1;
            }
            if (continuation == 0 or n < matched) continue;
            matched = n;
            length = continuation;
            @memcpy(wanted[0..length], self.tokens[end + 1 ..][0..length]);
        }
        var out: [8]Token = undefined;
        const result = try index.propose(context, max, &out);
        try testing.expectEqualSlices(Token, wanted[0..length], result.tokens);
        try testing.expectEqual(matched, result.matched);
    }
};

test "fixed seed eviction reference agrees across collisions spans and thousands of suffix queries" {
    for ([_]usize{ 1, 3, 13 }) |buckets| {
        var index = try Index.init(testing.allocator, identity, config(13, buckets));
        defer index.deinit();
        var reference: Reference = .{};
        var rng = std.Random.DefaultPrng.init(1729);
        const random = rng.random();
        for (0..300) |_| {
            var tokens: [20]Token = undefined;
            const len = random.uintLessThan(usize, tokens.len + 1);
            for (tokens[0..len]) |*token| token.* = random.uintLessThan(Token, 6);
            try index.append(identity, tokens[0..len]);
            reference.append(tokens[0..len]);
            for (0..10) |_| {
                var context: [8]Token = undefined;
                for (&context) |*token| token.* = random.uintLessThan(Token, 6);
                const tail = random.uintLessThan(usize, context.len) + 1;
                const max = random.uintLessThan(usize, 8) + 1;
                try reference.compare(&index, context[0..tail], max);
            }
        }
    }
}

test "every recent outcome pattern survives persistence with valid adaptive state" {
    var index = try Index.init(testing.allocator, identity, config(8, 2));
    defer index.deinit();
    var bytes: [256]u8 = undefined;
    var out: [8]Token = undefined;
    for (0..256) |pattern| {
        var gate = try Gate.init(identity, 8);
        for (0..8) |bit| {
            const target: Token = if (pattern & (@as(usize, 1) << @as(u3, @intCast(bit))) == 0) 99 else 1;
            _ = try gate.verify(&.{1}, &.{target}, &out);
            try testing.expect(gate.valid());
            const payload = try snapshot.encode(&index, gate, &bytes);
            var restored = try snapshot.decode(testing.allocator, identity, config(8, 2), payload);
            defer restored.deinit();
            try testing.expectEqual(gate.recent_outcomes, restored.gate.recent_outcomes);
            try testing.expectEqual(gate.cooldown, restored.gate.cooldown);
            try testing.expectEqual(gate.draft_limit, restored.gate.draft_limit);
        }
    }
}

test "overlapping verifier output cannot change equality decisions or copy uncovered tokens" {
    var gate = try Gate.init(identity, 4);
    var target: [5]Token = .{ 1, 2, 3, 9, 99 };
    const accepted = try gate.verify(&.{ 1, 2, 3, 4 }, target[0..4], target[1..5]);
    try testing.expectEqualSlices(Token, &.{ 1, 2, 3 }, accepted);
    try testing.expectEqualSlices(Token, &.{ 1, 1, 2, 3, 99 }, &target);
    gate.reset(identity);
    var proposed: [4]Token = .{ 1, 2, 3, 4 };
    const overlap = try gate.verify(proposed[0..3], &.{ 1, 2, 3 }, proposed[1..4]);
    try testing.expectEqualSlices(Token, &.{ 1, 2, 3 }, overlap);
    try testing.expectEqualSlices(Token, &.{ 1, 1, 2, 3 }, &proposed);
}

test "inconsistent rejection history and invalid paused proposal fail without advancing cooldown" {
    var gate = try Gate.init(identity, 8);
    gate.recent_count = 8;
    gate.recent_outcomes = 128;
    gate.rejection_streak = 1;
    gate.draft_limit = 2;
    try testing.expect(!gate.valid());
    gate.reset(identity);
    var index = try Index.init(testing.allocator, identity, config(1, 1));
    defer index.deinit();
    var out: [8]Token = undefined;
    for (0..3) |_| _ = try gate.verify(&.{1}, &.{2}, &out);
    try testing.expectEqual(@as(u8, 1), gate.cooldown);
    try testing.expectError(error.OutputTooSmall, gate.propose(&index, &.{1}, &.{}));
    try testing.expectEqual(@as(u8, 1), gate.cooldown);
    for (0..10) |_| try index.append(identity, &.{ 1, 2, 3 });
    try testing.expectEqual(@as(usize, 1), index.count());
    try testing.expectEqual(@as(usize, 0), (try index.propose(&.{3}, 8, &out)).tokens.len);
}
