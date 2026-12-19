//! Bit-exact SHA-256 zero-touch routing invariant verifier for MoE expert prefetching.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;

pub const GuardError = error{
    RoutingMutated,
};

pub const RoutingSnapshot = struct {
    token_order: []const u32,
    router_logits: []const f32,
    topk_experts: []const u16,
    topk_weights: []const f32,
};

pub const RoutingGuard = struct {
    digest: Digest,
    token_count: usize,
    logit_count: usize,
    topk_count: usize,
    weight_count: usize,

    /// Seals exact bit patterns of token order, router logits, top-k experts, and weights.
    pub fn seal(snapshot: RoutingSnapshot) RoutingGuard {
        return .{
            .digest = computeDigest(snapshot),
            .token_count = snapshot.token_order.len,
            .logit_count = snapshot.router_logits.len,
            .topk_count = snapshot.topk_experts.len,
            .weight_count = snapshot.topk_weights.len,
        };
    }

    /// Verifies zero-bit mutation across token order, logits, top-k experts, and weights.
    pub fn verifyZeroTouch(self: RoutingGuard, snapshot: RoutingSnapshot) GuardError!void {
        if (self.token_count != snapshot.token_order.len or
            self.logit_count != snapshot.router_logits.len or
            self.topk_count != snapshot.topk_experts.len or
            self.weight_count != snapshot.topk_weights.len)
        {
            return error.RoutingMutated;
        }
        const current = computeDigest(snapshot);
        if (!std.mem.eql(u8, &self.digest, &current)) {
            return error.RoutingMutated;
        }
    }
};

fn updateU64Le(hasher: *Sha256, value: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    hasher.update(&buf);
}

fn updateU32Le(hasher: *Sha256, value: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, value, .little);
    hasher.update(&buf);
}

fn updateU16Le(hasher: *Sha256, value: u16) void {
    var buf: [2]u8 = undefined;
    std.mem.writeInt(u16, &buf, value, .little);
    hasher.update(&buf);
}

fn computeDigest(snapshot: RoutingSnapshot) Digest {
    var hasher = Sha256.init(.{});
    hasher.update("tf.moe.routing_guard.v1");

    updateU64Le(&hasher, @intCast(snapshot.token_order.len));
    for (snapshot.token_order) |tok| {
        updateU32Le(&hasher, tok);
    }

    updateU64Le(&hasher, @intCast(snapshot.router_logits.len));
    for (snapshot.router_logits) |logit| {
        updateU32Le(&hasher, @bitCast(logit));
    }

    updateU64Le(&hasher, @intCast(snapshot.topk_experts.len));
    for (snapshot.topk_experts) |expert_id| {
        updateU16Le(&hasher, expert_id);
    }

    updateU64Le(&hasher, @intCast(snapshot.topk_weights.len));
    for (snapshot.topk_weights) |weight| {
        updateU32Le(&hasher, @bitCast(weight));
    }

    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}
