//! A tree's pins as forks of the paged prompt store: what a fill sends, and the names its branches start under.
const std = @import("std");
const radix = @import("../prompt_radix.zig");
const contract = @import("../kv_fork/contract.zig");
const forks = @import("../kv_fork/forks.zig");
const Pin = @import("tree.zig").Pin;

/// One tree's forks in one store: used on the engine's thread, as the store is.
pub const Pins = struct {
    store: *radix.Store,
    /// Whose forks these are; a request under another key finds none of them.
    owner: forks.Owner = null,
    /// Random bytes of the caller's, so that no other client can work out a fork's name.
    nonce: [32]u8,
    ttl_ns: i96 = contract.default_ttl_s * std.time.ns_per_s,

    /// The name of `pin`'s fork: a new one for each fill of each node.
    pub fn name(p: *const Pins, pin: Pin) contract.Id {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("tensorfold rollout pin v1\n");
        h.update(&p.nonce);
        for ([_]u32{ pin.node, pin.fill }) |v| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            h.update(&b);
        }
        const digest = h.finalResult();
        return digest[0..@sizeOf(contract.Id)].*;
    }

    /// The `history_len` of a fill of `tokens` tokens: its pass then keeps the deepest state `open` can take.
    pub fn history(p: *const Pins, tokens: u32) u32 {
        return tokens -| p.store.past();
    }

    /// Opens `pin`'s fork once its fill has prefilled `q`, the node's whole text: the tokens it saves each branch.
    pub fn open(p: *const Pins, pin: Pin, q: radix.Query, now: i96) forks.Error!u32 {
        var o: forks.Open = .{ .id = p.name(pin), .q = q, .base = q.prompt_len, .ttl_ns = p.ttl_ns };
        o.owner = p.owner;
        return (try forks.open(p.store, o, now)).at;
    }

    /// The request of a branch, or of a fill below `pin`, holds its fork from here to `forks.detach`.
    pub fn attach(p: *const Pins, pin: Pin, q: radix.Query, now: i96) forks.Error!*forks.Fork {
        return forks.attach(p.store, p.name(pin), p.owner, q, now);
    }

    /// Closes `pin`'s fork; requests that hold it keep its pages until they end.
    pub fn close(p: *const Pins, pin: Pin, now: i96) void {
        _ = forks.close(p.store, p.name(pin), p.owner, now) catch 0; // its time to live ran out first
    }

    /// Whether the fork is gone, so that another fill cures `e`; any other refusal would come back each time.
    pub fn gone(e: forks.Error) bool {
        return e == error.ForkNotFound or e == error.ForkLost;
    }
};
