//! Opt-in host contracts; callers own sockets, clocks, authentication configuration and session entropy.
pub const body_rate = @import("body_rate.zig");
pub const bind_policy = @import("bind_policy.zig");
pub const rendezvous_hmac = @import("rendezvous_hmac.zig");

test {
    _ = @import("zero_trust_test.zig");
}
