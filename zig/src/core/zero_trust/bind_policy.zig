const std = @import("std");
const net = std.Io.net;

pub const Scope = enum { loopback, non_loopback };
pub const Verdict = enum { allow, refuse_keyless_network_bind };

/// Inputs are host-only targets; unresolved names and malformed literals conservatively require keys.
pub fn classify(target: []const u8) Scope {
    if (std.ascii.eqlIgnoreCase(target, "localhost")) return .loopback;
    if (net.Ip4Address.parse(target, 0)) |ip4| {
        return classifyAddress(.{ .ip4 = ip4 });
    } else |_| {}
    const host = if (target.len >= 2 and target[0] == '[' and target[target.len - 1] == ']')
        target[1 .. target.len - 1]
    else
        target;
    if (host.len > 45) return .non_loopback;
    if (net.Ip6Address.parse(host, 0)) |ip6| {
        return classifyAddress(.{ .ip6 = ip6 });
    } else |_| {}
    return .non_loopback;
}

/// Recheck every resolved socket address before binding; do not trust a hostname's DNS result.
pub fn classifyAddress(address: net.IpAddress) Scope {
    const local = switch (address) {
        .ip4 => |ip4| ip4.bytes[0] == 127,
        .ip6 => |ip6| std.mem.eql(u8, &ip6.bytes, &net.Ip6Address.loopback(0).bytes),
    };
    return if (local) .loopback else .non_loopback;
}

pub const Policy = struct {
    has_api_keys: bool = false,
    allow_keyless_network_bind: bool = false,

    pub fn check(self: Policy, target: []const u8) Verdict {
        return self.checkScope(classify(target));
    }

    pub fn checkAddress(self: Policy, address: net.IpAddress) Verdict {
        return self.checkScope(classifyAddress(address));
    }

    fn checkScope(self: Policy, scope: Scope) Verdict {
        if (scope == .loopback or self.has_api_keys or self.allow_keyless_network_bind) return .allow;
        return .refuse_keyless_network_bind;
    }
};
