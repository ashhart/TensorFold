//! Planted faults for the coupled-verify host contract: each is one exact edit of the Metal source it must catch.
pub const Fault = struct { name: []const u8, find: []const u8, put: []const u8 };

/// Variant 0 is the shipped source; variant i + 1 applies `list[i]` to it.
pub const list = [_]Fault{
    .{
        .name = "penalty truncates",
        .find = "  *slot = bfloat(x);",
        .put = "  *slot = as_type<bfloat>(ushort(as_type<uint>(x) >> 16));",
    },
    .{
        .name = "penalty order",
        .find = "x = x - (p.presence + p.frequency * float(p.count));",
        .put = "x = (x - p.presence) - p.frequency * float(p.count);",
    },
    .{ .name = "penalty rewrites non-finite", .find = "  if (!isfinite(x)) return;\n", .put = "" },
    .{
        .name = "group sum order",
        .find = "for (uint g = 0u; g < Q4_NSG; ++g) z += s.fsh[g];",
        .put = "for (uint g = Q4_NSG; g-- > 0u;) z += s.fsh[g];",
    },
    .{
        .name = "cutoff tie excluded",
        .find = "} else if (k == top.key && i <= top.idcut) {",
        .put = "} else if (k == top.key && i < top.idcut) {",
    },
    .{
        .name = "mask boundary",
        .find = "return k > m.key || (k == m.key && i <= m.id);",
        .put = "return k > m.key || (k == m.key && i < m.id);",
    },
    .{
        .name = "committed count",
        .find = "res.committed_count = accepted + 1u;",
        .put = "res.committed_count = accepted;",
    },
};

pub const variants = list.len + 1;
