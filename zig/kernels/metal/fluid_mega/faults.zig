//! Planted faults for the megakernel's host test: each is one exact edit of the shader that a byte must give away.
pub const Fault = struct { name: []const u8, find: []const u8, put: []const u8 };

/// Version 0 is the shader as written; version i + 1 is the shader with `list[i]` applied.
pub const list = [_]Fault{
    .{
        .name = "the lanes add in another order",
        .find = "for (ushort hop = 1u; hop < 32u; hop <<= 1u)",
        .put = "for (ushort hop = 16u; hop > 0u; hop >>= 1u)",
    },
    .{
        .name = "a tile shares its first row's norm",
        .find = "fm_scaled(now[r][e], now_inverse[r], gain[e])",
        .put = "fm_scaled(now[r][e], now_inverse[0], gain[e])",
    },
    .{
        .name = "the token shift reuses this row's norm",
        .find = "fm_scaled(past[r][e], past_inverse[r], gain[e])",
        .put = "fm_scaled(past[r][e], now_inverse[r], gain[e])",
    },
    .{
        .name = "the norm skips its first bf16 store",
        .find = "float(gain) * float(bfloat(float(x) * inverse))",
        .put = "float(gain) * (float(x) * inverse)",
    },
    .{
        .name = "a route reads the first expert",
        .find = "ulong(expert) * a.n + col",
        .put = "ulong(expert * 0u) * a.n + col",
    },
    .{
        .name = "the gate skips its bf16 store",
        .find = "const float g = fm_round(gate_sum)",
        .put = "const float g = gate_sum",
    },
    .{
        .name = "a mixture skips its bf16 store",
        .find = "FM_MIXTURE ? fm_round(out[r][c]) : out[r][c]",
        .put = "out[r][c]",
    },
    .{
        .name = "a partial tile stores its spare rows",
        .find = "if (r >= fc_rows || row + r >= a.rows) continue;",
        .put = "if (r >= fc_rows) continue;",
    },
    .{
        .name = "a NaN gate or up is dropped",
        .find = "  if (fm_nan(g) || fm_nan(u)) return as_type<float>(0x7FC00000u);\n",
        .put = "",
    },
    .{
        .name = "a closed gate meets an infinity",
        .find = "if (s == 0.0f || u == 0.0f) return",
        .put = "if (fm_nan(s)) return",
    },
    .{
        .name = "a bf16 store flushes subnormals to zero",
        .find = "  if (fm_nan(v)) return as_type<float>(0x7FC00000u);\n",
        .put = "  if (fm_nan(v)) return as_type<float>(0x7FC00000u);\n" ++
            "  if ((u & 0x7FFFFFFFu) < 0x00800000u) return as_type<float>(u & 0x80000000u);\n",
    },
};

pub const versions = list.len + 1;
