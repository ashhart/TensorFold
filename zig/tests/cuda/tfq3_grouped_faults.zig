//! Planted faults for the TFQ3 grouped MoE and fused SwiGLU host contract: each is one exact edit of the CUDA source.

/// `find` is replaced at its first occurrence after `within`, which must itself occur exactly once.
pub const Fault = struct { name: []const u8, find: []const u8, put: []const u8, within: []const u8 = "" };

/// Variant 0 is the shipped source; variant i + 1 applies `list[i]` to it.
pub const list = [_]Fault{
    .{
        .name = "mma A fragment rows",
        .find = "const __half* a1p = a0p + 8u * 136u;",
        .put = "const __half* a1p = a0p + 7u * 136u;",
    },
    .{
        .name = "mma B fragment columns",
        .find = "const __half* b1p = b0p + 8u * 24u;",
        .put = "const __half* b1p = b0p;",
    },
    .{
        .name = "fwht butterfly sign",
        .find = "v.x = lo ? (v.x + ox) : (ox - v.x);",
        .put = "v.x = lo ? (v.x + ox) : (v.x - ox);",
    },
    .{
        .name = "glu drops its bf16 rounding",
        .find = "    sg = __bfloat162float(__float2bfloat16(sg));\n",
        .put = "",
        .within = "__device__ __forceinline__ float tfq3_opt_glu(",
    },
    .{
        .name = "grouped member row",
        .find = "if (tid < nb) sm_rows[tid] = static_cast<uint32_t>(members[first + tid]) / pick_stride;",
        .put = "if (tid < nb) sm_rows[tid] = static_cast<uint32_t>(members[first + tid]) % pick_stride;",
    },
    .{
        .name = "grouped item clamp",
        .find = "    if (nb > 64u) nb = 64u;",
        .put = "    if (nb > 63u) nb = 63u;",
        .within = "__device__ void tfq3_moe_grouped_gateup_impl(",
    },
    .{
        .name = "gate+up output sign",
        .find = "lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);",
        .put = "lim, act_mode) * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);",
    },
    .{
        .name = "act_rot truncates",
        .find = "dst[lane + 64u] = __float2half(z.z);",
        .put = "dst[lane + 64u] = __float2half_rz(z.z);",
    },
    .{ .name = "down routing weight", .find = "float rw = wts[pair];", .put = "float rw = wts[first + m];" },
    .{
        .name = "down slot stride",
        .find = "uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;",
        .put = "uint64_t base = (static_cast<uint64_t>(row) * pick_stride + s) * dims + r0;",
    },
    .{
        .name = "bf16 store truncates",
        .find = "reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(v);",
        .put = "reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rz(v);",
    },
    .{
        .name = "dense up sign rows",
        .find = "uint32_t sru = tfq3_sr0(r0 + row_off_u, sr_split_u);",
        .put = "uint32_t sru = tfq3_sr0(r0 + row_off_g, sr_split_g);",
    },
    .{
        .name = "dense tile rows",
        .find = "uint32_t nb = min(64u, rows - m0), n_bc = k >> 7;",
        .put = "uint32_t nb = min(32u, rows - m0), n_bc = k >> 7;",
        .within = "__device__ void tfq3_wmma_prefill64_swiglu_impl(",
    },
};

pub const variants = list.len + 1;
