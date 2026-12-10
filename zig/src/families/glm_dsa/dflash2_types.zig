//! Constants, kernel argument structs, pipelines, layers, and KV slot state for GLM-5.3 DFlash2.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const gpu = @import("gpu.zig");

pub const tap_count: u32 = 6;
pub const tap_ids = [tap_count]u32{ 5, 19, 33, 47, 61, 75 };
pub const num_layers: usize = 6;
pub const max_block: u32 = 8;
pub const max_drafts: u32 = max_block - 1;
pub const window_cap: u32 = 2048;
pub const conv_group: u32 = 16;
pub const mask_token_id: u32 = 154856;
pub const sel_rank: u32 = 256;
pub const sel_topk: u32 = 16;
pub const heads: u32 = 64;
pub const kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const hidden: u32 = 6144;
pub const inter: u32 = 12288;
pub const rope_theta: f32 = 1_000_000.0;
pub const rms_eps: f32 = 1e-5;
pub const max_absorb_chunk: u32 = 64;

pub const Df2TapArgs = extern struct { rows: u32, hidden: u32, tap_idx: u32, tap_count: u32 };
pub const Df2NormArgs = extern struct { rows: u32, width: u32, eps: f32, pad: u32 = 0 };
pub const Df2ConvArgs = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, has_res: u32 };
pub const Df2KvArgs = extern struct { rows: u32, kv_heads: u32, dim: u32, ring: u32, pos0: u64, eps: f32, theta: f32 };
pub const Df2QkvArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, dim: u32, pos0: u64, eps: f32, theta: f32 };
pub const Df2AttnArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    block: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    ctx_begin: u64,
    ctx_end: u64,
    pos0: u64,
    scale: f32,
    pad: u32 = 0,
};
pub const Df2Top16Args = extern struct { rows: u32, vocab: u32, pad0: u32 = 0, pad1: u32 = 0 };

pub fn tapSlot(layer_idx: usize) ?u32 {
    inline for (tap_ids, 0..) |id, i| {
        if (layer_idx == id) return @intCast(i);
    }
    return null;
}

pub const Pipes = struct {
    tap_capture: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    conv2: mtl.Pipeline,
    kv_append: mtl.Pipeline,
    qkv_prep: mtl.Pipeline,
    attend: mtl.Pipeline,
    attend_merge: mtl.Pipeline,
    top16: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.glm_dsa_dflash2_m5, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{
            .tap_capture = try mtl.Pipeline.init(device, lib, "glm_df2_tap_capture", false),
            .rms_norm = try mtl.Pipeline.init(device, lib, "glm_df2_rms_norm", false),
            .conv2 = try mtl.Pipeline.init(device, lib, "glm_df2_conv2", false),
            .kv_append = try mtl.Pipeline.init(device, lib, "glm_df2_kv_append", false),
            .qkv_prep = try mtl.Pipeline.init(device, lib, "glm_df2_qkv_prep", false),
            .attend = try mtl.Pipeline.init(device, lib, "glm_df2_attend", false),
            .attend_merge = try mtl.Pipeline.init(device, lib, "glm_df2_attend_merge", false),
            .top16 = try mtl.Pipeline.init(device, lib, "glm_df2_top16", false),
        };
    }

    pub fn deinit(p: *Pipes) void {
        inline for (.{ p.tap_capture, p.rms_norm, p.conv2, p.kv_append, p.qkv_prep, p.attend, p.attend_merge, p.top16 }) |q| q.deinit();
    }
};

pub const Layer = struct {
    k: gpu.Packed,
    // 0=q, 1=k, 2=v, 3=o, 4=attn_conv_proj, 5=mlp_conv_proj, 6=gate, 7=up, 8=down
    groups: [9]gpu.Groups,
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    attn_conv_base: u64,
    mlp_conv_base: u64,

    pub const q_g = 0;
    pub const k_g = 1;
    pub const v_g = 2;
    pub const o_g = 3;
    pub const acp_g = 4;
    pub const mcp_g = 5;
    pub const gate_g = 6;
    pub const up_g = 7;
    pub const down_g = 8;

    pub fn deinit(l: *Layer, gpa: std.mem.Allocator) void {
        l.k.deinit(gpa);
    }
};

/// Per-stream DFlash2 KV rings: 48 MiB/slot (6x2x2048x8x128x2 B), capped by streams <= 16, tracked in Drafter.bytes.
pub const SlotState = struct {
    k_rings: [num_layers]mtl.Buffer,
    v_rings: [num_layers]mtl.Buffer,
    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,

    pub fn init(device: mtl.Device) !SlotState {
        const ring_bytes: usize = @as(usize, window_cap) * kv_heads * head_dim * 2;
        var st: SlotState = undefined;
        st.ctx_begin = 0;
        st.ctx_end = 0;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            st.k_rings[i].deinit();
            st.v_rings[i].deinit();
        };
        for (0..num_layers) |i| {
            st.k_rings[i] = try device.buffer(ring_bytes, mtl.ResourceOptions.private);
            errdefer st.k_rings[i].deinit();
            st.v_rings[i] = try device.buffer(ring_bytes, mtl.ResourceOptions.private);
            made += 1;
        }
        return st;
    }

    pub fn deinit(st: *SlotState) void {
        for (0..num_layers) |i| {
            st.k_rings[i].deinit();
            st.v_rings[i].deinit();
        }
    }

    pub fn reset(st: *SlotState) void {
        st.ctx_begin = 0;
        st.ctx_end = 0;
    }
};

test "tapSlot maps the 6 DFlash2 target residual tap layers" {
    for (tap_ids, 0..) |layer_idx, expected| {
        try std.testing.expectEqual(@as(?u32, @intCast(expected)), tapSlot(layer_idx));
    }
    try std.testing.expectEqual(@as(?u32, null), tapSlot(0));
    try std.testing.expectEqual(@as(?u32, null), tapSlot(77));
}
