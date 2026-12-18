//! Inkling 2 Mini's CUDA image tower plan: scratch for an admitted budget, and each step's bounds and launches.
const std = @import("std");
const config = @import("config.zig");
const image = @import("image.zig");
const vc = @import("cuda_vision_contract.zig");

/// The alignment every buffer starts at: a CUDA allocation's base alignment.
pub const align_bytes: u64 = 256;
const width: u64 = vc.tower.width;
const mlp: u64 = vc.tower.width * vc.tower.mlp_ratio;
/// A token's four patch rows side by side: the projector's input row (merge order, after the class row).
pub const merged: u64 = vc.patches_per_token * width;

pub const Error = error{ Inkling2VisionScratch, Inkling2VisionLaunch } || vc.Error;

/// Threads a block in every tower kernel: vit.cu's NT, vision.cu's kThreads, vision_kernel<64, 8>'s eight warps.
const threads: u64 = 256;
/// Query rows a vision_kernel<64, 8> block covers (16 a warp), and its key tile (prefill_attention.cuh's BN).
const attn_rows: u64 = 128;
const attn_keys: u64 = 64;
/// CUDA's grid limits (x also fits Dim3's c_uint), and the most a kernel's `int` index expression may reach.
pub const max_grid_x: u64 = std.math.maxInt(i32);
pub const max_grid_y: u64 = std.math.maxInt(u16);
pub const max_index: u64 = std.math.maxInt(i32);

/// The tower's own kernels; cuBLASLt's GEMMs take u64 shapes and stand outside this list.
pub const Kernel = enum { embed, layer_norm, bias, bias_act, rope, attention, pointwise, pointwise_gamma };

/// One launch: its grid, and the largest value of its kernel's `int` index expressions (0 when it forms none).
pub const Launch = struct { kernel: Kernel, x: u64, y: u64 = 1, index: u64 };

/// Whether a launch fits CUDA's grid and every 32-bit index its kernel forms.
pub fn launchable(l: Launch) bool {
    return l.x >= 1 and l.x <= max_grid_x and l.y >= 1 and l.y <= max_grid_y and l.index <= max_index;
}

fn blocks(n: u64, by: u64) u64 {
    return (n + by - 1) / by;
}

/// tf_vit_bias or tf_vit_bias_act over rows x n: a block a row and 256 columns, `c` and `N` as int.
fn columns(k: Kernel, rows: u64, n: u64) Launch {
    const y = blocks(n, threads);
    return .{ .kernel = k, .x = rows, .y = y, .index = @max(n, y * threads - 1) };
}

/// tf_vit_pointwise(_gamma) over `count` elements, 256 a block: int64 offsets, only `width` is int.
fn flat(k: Kernel, count: u64, w: u64) Launch {
    return .{ .kernel = k, .x = blocks(count, threads), .index = w };
}

/// The tower's scratch buffers, as vision.Tower.load allocates them, then the rows the decoder splices.
pub const Buf = enum { px, x, xn, att, y, qkv, mid, acc, taps, wts, cs, sn, p1, out };
const n_bufs = std.meta.fieldNames(Buf).len;

/// Which rows a buffer has: native patches (P), the sequence with its class row (P + 1), or decoder tokens (T).
const Rows = enum { patches, seq, tokens };

/// A buffer's rows and the bytes of one row, for a projection `proj` wide and a decoder `hidden` wide.
fn shape(b: Buf, proj: u64, hidden: u64) struct { Rows, u64 } {
    return switch (b) {
        .px => .{ .patches, image.patch_width * 2 }, // bf16 [P][row][column][channel]
        .x, .xn, .att, .y => .{ .seq, width * 2 }, // bf16 [R][width]
        .qkv => .{ .seq, 3 * width * 2 }, // bf16 [R][q | k | v]
        .mid => .{ .seq, mlp * 2 }, // bf16 [R][mlp]
        .acc => .{ .seq, mlp * 4 }, // f32 [R][mlp]: a Linear's sums when cuBLASLt cannot fuse its bias
        .taps, .wts => .{ .patches, 4 * 4 }, // u32 or f32 [P][4]: the position table's bilinear taps
        .cs, .sn => .{ .seq, image.pairs * 4 }, // f32 [R][32]: rotary cos and sin
        .p1 => .{ .tokens, proj * 2 }, // bf16 [T][proj]
        .out => .{ .tokens, hidden * 2 }, // bf16 [T][hidden]: what replaces the placeholders' rows
    };
}

/// One buffer's place: its first byte from the arena's start and its bytes.
pub const Region = struct { offset: u64, bytes: u64 };

/// The scratch of one tower for an admitted plan: each buffer at a 256-byte boundary, in Buf order.
pub const Arena = struct {
    regions: [n_bufs]Region,
    tokens: u32, // T: the budget's decoder tokens
    patches: u64, // P = 4 T
    seq: u64, // R = P + 1: the class row then the patches
    proj: u32,
    hidden: u32,
    bytes: u64, // the arena's end, aligned

    pub fn init(plan: vc.Plan, v: config.Vision) Error!Arena {
        try vc.layout(v, plan.text_hidden);
        if (plan.image_tokens == 0) return error.Inkling2VisionTokens;
        if (plan.image_tokens > vc.max_image_tokens) return error.Inkling2VisionTooLarge;
        var a: Arena = .{ .regions = undefined, .tokens = plan.image_tokens, .patches = 0, .seq = 0, .proj = v.proj_hidden, .hidden = v.text_hidden, .bytes = 0 };
        a.patches = @as(u64, plan.image_tokens) * vc.patches_per_token;
        a.seq = a.patches + 1;
        if (a.patches != plan.patch_rows) return error.Inkling2VisionTooLarge;
        var end: u64 = 0;
        for (std.enums.values(Buf)) |b| {
            const rows, const row = shape(b, a.proj, a.hidden);
            const n = std.math.mul(u64, a.count(rows), row) catch return error.Inkling2VisionTooLarge;
            a.regions[@backingInt(b)] = .{ .offset = end, .bytes = n };
            const next = std.math.add(u64, end, n) catch return error.Inkling2VisionTooLarge;
            end = std.math.add(u64, next, align_bytes - 1) catch return error.Inkling2VisionTooLarge;
            end -= end % align_bytes;
        }
        a.bytes = end;
        return a;
    }

    fn count(a: *const Arena, rows: Rows) u64 {
        return switch (rows) {
            .patches => a.patches,
            .seq => a.seq,
            .tokens => a.tokens,
        };
    }

    pub fn at(a: *const Arena, b: Buf) Region {
        return a.regions[@backingInt(b)];
    }

    /// The bytes of token `token`'s projector row in `x`: its four patch rows, after the class row.
    pub fn projectorRow(a: *const Arena, token: u32) Error!Region {
        if (token >= a.tokens) return error.Inkling2VisionTooLarge;
        return .{ .offset = (1 + @as(u64, token) * vc.patches_per_token) * width * 2, .bytes = merged * 2 };
    }
};

/// Bytes a step touches in one buffer: `rows` rows of `row` bytes from byte `at` of the buffer.
pub const Access = struct { buf: Buf, at: u64 = 0, rows: u64, row: u64 };

/// One kernel or GEMM of an encode: its launches (a GEMM's epilogue, fused or not), what it reads and writes.
pub const Step = struct { what: []const u8, launches: [2]?Launch = @splat(null), reads: [3]?Access = @splat(null), writes: [2]?Access = @splat(null) };

/// The most steps `steps` lists: three for the input, ten for one layer, three for the projector.
pub const max_steps = 16;

/// The steps vision.Tower.encode runs for a picture of `tokens` decoder tokens (one layer stands for all 23).
pub fn steps(a: *const Arena, tokens: u32, out: *[max_steps]Step) Error![]const Step {
    if (tokens == 0) return error.Inkling2VisionTokens;
    if (tokens > a.tokens) return error.Inkling2VisionTooLarge;
    const T: u64 = tokens;
    const P = T * vc.patches_per_token;
    const R = P + 1;
    const W = width * 2;
    const ln: Launch = .{ .kernel = .layer_norm, .x = R, .index = width };
    const ls = flat(.pointwise_gamma, R * width, width);
    const nb = blocks(R, attn_rows);
    const attn: Launch = .{ .kernel = .attention, .x = nb, .y = vc.tower.heads, .index = @max(nb * attn_rows - 1, R + attn_keys - 1) };
    const one = struct {
        fn f(l: Launch) [2]?Launch {
            return .{ l, null };
        }
    }.f;
    const seq = struct {
        fn f(b: Buf, rows: u64, row: u64) Access {
            return .{ .buf = b, .rows = rows, .row = row };
        }
    }.f;
    const list = [_]Step{
        .{ .what = "patch embedding", .reads = .{ seq(.px, P, image.patch_width * 2), null, null }, .writes = .{ seq(.y, P, W), null } },
        .{ .what = "embed", .launches = one(.{ .kernel = .embed, .x = R, .index = 4 * P - 1 }), .reads = .{ seq(.y, P, W), seq(.taps, P, 16), seq(.wts, P, 16) }, .writes = .{ seq(.xn, R, W), null } },
        .{ .what = "ln_pre", .launches = one(ln), .reads = .{ seq(.xn, R, W), null, null }, .writes = .{ seq(.x, R, W), null } },
        .{ .what = "ln_1", .launches = one(ln), .reads = .{ seq(.x, R, W), null, null }, .writes = .{ seq(.xn, R, W), null } },
        .{ .what = "qkv", .launches = one(columns(.bias, R, 3 * width)), .reads = .{ seq(.xn, R, W), null, null }, .writes = .{ seq(.qkv, R, 3 * W), seq(.acc, R, 3 * width * 4) } },
        .{ .what = "rope", .launches = one(.{ .kernel = .rope, .x = R, .index = R * image.pairs - 1 }), .reads = .{ seq(.qkv, R, 3 * W), seq(.cs, R, image.pairs * 4), seq(.sn, R, image.pairs * 4) }, .writes = .{ seq(.qkv, R, 3 * W), null } },
        .{ .what = "attention", .launches = one(attn), .reads = .{ seq(.qkv, R, 3 * W), null, null }, .writes = .{ seq(.att, R, W), null } },
        .{ .what = "out_proj", .launches = one(columns(.bias, R, width)), .reads = .{ seq(.att, R, W), null, null }, .writes = .{ seq(.y, R, W), seq(.acc, R, width * 4) } },
        .{ .what = "ls_1", .launches = one(ls), .reads = .{ seq(.y, R, W), seq(.x, R, W), null }, .writes = .{ seq(.x, R, W), null } },
        .{ .what = "ln_2", .launches = one(ln), .reads = .{ seq(.x, R, W), null, null }, .writes = .{ seq(.xn, R, W), null } },
        .{ .what = "fc1", .launches = .{ flat(.pointwise, R * mlp, 0), columns(.bias_act, R, mlp) }, .reads = .{ seq(.xn, R, W), null, null }, .writes = .{ seq(.mid, R, mlp * 2), seq(.acc, R, mlp * 4) } },
        .{ .what = "fc2", .launches = one(columns(.bias, R, width)), .reads = .{ seq(.mid, R, mlp * 2), null, null }, .writes = .{ seq(.y, R, W), seq(.acc, R, width * 4) } },
        .{ .what = "ls_2", .launches = one(ls), .reads = .{ seq(.y, R, W), seq(.x, R, W), null }, .writes = .{ seq(.x, R, W), null } },
        .{ .what = "proj_in", .reads = .{ .{ .buf = .x, .at = W, .rows = T, .row = merged * 2 }, null, null }, .writes = .{ seq(.p1, T, @as(u64, a.proj) * 2), null } },
        .{ .what = "gelu", .launches = one(flat(.pointwise, T * a.proj, 0)), .reads = .{ seq(.p1, T, @as(u64, a.proj) * 2), null, null }, .writes = .{ seq(.p1, T, @as(u64, a.proj) * 2), null } },
        .{ .what = "proj_out", .reads = .{ seq(.p1, T, @as(u64, a.proj) * 2), null, null }, .writes = .{ seq(.out, T, @as(u64, a.hidden) * 2), null } },
    };
    out.* = list;
    return out[0..list.len];
}

/// Every launch of every step fits CUDA's grid and its kernel's int indices, and every access lies in its buffer.
pub fn check(a: *const Arena, list: []const Step) Error!void {
    for (list) |s| {
        for (s.launches) |l| if (l != null and !launchable(l.?)) return error.Inkling2VisionLaunch;
        for (s.reads ++ s.writes) |maybe| {
            const x = maybe orelse continue;
            const n = std.math.mul(u64, x.rows, x.row) catch return error.Inkling2VisionScratch;
            const end = std.math.add(u64, x.at, n) catch return error.Inkling2VisionScratch;
            if (x.rows == 0 or end > a.at(x.buf).bytes) return error.Inkling2VisionScratch;
        }
    }
}

/// The words for this module's own refusal; the contract's words otherwise.
pub fn problem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2VisionScratch => "an Inkling 2 CUDA image tower step reaches past its scratch buffer",
        error.Inkling2VisionLaunch => "an Inkling 2 CUDA image tower launch exceeds CUDA's grid or its kernel's 32-bit indices",
        else => vc.problem(err),
    };
}
