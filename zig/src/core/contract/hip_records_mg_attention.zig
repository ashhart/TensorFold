//! Gate 5's records of Muse Glimmer's lossless BF16 gfx12 attention (muse_glimmer/attention.hip).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

/// A launch of the mg_attention image; `usage` is its RECORD line from hip-kernel-contract-limits, pasted.
fn launch(comptime symbol: []const u8, threads: u32, usage: [limits.rdna.len]limits.HipUsage) Record {
    return .{ .launch = .{ .name = "mg_attention " ++ symbol, .symbol = symbol, .image = "mg_attention", .threads = threads, .dynamic = 0 }, .usage = usage };
}

/// A gfx12-only launch: its body is empty elsewhere, so only gfx1201's usage is checked.
fn gfx12(comptime symbol: []const u8, threads: u32, usage: [limits.rdna.len]limits.HipUsage) Record {
    var r = launch(symbol, threads, usage);
    for (r.usage[0 .. limits.rdna.len - 1]) |*u| u.served = false;
    return r;
}

pub const records = [_]Record{
    gfx12("tf_mg_attn_prefill_bf16", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 225, .sgprs = 39, .lds = 65536, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_bf16", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 170, .sgprs = 32, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_max_bf16", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 82, .sgprs = 30, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_bf16", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 192, .sgprs = 39, .lds = 16384, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_bf16_8w", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 200, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_max_bf16", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 94, .sgprs = 28, .lds = 16384, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_max_bf16_8w", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 102, .sgprs = 28, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_prefix_max", 32, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 4, .sgprs = 16, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
    }),
    launch("tf_mg_attn_merge", 512, .{
        .{ .vgprs = 14, .sgprs = 26, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 14, .sgprs = 26, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 11, .sgprs = 27, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 25, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
    }),
    launch("tf_mg_attn_merge128", 32, .{
        .{ .vgprs = 29, .sgprs = 28, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 29, .sgprs = 28, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 29, .sgprs = 29, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        .{ .vgprs = 29, .sgprs = 27, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
    }),
    launch("tf_mg_kv_write_bf16", 256, .{
        .{ .vgprs = 16, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 18, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 16, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 16, .sgprs = 21, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_bf16_qk", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 170, .sgprs = 43, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_decode_max_bf16_qk", 128, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 122, .sgprs = 30, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_bf16_qk", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 192, .sgprs = 46, .lds = 16384, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_bf16_8w_qk", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 200, .sgprs = 46, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_max_bf16_qk", 512, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 512, .wave = 32 },
        .{ .vgprs = 124, .sgprs = 43, .lds = 16384, .private = 0, .bound = 512, .wave = 32 },
    }),
    gfx12("tf_mg_attn_verify_max_bf16_8w_qk", 256, .{
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 0, .sgprs = 0, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 124, .sgprs = 43, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
    }),
};
