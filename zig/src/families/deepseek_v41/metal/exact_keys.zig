//! Pipelines owned only by slots that explicitly select exact 256-byte BF16 index keys.
const mtl = @import("metal");
const sources = @import("kernel_sources").dsv41;

pub const Pipelines = struct {
    dec_bf16: mtl.Pipeline,
    dec_segs_bf16: mtl.Pipeline,
    copy_bf16: mtl.Pipeline,
    copy_bf16_segs: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const index = try mtl.Library.fromSource(device, sources.index_exact, mtl.CompileOptions.mlx());
        defer index.deinit();
        const dec = try mtl.Pipeline.init(device, index, "tf_dsv41_ix_scores_dec_bf16", false);
        errdefer dec.deinit();
        const segs = try mtl.Pipeline.init(device, index, "tf_dsv41_ix_scores_dec_segs_bf16", false);
        errdefer segs.deinit();
        const compress = try mtl.Library.fromSource(device, sources.compress_exact, mtl.CompileOptions.mlx());
        defer compress.deinit();
        const copy = try mtl.Pipeline.init(device, compress, "tf_dsv41_c_copy_bf16", false);
        errdefer copy.deinit();
        const copy_segs = try mtl.Pipeline.init(device, compress, "tf_dsv41_c_copy_bf16_segs", false);
        return .{ .dec_bf16 = dec, .dec_segs_bf16 = segs, .copy_bf16 = copy, .copy_bf16_segs = copy_segs };
    }

    pub fn deinit(p: *Pipelines) void {
        p.dec_bf16.deinit();
        p.dec_segs_bf16.deinit();
        p.copy_bf16.deinit();
        p.copy_bf16_segs.deinit();
    }
};
