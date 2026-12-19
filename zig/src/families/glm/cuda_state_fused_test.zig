//! GLM buffer sizing under TF_GLM_OVN_MLA_FUSEMERGE: the rule lives in cuda_state.zig's partialRows.
const std = @import("std");
const latent = @import("cuda_latent.zig");
const partialRows = @import("cuda_state.zig").partialRows;

test "GLM buffers: a fused launch reads no partials on 512-wide rows, and roped rows keep today's sizing" {
    const t = std.testing;
    const plain = partialRows(latent.latent_width, 300, 64, true, 64, 8256, 0);
    // 512-wide rows from fuse_rows on 32-head blocks fuse: the partials count only the launches that still read them
    const fused = partialRows(latent.latent_width, 300, 64, true, 64, 8256, 64);
    try t.expect(fused < plain);
    try t.expectEqual(plain, partialRows(latent.latent_width, 300, 64, true, 64, 8256, 1 << 20)); // nothing reaches fuse_rows: today's sizing
    // full GLM-5.3's roped rows never fuse: today's sizing however the knob is set
    try t.expectEqual(plain, partialRows(latent.roped_row, 300, 64, true, 64, 8256, 64));
    try t.expectEqual(plain, partialRows(latent.roped_row, 300, 64, true, 64, 8256, 0));
    try t.expectEqual(plain, partialRows(latent.latent_width, 300, 64, true, 64, 8256, 0)); // knob off
}
