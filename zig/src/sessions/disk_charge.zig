//! Split-rank eviction uses logical bytes; physical file sizes remain available for disk headroom reporting.

const disk = @import("disk.zig");
const format = @import("format.zig");

pub fn charge(src: *const disk.WriteSrc, world: u32, physical: u64) u64 {
    if (world <= 1) return physical;
    var bytes: u64 = @as(u64, src.ids.len) * 4 + src.measure;
    for (src.families) |f| {
        const pages: u64 = src.npages - src.first_page;
        bytes += pages * f.pageBytes(src.page) / (if (f.split) world else 1);
    }
    return bytes;
}

/// Logical bytes charged to a reconciled file on restart: matches the park that wrote it.
pub fn chargeHead(head: *const format.Head, physical: u64) !u64 {
    if (head.world <= 1) return if (head.charge > 0) head.charge else physical;
    if (head.charge == 0) return error.MissingLogicalCharge;
    return head.charge;
}
