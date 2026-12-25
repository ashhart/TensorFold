//! NemoChonk CUDA DSA indexer-cache write: each block reduction keeps its own shared partials.
const std = @import("std");

const kernel_path = "zig/kernels/cuda/nemochonk/nc_dsa.cu";

fn readKernel() ![]const u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, kernel_path, std.heap.page_allocator, .limited(1 << 20));
}

/// The kernel's source, from its definition to the next kernel definition.
fn kernelBody(src: []const u8) []const u8 {
    const start = std.mem.indexOf(u8, src, "nc_dsa_kv_ix_write(") orelse return "";
    const rest = src[start..];
    const end = std.mem.indexOfPos(u8, rest, 1, "nc_dsa_ix_scores(") orelse rest.len;
    return rest[0..end];
}

/// True when a per-warp shared partial `<name>[sg] =` is written by fewer than three distinct arrays.
fn hasSharedReductionWarHazard(src: []const u8) bool {
    var written: [8][]const u8 = undefined;
    var n_written: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        const eq = std.mem.indexOf(u8, line, "[sg] =") orelse continue;
        var start = eq;
        while (start > 0) : (start -= 1) {
            const c = line[start - 1];
            if (!std.ascii.isAlphanumeric(c) and c != '_') break;
        }
        const name = line[start..eq];
        if (name.len == 0) continue;
        var seen = false;
        for (written[0..n_written]) |prev| {
            if (std.mem.eql(u8, prev, name)) seen = true;
        }
        if (!seen and n_written < written.len) {
            written[n_written] = name;
            n_written += 1;
        }
        if (seen) return true;
    }
    return n_written < 3;
}

test "nemochonk cuda: nc_dsa_kv_ix_write uses disjoint shared arrays for sum, variance and amax" {
    const src = try readKernel();
    defer std.heap.page_allocator.free(src);
    const dsa = kernelBody(src);
    try std.testing.expect(dsa.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_sum[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_var[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part_max[4]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dsa, "part[sg]") == null);
    try std.testing.expect(!hasSharedReductionWarHazard(dsa));

    // Negative control: one shared array reused by the sum, variance and amax reductions is flagged.
    const buggy =
        \\if (lane == 0u) part[sg] = s;
        \\__syncthreads();
        \\if (lane == 0u) part[sg] = v;
        \\__syncthreads();
        \\if (lane == 0u) part[sg] = am;
    ;
    try std.testing.expect(hasSharedReductionWarHazard(buggy));

    // Negative control: splitting only the sum still leaves variance and amax sharing one array.
    const partial =
        \\if (lane == 0u) part_sum[sg] = s;
        \\if (lane == 0u) part[sg] = v;
        \\if (lane == 0u) part[sg] = am;
    ;
    try std.testing.expect(hasSharedReductionWarHazard(partial));
}
