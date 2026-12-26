//! CPU inspection only. The shard mode checks framing and metadata, not payload integrity.
const std = @import("std");
const utq = @import("utq_format");
const usage = "zig build utq-inspect -- shard FILE | dir DIRECTORY\n";

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const out = &stdout.interface;
    if (args.len == 2 and std.mem.eql(u8, args[1], "--help")) {
        try out.writeAll(usage);
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "shard")) {
        var shard = try utq.shard.validateFile(init.gpa, init.io, args[2], .{});
        defer shard.deinit();
        if (shard.trellis_tensors.count() == 0) return error.MissingTrellisTensor;
        try out.print("utq.v1 header valid, payload unchecked, bytes={d} data_start={d} tensors={d} trellis={d}\n", .{
            shard.file_bytes, shard.data_start, shard.tensors.count(), shard.trellis_tensors.count(),
        });
        for (shard.trellis_tensors.values()) |t| {
            try std.json.Stringify.value(.{
                .name = t.prefix,
                .shape = t.trellis.shapeSlice(),
                .dtype = @tagName(t.trellis.dtype),
                .bpw_x2 = t.bpw_x2,
                .codebook_id = if (t.codebook) |c| @backingInt(c) else null,
                .signs = t.signs_name,
            }, .{}, out);
            try out.writeByte('\n');
        }
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "dir")) {
        var plan = try utq.manifest.verifyDirPlan(init.gpa, init.io, args[2], .{ .verify_hashes = true });
        defer plan.deinit(init.gpa);
        const summary = plan.summary;
        try out.print("utq.v1 manifest and shard hashes verified, mode={s} shards={d} trellis={d} auxiliary={d} bpw_x2={d}..{d}\n", .{
            @tagName(summary.packaging_mode), summary.shard_count, summary.utq_tensor_count, plan.auxiliary.tensors.count(), summary.min_bpw_x2, summary.max_bpw_x2,
        });
    } else {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    try out.flush();
    return 0;
}
