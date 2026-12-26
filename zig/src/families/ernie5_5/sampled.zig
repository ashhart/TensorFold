//! Window rows are downloaded on the CUDA caller and drawn on the host; with top-k off, three or more at once.
const std = @import("std");
const lanes = @import("lanes");
const workers = @import("core").contract.reference_threads;
const draw = @import("backend.zig").Ernie.draw;
pub const limit: usize = @import("model.zig").window_rows;

const Job = struct {
    gpa: std.mem.Allocator,
    logits: []f32,
    sampling: lanes.Sampling,
    position: u64,
    token: *u32,
    failure: ?anyerror = null,

    pub fn run(j: *Job) void {
        j.token.* = draw(j.gpa, j.logits, j.sampling, j.position) catch |err| {
            j.failure = err;
            return;
        };
    }

    fn finish(jobs: []Job) !void {
        workers.run(Job, jobs, .normal);
        for (jobs) |j| if (j.failure) |err| return err;
    }
};

/// Draw each group before its host rows are reused, reporting the first failure in window order.
pub fn read(gpa: std.mem.Allocator, source: anytype, host: []f32, sampling: lanes.Sampling, pos: u64, out: []u32) !void {
    const vocab = @divExact(host.len, limit);
    // Two rows stay on the caller: a helper on a slower core can take as long as both.
    const count = if (sampling.top_k == 0 and out.len > 2) workers.count(limit, out.len) else 1;
    var jobs: [limit]Job = undefined;
    var at: usize = 0;
    while (at < out.len) : (at += count) {
        const batch = jobs[0..@min(count, out.len - at)];
        for (batch, 0..) |*j, i| {
            const row = host[i * vocab ..][0..vocab];
            const r = at + i;
            source.download(r * vocab * @sizeOf(f32), std.mem.sliceAsBytes(row)) catch |err| {
                try Job.finish(batch[0..i]);
                return err;
            };
            j.* = .{ .gpa = gpa, .logits = row, .sampling = sampling, .position = pos + r, .token = &out[r] };
        }
        try Job.finish(batch);
    }
}
