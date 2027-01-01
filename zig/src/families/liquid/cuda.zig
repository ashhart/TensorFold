//! What the Liquid families (LFM2.5-24B-A2B, LFM3) share on CUDA: the lane backend, the kept states, the native glue.
pub const lanes = @import("cuda_lanes.zig");
pub const snap = @import("cuda_snap.zig");
pub const native = @import("cuda_native.zig");
pub const kernels = @import("cuda_kernels.zig");

const Stream = @import("lanes").Stream;

pub fn cancelledPrefix(s: *Stream, at: usize) !void {
    if (!s.isCancelled()) return;
    s.keepInterruptedPrefill(@intCast(at));
    return error.Cancelled;
}

test "Liquid tokens waits through host_wait.Waiter and propagates sync failure" {
    const std = @import("std");
    const cuda = @import("cuda");
    const Stub = struct {
        pub const cfg = struct {};
        pub const fwd = struct {};
        pub const mdl = struct {
            pub const Model = struct {};
            pub const prompt_rows: usize = 16;
            pub const round_rows: usize = 16;
        };
        pub const kern = struct {
            pub const page: usize = 512;
            pub const Kernels = struct {};
        };
        pub const snap = struct {};
        pub const text_only = error.TextOnly;
        pub const request_starts = false;
    };
    const Fake = struct {
        var syncs: usize = 0;
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.error_not_ready;
        }
    };
    Fake.syncs = 0;
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    var x: lanes.Backend(Stub).Liquid = undefined;
    x.s = .{ .d = &d, .handle = null };
    x.waiter = .{};
    defer x.waiter.deinit();
    var out = [_]u32{0};
    try std.testing.expectError(error.NotReady, x.tokens(0, &out));
    try std.testing.expectEqual(@as(usize, 1), Fake.syncs);
}

test {
    _ = lanes;
    _ = snap;
    _ = native;
    _ = kernels;
}
