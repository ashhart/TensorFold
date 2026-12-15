//! A failed NVFP4 mma layer load frees a buffer only once packing and the default stream's copies have completed.

/// Packing runs on the inference stream; uploads wait on the legacy default stream, which that stream does not prove.
pub fn retire(comptime C: type, d: *const C.Driver, stream: C.Stream, buf: *C.DeviceBuffer) void {
    C.completion.drain(d, stream, "a failed NVFP4 mma layer load's packing stream and context did not drain");
    // Each wait falls back to the context; when neither completes, drain stops the process before anything is freed.
    C.completion.drain(d, .{ .d = d, .handle = null }, "a failed NVFP4 mma upload's default stream and context did not drain");
    buf.free();
}
