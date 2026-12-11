//! Unlimited-OCR-2 on CUDA's host tests, kept beside cuda.zig's so that file stays within the line cap.
const std = @import("std");

/// test-uocr-cuda: the family module's own tests, and the native open's refusals before a checkpoint is read.
pub fn hostTests(b: *std.Build, native: *std.Build.Module) void {
    const uocr = b.step("test-uocr-cuda", "Unlimited-OCR-2 on CUDA: the family's tests and the open's refusals before a checkpoint is read");
    uocr.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Unlimited-OCR-2 on CUDA"} })).step);
    uocr.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native.import_table.get("uocr_cuda").? })).step);
}
