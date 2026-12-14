//! Compile the actual CUDA EXLR8 loading and execution bindings without a device or fatbin compiler.
const q = @import("qwen35");
const cuda = @import("cuda");
export fn exlr8_load(e: *q.engine.Engine, reader: *q.exlr8.Reader) void {
    q.exlr8_weights.load(e, reader) catch {};
    var mtp = q.exlr8_weights.loadMtp(e) catch return;
    mtp.deinit();
}
export fn exlr8_encode(k: *q.exlr8.Kit, stream: *cuda.Stream, w: *q.exlr8.Weight) void {
    k.project(stream.*, w.*, 0, 0, 17) catch {};
}

export fn exlr8_mtp_norm(d: *q.mtp.Mtp) void {
    d.norm(0, 0, 0, 0, 1) catch {};
    d.normRope(0, 0, 0, 1, 256, 256, 0, 1, 1) catch {};
}

export fn exlr8_init(a: *@import("std").mem.Allocator, io: *@import("std").Io, d: *const cuda.Driver, reader: *q.exlr8.Reader) void {
    const kit = q.exlr8.Kit.init(a.*, io.*, d, reader) catch return;
    kit.deinit(a.*);
}
