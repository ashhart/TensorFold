//! Release a stopped native CUDA host in ownership order.
const failed_load = @import("cuda_load_gpu.zig");
const kv_pages = @import("cuda_kv_pool.zig");
pub fn close(h: anytype) void {
    if (h.witness) |w| w.close(); // its hash reads files, not the engine: it stops at its next block
    h.host.stop();
    @import("cuda_shadow_pair.zig").unregisterAndClose(h);
    if (h.produce) |x| x.stop(); // after the engine thread: no export comes in now
    kv_pages.unwatch(&h.kv); // the engine thread is joined: the pool's teardown below reports to no one
    h.core.deinit();
    h.cfg.deinit(h.gpa);
    if (comptime @import("profile").round_attribution.enabled) if (h.policy) |p| p.close();
    if (h.recording) |r| r.free(h.gpa);
    failed_load.closeEntry(if (h.gpu) |g| &g.ctx else null) catch {};
    if (h.store) |s| kv_pages.closeStore(h.gpa, s);
    if (h.prompts) |x| x.close(); // its pages back to the pool before the family frees the pool
    if (h.slide) |s| h.slide_free.?(h.gpa, s);
    h.gpa.free(h.dir);
    h.served.close(h.gpa);
    h.release(h.family);
    if (h.gpu) |g| {
        g.ctx.deinit();
        g.driver.close();
        h.gpa.destroy(g);
    }
    h.gpa.free(h.startup);
    h.gpa.destroy(h);
}
