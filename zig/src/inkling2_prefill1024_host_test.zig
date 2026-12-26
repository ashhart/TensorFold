//! TF_INK2_PREFILL_1024 readiness on any host: cut plans, bounds, auto-selection and the served wiring it relies on.
const std = @import("std");
const inkling2 = @import("tensorfold").inkling2_metal_host;

test {
    _ = inkling2.prefill_rows;
    _ = inkling2.prefill_ready;
}

fn once(hay: []const u8, needle: []const u8) !void {
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, hay, needle));
}

test "inkling2 prefill 1024: serving reads the flag with default 0, allocates 1024 prompt rows and cuts through prefill_rows" {
    const backend = @embedFile("families/inkling2/metal/backend.zig");
    try once(backend, "const prefill_rows = st.prefill_rows.step(try @import(\"sys\").environment.read(bool, st.prefill_rows.env, false));");
    try once(backend, "var prompt = try st.Scratch.init(model.device, st.prompt_rows);");
    try once(backend, "prefill_rows: u32 = st.prefill_rows.default_rows,");
    try std.testing.expect(std.mem.indexOf(u8, backend, "prefill_ready") == null);
    const prefill = @embedFile("families/inkling2/metal/prefill.zig");
    try once(prefill, "const end = st.prefill_rows.cut(base, ids.len, self.prefill_rows, cap, &stops);");
    try once(prefill, "st.prefill_rows.stepCap(max_rows, self.caches.count())");
    try once(prefill, ".{ sm.chunks, sm.reuse.marks }");
    try std.testing.expect(std.mem.indexOf(u8, prefill, "256") == null);
    const native = @embedFile("native/inkling2.zig");
    try once(native, ".prefill_step = h.metal.prefill_rows,");
    try once(native, "kv.rules(h.metal.prefill_rows, ");
    try once(@embedFile("native/inkling2_kv_splice.zig"), ".grid = grid,");
    const projection = @embedFile("families/inkling2/metal/forward_projection.zig");
    try once(projection, "rows > 0 and rows <= 32) {");
    try once(projection, "rows == 0 or rows > 32) return false;");
    try once(@embedFile("platform/environment.zig"), "default 0 keeps 256-row Inkling 2 Mini Metal prompt chunks; 1 takes 1024-row chunks");
}
