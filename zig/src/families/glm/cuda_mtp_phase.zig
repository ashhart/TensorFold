const wts = @import("cuda_weights.zig");
pub fn bytes(w: *const wts.Weights, capacity: usize, head: bool, rows: usize) usize {
    if (!head or w.mtp == null or w.config.rope == 0) return 0;
    if (!(@import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false) catch false)) return 0;
    return (w.config.rope / 2 + (capacity + rows) * w.config.rope) * 4;
}
