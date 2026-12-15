//! The stored-format expert kernels a Mini CUDA engine loads beside its own: TFQ3, TFQ5 and TFQ6, each only when held.
const cuda = @import("cuda");

pub const Held = struct { tfq3: bool = false, tfq5: bool = false, tfq6: bool = false };

pub const Loaded = struct {
    tfq3: ?cuda.tfq3.Kernels = null,
    tfq5: ?cuda.tfq5.Kernels = null,
    tfq6: ?cuda.tfq6.Kernels = null,

    pub fn unload(l: *Loaded) void {
        if (l.tfq6) |*tk| tk.unload();
        if (l.tfq5) |*tk| tk.unload();
        if (l.tfq3) |*tk| tk.unload();
        l.* = .{};
    }
};

/// Each held format's kernels with the expert activations of 256 rows reserved; a prompt pass runs in such chunks.
pub fn load(d: *const cuda.Driver, held: Held, hidden: usize, topk: usize, expert_inter: usize) !Loaded {
    var out: Loaded = .{};
    errdefer out.unload();
    if (held.tfq3) {
        out.tfq3 = try cuda.tfq3.Kernels.load(d);
        try out.tfq3.?.reserve(256 * hidden, 0, 256 * topk * expert_inter);
    }
    if (held.tfq5) {
        out.tfq5 = try cuda.tfq5.Kernels.load(d);
        try out.tfq5.?.reserveMoe(256 * topk * expert_inter);
    }
    if (held.tfq6) {
        out.tfq6 = try cuda.tfq6.Kernels.load(d);
        try out.tfq6.?.reserveMoe(256 * topk * expert_inter);
    }
    return out;
}
