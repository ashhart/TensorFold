//! Valid parse cases for the CUDA D=512 MLA prompt tiles' opt-in.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_PREFILL_D512_OSPLIT", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_PREFILL_D512_OSPLIT", .raw = "1", .n = 1 },
        };
    };
}
