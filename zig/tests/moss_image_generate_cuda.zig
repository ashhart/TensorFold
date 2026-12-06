//! tf-moss-image-generate on CUDA: the family parser's picture from options on the first GPU.
const std = @import("std");
const Cuda = @import("moss_image_cuda.zig").Cuda;

pub fn main(init: std.process.Init) !u8 {
    return @import("moss_image_generate_run.zig").run(Cuda, init);
}
