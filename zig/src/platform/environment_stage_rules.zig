//! The pipeline ring's TF_STAGE_* settings (fabric/stage): a box's rank, the ring's size, peers, secret, wait and layers.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_STAGE_RANK", .scope = .stage, .kind = .u32, .first_digit = true, .max = 63, .forms = "this box's whole rank in the ring, from 0 to TF_STAGE_WORLD - 1" },
    .{ .name = "TF_STAGE_WORLD", .scope = .stage, .kind = .u32, .first_digit = true, .min = 2, .max = 64, .forms = "the ring's whole rank count, from 2 to 64" },
    .{ .name = "TF_STAGE_PEERS", .scope = .stage, .kind = .peers, .forms = "every rank's host:port in rank order, comma-separated, ports 1 to 65535, one per rank" },
    .{ .name = "TF_STAGE_SECRET_FILE", .scope = .stage, .kind = .path, .forms = "the path of the ring's owner-only secret file, without control characters" },
    .{ .name = "TF_STAGE_TIMEOUT_S", .scope = .stage, .kind = .positive, .first_digit = true, .forms = "whole seconds from 1 to 4294967295 a ring wait may take (default 60)" },
    .{ .name = "TF_STAGE_LAYOUT", .scope = .stage, .kind = .layout, .forms = "every rank's first:end layer range in rank order, comma-separated, one per rank" },
};
