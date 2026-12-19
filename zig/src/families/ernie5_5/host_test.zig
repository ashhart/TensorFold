//! Host-only ERNIE 5.5 tests: config, names, prompts, tokenizer, MultiMax, keys/lists, mHC and HCA. No GPU.
test {
    _ = @import("config.zig");
    _ = @import("config_test.zig");
    _ = @import("plan.zig");
    _ = @import("names.zig");
    _ = @import("names_test.zig");
    _ = @import("prompt.zig");
    _ = @import("template_test.zig");
    _ = @import("tokenizer_test.zig");
    _ = @import("multimax_test.zig");
    _ = @import("window_test.zig");
    _ = @import("key_test.zig");
    _ = @import("mhc_test.zig");
    _ = @import("hca_test.zig");
    _ = @import("hca_rows_test.zig");
    _ = @import("synth.zig");
    _ = @import("synth_test.zig");
    _ = @import("route_test.zig");
}
