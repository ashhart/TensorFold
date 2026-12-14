//! Test roots for the tensorfold CLI commands.
test {
    _ = @import("hub.zig");
    _ = @import("models.zig");
    _ = @import("resident.zig");
    _ = @import("artifact_transaction.zig");
    _ = @import("catalog.zig");
    _ = @import("info.zig");
    _ = @import("info_qwen4.zig");
    _ = @import("info_row_signs.zig");
    _ = @import("fitq_info_test.zig");
    _ = @import("info_hexagon.zig");
    _ = @import("pull.zig");
    _ = @import("plan.zig");
    _ = @import("pull_parts.zig");
    _ = @import("pull_file.zig");
    _ = @import("pull_test.zig");
    _ = @import("pull_runs.zig");
    _ = @import("pull_exlr8.zig");
    _ = @import("pull_exlr8_plan.zig");
    _ = @import("pull_tfq5.zig");
    _ = @import("pull_tfq5_plan.zig");
    _ = @import("pull_tfq5_test.zig");
    _ = @import("rm.zig");
    _ = @import("rm_test.zig");
    _ = @import("tfq3.zig");
    _ = @import("tfq3_encode.zig");
    _ = @import("tfq3_test.zig");
    _ = @import("tfq3_regression_test.zig");
    _ = @import("tfq3_boundary_test.zig");
    _ = @import("pull_conversion_test.zig");
    _ = @import("exl3_quant.zig");
    _ = @import("exl3_quant_test.zig");
    _ = @import("setup_agents.zig");
    _ = @import("verify.zig");
    _ = @import("verify_test.zig");
    _ = @import("cli.zig");
}
