//! ERNIE 5.5's contract files' own tests, no GPU: test-cuda-host runs them over the runner's modules.
test {
    _ = @import("contract_ernie5_5_head.zig");
    _ = @import("contract_ernie5_5_index.zig");
    _ = @import("contract_ernie5_5_mhc.zig");
    _ = @import("contract_ernie5_5_hca.zig");
    _ = @import("contract_ernie5_5_hca_attn.zig");
    _ = @import("contract_ernie5_5_vha.zig");
    _ = @import("contract_ernie5_5_vha_gathered.zig");
    _ = @import("contract_ernie5_5_inv_rope.zig");
    _ = @import("contract_ernie5_5_out_gate.zig");
    _ = @import("contract_ernie5_5_dsp_tap.zig");
    _ = @import("contract_ernie5_5_dsp_pick.zig");
    _ = @import("contract_ernie5_5_dsp_halves.zig");
    _ = @import("ernie5_5_l2pf_log.zig");
    _ = @import("contract_ernie5_5_hca_lists.zig");
    _ = @import("contract_ernie5_5_moe_own.zig");
    _ = @import("contract_ernie5_5_draw.zig");
}
