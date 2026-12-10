//! Native QSA functions required by the FP8 recipe.
const cuda = @import("cuda");

pub const Fp8Fns = struct {
    prep: cuda.Function,
    prep_paged: cuda.Function,
    pool: cuda.Function,
    pool_paged: cuda.Function,
    scores: cuda.Function,
    scores_paged: cuda.Function,
    prep_lanes: cuda.Function,
    pool_lanes: cuda.Function,
    scores_lanes: cuda.Function,

    pub fn load(m: cuda.Module) !Fp8Fns {
        return .{
            .prep = try m.function("fn_attn_prep_qsa_fp8"),
            .prep_paged = try m.function("fn_attn_prep_paged_qsa_fp8"),
            .pool = try m.function("fn_qsa_pool_fp8"),
            .pool_paged = try m.function("fn_qsa_pool_paged_fp8"),
            .scores = try m.function("fn_qsa_scores_tile_fp8"),
            .scores_paged = try m.function("fn_qsa_scores_paged_fp8"),
            .prep_lanes = try m.function("fn_attn_prep_lanes_qsa_fp8"),
            .pool_lanes = try m.function("fn_qsa_pool_lanes_fp8"),
            .scores_lanes = try m.function("fn_qsa_scores_lanes_fp8"),
        };
    }
};
