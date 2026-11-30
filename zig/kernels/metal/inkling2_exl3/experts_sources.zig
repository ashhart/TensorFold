//! Inkling 2 Mini's M3 packed-weight expert kernels; activations stay BF16 throughout.
pub const experts = @embedFile("experts.metal");
pub const experts_exl3_load_sort = @embedFile("experts_exl3_load_sort.metal");
/// The same products on the tensor units, after nax.h, the decode helpers above and the shared op.
pub const experts_units = @embedFile("../nax.h") ++ experts ++ @embedFile("units.metal") ++ @embedFile("experts_units.metal");
/// EXL3 trellis experts on the tensor units.
pub const experts_exl3_units = @embedFile("../core/exl3_projection.metal") ++
    @embedFile("../nax.h") ++ @embedFile("units.metal") ++ @embedFile("experts_exl3_units.metal") ++ "\n" ++ @embedFile("experts_exl3_units_b.metal") ++
    @embedFile("experts_exl3_v3.metal") ++ @embedFile("experts_exl3_small_m.metal") ++
    @embedFile("experts_exl3_prefill_w6.metal") ++ @embedFile("experts_exl3_prefill_2d.metal") ++ "\n" ++
    @embedFile("experts_exl3_prefill_2d_b.metal") ++ @embedFile("experts_exl3_swiglu_rot.metal") ++
    @embedFile("experts_exl3_prefill_epi_fast.metal") ++ @embedFile("experts_exl3_prefill_epi_vec4.metal") ++
    @embedFile("experts_exl3_epi_zero.metal") ++ "\n" ++ @embedFile("experts_exl3_prefill_slc.metal");
/// Pre-M5 Metal 3 simdgroup_matrix EXL3 grouped experts (M1-M4, applegpu family 7+).
pub const experts_exl3_pre_m5 = @embedFile("../core/exl3_projection.metal") ++
    @embedFile("experts_exl3_pre_m5.metal") ++ @embedFile("experts_exl3_swiglu_rot.metal") ++
    @embedFile("experts_exl3_epi_zero.metal");
pub const experts_exl3_group_w7 = @embedFile("experts_exl3_group_w7.metal");
pub const experts_exl3_sorted_io = @embedFile("experts_exl3_sorted_io.metal");
