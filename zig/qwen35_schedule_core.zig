//! Types checkpoint_metal needs in this test module; no file loading is part of the recording fixture.
pub const row_projection = @import("src/core/row_projection.zig"); // the scalar twin of the 2B's 1-2 row passes
pub const safetensors = struct {
    pub const max_rank = 5;
    pub const DType = enum {
        bool,
        u8,
        i8,
        u16,
        i16,
        f16,
        bf16,
        u32,
        i32,
        f32,
        u64,
        i64,
        f64,
        f8_e4m3,
        f8_e5m2,
        f8_e8m0,
        pub fn size(self: DType) usize {
            return switch (self) {
                .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
                .u16, .i16, .f16, .bf16 => 2,
                .u32, .i32, .f32 => 4,
                .u64, .i64, .f64 => 8,
            };
        }
    };
};
pub const checkpoint_file_cache = struct {};
