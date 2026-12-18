// Streaming GGUF v2/v3 parser, GGML block dequantizer, and multi-threaded QK4/QK3 repacker.
const std = @import("std");
const builtin = @import("builtin");

pub const is_windows = builtin.os.tag == .windows;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;
pub const QK4_128_TILE_BYTES: u32 = 72;
pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const QK3_128_TILE_ELEMS: u32 = 128;
pub const QK3_128_TILE_BYTES: u32 = 56;
pub const QK3_128_HEADER_BYTES: u32 = 8;
pub const QK3_128_SUBBLOCK_BYTES: u32 = 28;

pub const FORMAT_QK4_128: u32 = 1;
pub const FORMAT_QK3_128: u32 = 2;

pub const MAX_STREAM_CHUNK: usize = 64 * 1024 * 1024;
pub const HEADER_BUF_BYTES: usize = 256 * 1024;
pub const MAX_META_ARRAY_LEN: u64 = 1_048_576;
pub const MAX_META_ARRAY_DEPTH: u32 = 16;
pub const MAX_THREADS: usize = 16;

pub fn qk4_256ByteSize(n: usize, k: usize) usize {
    return n * (k / QK4_256_TILE_ELEMS) * QK4_256_TILE_BYTES;
}

pub fn qk4_128ByteSize(n: usize, k: usize) usize {
    return n * (k / QK4_128_TILE_ELEMS) * QK4_128_TILE_BYTES;
}

pub fn qk3_128ByteSize(n: usize, k: usize) usize {
    return n * (k / QK3_128_TILE_ELEMS) * QK3_128_TILE_BYTES;
}

pub fn isGgufPath(path: []const u8) bool {
    if (path.len < 5) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
}

pub fn isInkling2Arch(arch: []const u8) bool {
    return std.mem.eql(u8, arch, "inkling2_loop") or std.mem.eql(u8, arch, "inkling2");
}

pub fn isInkling2File(a: std.mem.Allocator, path: []const u8) bool {
    if (!isGgufPath(path)) return false;
    var gf = GgufFile.open(a, path) catch return false;
    defer gf.close();
    const arch = gf.getString("general.architecture") orelse return false;
    return isInkling2Arch(arch);
}

pub const Error = error{
    FileNotFound,
    IoFailed,
    EmptyFile,
    UnexpectedEof,
    InvalidMagic,
    UnsupportedVersion,
    InvalidMetadata,
    InvalidAlignment,
    InvalidTensorDims,
    InvalidTensorSize,
    OutOfBounds,
    UnsupportedGgmlType,
    MissingTokenizer,
    InvalidShape,
    BufferSizeMismatch,
    OutOfMemory,
};

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    bf16 = 30,
    _,

    pub fn blockElems(self: GgmlType) ?u64 {
        return switch (@backingInt(self)) {
            0, 1, 24, 25, 26, 27, 28, 30 => 1,
            2, 3, 6, 7, 8, 9, 20, 39 => 32,
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 29, 34, 35 => 256,
            else => null,
        };
    }

    pub fn blockBytes(self: GgmlType) ?u64 {
        return switch (@backingInt(self)) {
            0 => 4,
            1 => 2,
            2 => 18,
            3 => 20,
            6 => 22,
            7 => 24,
            8 => 34,
            9 => 36,
            10 => 84,
            11 => 110,
            12 => 144,
            13 => 176,
            14 => 210,
            15 => 292,
            16 => 66,
            17 => 74,
            18 => 98,
            19 => 50,
            20 => 18,
            21 => 110,
            22 => 82,
            23 => 136,
            24 => 1,
            25 => 2,
            26 => 4,
            27 => 8,
            28 => 8,
            29 => 56,
            30 => 2,
            34 => 54,
            35 => 66,
            39 => 17,
            else => null,
        };
    }

    pub fn canDequant(self: GgmlType) bool {
        return switch (self) {
            .f32, .f16, .bf16, .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_k, .q5_k, .q6_k => true,
            _ => false,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    data_offset: u64,
    byte_len: u64,

    pub fn elemCountChecked(self: TensorInfo) ?u64 {
        if (self.n_dims == 0) return 0;
        var n: u64 = 1;
        for (0..@min(self.n_dims, 4)) |d| {
            n = std.math.mul(u64, n, self.dims[d]) catch return null;
        }
        return n;
    }

    pub fn elemCount(self: TensorInfo) u64 {
        return self.elemCountChecked() orelse std.math.maxInt(u64);
    }

    pub fn rowCountChecked(self: TensorInfo) ?usize {
        if (self.n_dims == 0) return 0;
        if (self.n_dims == 1) return 1;
        var rows: u64 = 1;
        for (1..@min(self.n_dims, 4)) |d| {
            rows = std.math.mul(u64, rows, self.dims[d]) catch return null;
        }
        return std.math.cast(usize, rows);
    }

    pub fn rowCount(self: TensorInfo) usize {
        return self.rowCountChecked() orelse std.math.maxInt(usize);
    }
};

pub const TokenizerData = struct {
    tokens: [][]u8,
    token_types: []i32,
    scores: []f32,
    merges: [][]u8,
    eos_id: u32,
    bos_id: ?u32,
    pre: []u8,
    model_type: []u8,
    add_space_prefix: ?bool,
    token_arena: ?[]u8 = null,
    merge_arena: ?[]u8 = null,

    pub fn deinit(self: *TokenizerData, a: std.mem.Allocator) void {
        if (self.token_arena) |buf| {
            a.free(buf);
        } else {
            for (self.tokens) |t| a.free(t);
        }
        a.free(self.tokens);
        a.free(self.token_types);
        if (self.scores.len > 0) a.free(self.scores);
        if (self.merge_arena) |buf| {
            a.free(buf);
        } else {
            for (self.merges) |m| a.free(m);
        }
        a.free(self.merges);
        a.free(self.pre);
        a.free(self.model_type);
    }
};

pub const GgufValType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,

    pub fn fixedByteSize(self: GgufValType) ?u64 {
        return switch (self) {
            .uint8, .int8, .bool_ => 1,
            .uint16, .int16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64, .float64 => 8,
            else => null,
        };
    }
};

pub const MetaValue = union(enum) {
    u64_val: u64,
    i64_val: i64,
    f32_val: f32,
    f64_val: f64,
    bool_val: bool,
    string_val: []u8,
    bool_array: []bool,
    u32_array: []u32,

    pub fn deinit(self: MetaValue, a: std.mem.Allocator) void {
        switch (self) {
            .string_val => |s| a.free(s),
            .bool_array => |s| a.free(s),
            .u32_array => |s| a.free(s),
            else => {},
        }
    }
};

pub const ArrayLoc = struct {
    offset: u64,
    byte_len: u64,
    count: u64,
    elem_type: GgufValType,
};

const io_mod = @import("gguf_io.zig");
const parse_mod = @import("gguf_parse.zig");
const read_mod = @import("gguf_read.zig");
const deq_mod = @import("gguf_dequant.zig");
const pack_mod = @import("gguf_pack.zig");

pub const RawFile = io_mod.RawFile;
pub const BufferedReader = io_mod.BufferedReader;

pub const GgufFile = struct {
    a: std.mem.Allocator,
    file: RawFile,
    version: u32 = 0,
    alignment: u64 = 32,
    tensor_data_offset: u64 = 0,
    meta: std.StringHashMapUnmanaged(MetaValue) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    tokens_loc: ?ArrayLoc = null,
    token_type_loc: ?ArrayLoc = null,
    scores_loc: ?ArrayLoc = null,
    merges_loc: ?ArrayLoc = null,

    pub const open = parse_mod.Methods.open;
    pub const close = parse_mod.Methods.close;
    pub const fileSize = parse_mod.Methods.fileSize;
    pub const getString = parse_mod.Methods.getString;
    pub const getU32 = parse_mod.Methods.getU32;
    pub const getI32 = parse_mod.Methods.getI32;
    pub const getF32 = parse_mod.Methods.getF32;
    pub const getF64 = parse_mod.Methods.getF64;
    pub const getBool = parse_mod.Methods.getBool;
    pub const getBoolArray = parse_mod.Methods.getBoolArray;
    pub const getU32Array = parse_mod.Methods.getU32Array;
    pub const getTensor = parse_mod.Methods.getTensor;
    pub const readTokenizer = parse_mod.Methods.readTokenizer;
    pub const putMeta = parse_mod.Methods.putMeta;
    pub const parseKvEntry = parse_mod.Methods.parseKvEntry;
    pub const readStringArraySlab = parse_mod.Methods.readStringArraySlab;

    pub const readTensorRaw = read_mod.Methods.readTensorRaw;
    pub const readTensorRawSlice = read_mod.Methods.readTensorRawSlice;
    pub const readTensorAsF32 = read_mod.Methods.readTensorAsF32;
    pub const readTensorAsF16 = read_mod.Methods.readTensorAsF16;
    pub const packTensorToQk4_256 = read_mod.Methods.packTensorToQk4_256;
    pub const packTensorToQk4_128 = read_mod.Methods.packTensorToQk4_128;
    pub const packTensorToQk3_128 = read_mod.Methods.packTensorToQk3_128;
    pub const packFusedToQk4_256 = read_mod.Methods.packFusedToQk4_256;
    pub const packFusedToQk3_128 = read_mod.Methods.packFusedToQk3_128;
    pub const packTensorInternal = read_mod.Methods.packTensorInternal;
};

pub const dequantQ4_0Block = deq_mod.dequantQ4_0Block;
pub const dequantQ4_1Block = deq_mod.dequantQ4_1Block;
pub const dequantQ5_0Block = deq_mod.dequantQ5_0Block;
pub const dequantQ5_1Block = deq_mod.dequantQ5_1Block;
pub const dequantQ8_0Block = deq_mod.dequantQ8_0Block;
pub const dequantQ4_KBlock = deq_mod.dequantQ4_KBlock;
pub const dequantQ5_KBlock = deq_mod.dequantQ5_KBlock;
pub const dequantQ6_KBlock = deq_mod.dequantQ6_KBlock;
pub const fwht128InPlace = pack_mod.fwht128InPlace;

test {
    _ = @import("gguf_test.zig");
    _ = @import("gguf_v3_test.zig");
    _ = @import("gguf_meta_test.zig");
    _ = @import("gguf_bounds_test.zig");
    _ = @import("gguf_count_test.zig");
}
