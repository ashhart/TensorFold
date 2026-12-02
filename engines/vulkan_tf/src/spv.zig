const std = @import("std");

pub const MAGIC: u32 = 0x07230203;
pub const VERSION_1_5: u32 = 0x00010500;
pub const VERSION_1_6: u32 = 0x00010600;

pub const Op = struct {
    pub const nop: u16 = 0;
    pub const undef: u16 = 1;
    pub const name: u16 = 5;
    pub const extension: u16 = 10;
    pub const ext_inst_import: u16 = 11;
    pub const ext_inst: u16 = 12;
    pub const memory_model: u16 = 14;
    pub const entry_point: u16 = 15;
    pub const execution_mode: u16 = 16;
    pub const capability: u16 = 17;
    pub const type_void: u16 = 19;
    pub const type_bool: u16 = 20;
    pub const type_int: u16 = 21;
    pub const type_float: u16 = 22;
    pub const type_vector: u16 = 23;
    pub const type_array: u16 = 28;
    pub const type_runtime_array: u16 = 29;
    pub const type_struct: u16 = 30;
    pub const type_pointer: u16 = 32;
    pub const type_function: u16 = 33;
    pub const constant_true: u16 = 41;
    pub const constant_false: u16 = 42;
    pub const constant: u16 = 43;
    pub const constant_composite: u16 = 44;
    pub const constant_null: u16 = 46;
    pub const function: u16 = 54;
    pub const function_end: u16 = 56;
    pub const variable: u16 = 59;
    pub const load: u16 = 61;
    pub const store: u16 = 62;
    pub const access_chain: u16 = 65;
    pub const decorate: u16 = 71;
    pub const member_decorate: u16 = 72;
    pub const vector_shuffle: u16 = 79;
    pub const composite_construct: u16 = 80;
    pub const composite_extract: u16 = 81;
    pub const composite_insert: u16 = 82;
    pub const convert_f_to_u: u16 = 109;
    pub const convert_f_to_s: u16 = 110;
    pub const convert_s_to_f: u16 = 111;
    pub const convert_u_to_f: u16 = 112;
    pub const u_convert: u16 = 113;
    pub const s_convert: u16 = 114;
    pub const f_convert: u16 = 115;
    pub const convert_ptr_to_u: u16 = 117;
    pub const convert_u_to_ptr: u16 = 120;
    pub const bitcast: u16 = 124;
    pub const s_negate: u16 = 126;
    pub const f_negate: u16 = 127;
    pub const i_add: u16 = 128;
    pub const f_add: u16 = 129;
    pub const i_sub: u16 = 130;
    pub const f_sub: u16 = 131;
    pub const i_mul: u16 = 132;
    pub const f_mul: u16 = 133;
    pub const u_div: u16 = 134;
    pub const s_div: u16 = 135;
    pub const f_div: u16 = 136;
    pub const u_mod: u16 = 137;
    pub const s_rem: u16 = 138;
    pub const vec_times_scalar: u16 = 142;
    pub const dot: u16 = 148;
    pub const logical_equal: u16 = 164;
    pub const logical_not_equal: u16 = 165;
    pub const logical_or: u16 = 166;
    pub const logical_and: u16 = 167;
    pub const logical_not: u16 = 168;
    pub const select: u16 = 169;
    pub const i_equal: u16 = 170;
    pub const i_not_equal: u16 = 171;
    pub const u_greater_than: u16 = 172;
    pub const s_greater_than: u16 = 173;
    pub const u_greater_than_equal: u16 = 174;
    pub const s_greater_than_equal: u16 = 175;
    pub const u_less_than: u16 = 176;
    pub const s_less_than: u16 = 177;
    pub const u_less_than_equal: u16 = 178;
    pub const s_less_than_equal: u16 = 179;
    pub const f_ord_equal: u16 = 180;
    pub const f_ord_not_equal: u16 = 182;
    pub const f_ord_less_than: u16 = 184;
    pub const f_ord_greater_than: u16 = 186;
    pub const f_ord_less_than_equal: u16 = 188;
    pub const f_ord_greater_than_equal: u16 = 190;
    pub const shift_right_logical: u16 = 194;
    pub const shift_right_arithmetic: u16 = 195;
    pub const shift_left_logical: u16 = 196;
    pub const bitwise_or: u16 = 197;
    pub const bitwise_xor: u16 = 198;
    pub const bitwise_and: u16 = 199;
    pub const bit_not: u16 = 200;
    pub const bit_field_u_extract: u16 = 203;
    pub const control_barrier: u16 = 224;
    pub const memory_barrier: u16 = 225;
    pub const phi: u16 = 245;
    pub const loop_merge: u16 = 246;
    pub const selection_merge: u16 = 247;
    pub const label: u16 = 248;
    pub const branch: u16 = 249;
    pub const branch_conditional: u16 = 250;
    pub const ret: u16 = 253;
    pub const unreachable_op: u16 = 255;
    pub const group_non_uniform_elect: u16 = 333;
    pub const group_non_uniform_all: u16 = 334;
    pub const group_non_uniform_any: u16 = 335;
    pub const group_non_uniform_broadcast: u16 = 337;
    pub const group_non_uniform_broadcast_first: u16 = 338;
    pub const group_non_uniform_ballot: u16 = 339;
    pub const group_non_uniform_ballot_find_lsb: u16 = 343;
    pub const group_non_uniform_shuffle: u16 = 345;
    pub const group_non_uniform_shuffle_xor: u16 = 346;
    pub const group_non_uniform_shuffle_up: u16 = 347;
    pub const group_non_uniform_shuffle_down: u16 = 348;
    pub const group_non_uniform_i_add: u16 = 349;
    pub const group_non_uniform_f_add: u16 = 350;
    pub const group_non_uniform_s_min: u16 = 353;
    pub const group_non_uniform_u_min: u16 = 354;
    pub const group_non_uniform_f_min: u16 = 355;
    pub const group_non_uniform_s_max: u16 = 356;
    pub const group_non_uniform_u_max: u16 = 357;
    pub const group_non_uniform_f_max: u16 = 358;
    pub const type_coop_mat_khr: u16 = 4456;
    pub const coop_mat_load_khr: u16 = 4457;
    pub const coop_mat_store_khr: u16 = 4458;
    pub const coop_mat_mul_add_khr: u16 = 4459;
    pub const atomic_f_add_ext: u16 = 6035;
};

pub const Cap = struct {
    pub const shader: u32 = 1;
    pub const float16: u32 = 9;
    pub const int64: u32 = 11;
    pub const int16: u32 = 22;
    pub const int8: u32 = 39;
    pub const group_non_uniform: u32 = 61;
    pub const group_non_uniform_vote: u32 = 62;
    pub const group_non_uniform_arithmetic: u32 = 63;
    pub const group_non_uniform_ballot: u32 = 64;
    pub const group_non_uniform_shuffle: u32 = 65;
    pub const group_non_uniform_shuffle_relative: u32 = 66;
    pub const storage_buffer_16bit_access: u32 = 4433;
    pub const storage_buffer_8bit_access: u32 = 4448;
    pub const bfloat16_type_khr: u32 = 5116;
    pub const bfloat16_dot_product_khr: u32 = 5117;
    pub const bfloat16_coop_mat_khr: u32 = 5118;
    pub const vulkan_memory_model: u32 = 5345;
    pub const vulkan_memory_model_device_scope: u32 = 5346;
    pub const physical_storage_buffer_addresses: u32 = 5347;
    pub const dot_product: u32 = 6019;
    pub const cooperative_matrix_khr: u32 = 6022;
    pub const atomic_float32_add_ext: u32 = 6033;
};

pub const AddressingModel = struct {
    pub const physical_storage_buffer_64: u32 = 5348;
};

pub const MemoryModel = struct {
    pub const vulkan: u32 = 3;
};

pub const ExecutionModel = struct {
    pub const gl_compute: u32 = 5;
};

pub const ExecutionMode = struct {
    pub const local_size: u32 = 17;
};

pub const StorageClass = struct {
    pub const input: u32 = 1;
    pub const workgroup: u32 = 4;
    pub const function: u32 = 7;
    pub const push_constant: u32 = 9;
    pub const storage_buffer: u32 = 12;
    pub const physical_storage_buffer: u32 = 5349;
};

pub const Decoration = struct {
    pub const block: u32 = 2;
    pub const array_stride: u32 = 6;
    pub const built_in: u32 = 11;
    pub const offset: u32 = 35;
};

pub const BuiltIn = struct {
    pub const num_workgroups: u32 = 24;
    pub const workgroup_id: u32 = 26;
    pub const local_invocation_id: u32 = 27;
    pub const global_invocation_id: u32 = 28;
    pub const local_invocation_index: u32 = 29;
    pub const subgroup_size: u32 = 36;
    pub const num_subgroups: u32 = 38;
    pub const subgroup_id: u32 = 40;
    pub const subgroup_local_invocation_id: u32 = 41;
};

pub const Scope = struct {
    pub const device: u32 = 1;
    pub const workgroup: u32 = 2;
    pub const subgroup: u32 = 3;
    pub const invocation: u32 = 4;
};

pub const MemorySemantics = struct {
    pub const none: u32 = 0x0;
    pub const acquire: u32 = 0x2;
    pub const release: u32 = 0x4;
    pub const acquire_release: u32 = 0x8;
    pub const uniform_memory: u32 = 0x40;
    pub const subgroup_memory: u32 = 0x80;
    pub const workgroup_memory: u32 = 0x100;
};

pub const MemoryOperands = struct {
    pub const none: u32 = 0x0;
    pub const volatile_bit: u32 = 0x1;
    pub const aligned: u32 = 0x2;
    pub const nontemporal: u32 = 0x4;
    pub const non_private_pointer: u32 = 0x20;
};

pub const GroupOp = struct {
    pub const reduce: u32 = 0;
    pub const inclusive_scan: u32 = 1;
    pub const exclusive_scan: u32 = 2;
};

pub const CoopMatUse = struct {
    pub const matrix_a: u32 = 0;
    pub const matrix_b: u32 = 1;
    pub const accumulator: u32 = 2;
};

pub const CoopMatLayout = struct {
    pub const row_major: u32 = 0;
    pub const col_major: u32 = 1;
};

pub const CoopMatOperands = struct {
    pub const none: u32 = 0x0;
    pub const matrix_a_signed: u32 = 0x1;
    pub const matrix_b_signed: u32 = 0x2;
    pub const matrix_c_signed: u32 = 0x4;
    pub const result_signed: u32 = 0x8;
    pub const saturating_accum: u32 = 0x10;
};

pub const Glsl = struct {
    pub const round_even: u32 = 2;
    pub const f_abs: u32 = 4;
    pub const floor: u32 = 8;
    pub const ceil: u32 = 9;
    pub const sin: u32 = 13;
    pub const cos: u32 = 14;
    pub const tanh: u32 = 21;
    pub const pow: u32 = 26;
    pub const exp: u32 = 27;
    pub const log: u32 = 28;
    pub const exp2: u32 = 29;
    pub const log2: u32 = 30;
    pub const sqrt: u32 = 31;
    pub const inverse_sqrt: u32 = 32;
    pub const f_min: u32 = 37;
    pub const u_min: u32 = 38;
    pub const s_min: u32 = 39;
    pub const f_max: u32 = 40;
    pub const u_max: u32 = 41;
    pub const s_max: u32 = 42;
    pub const f_clamp: u32 = 43;
    pub const fma: u32 = 50;
    pub const pack_half_2x16: u32 = 58;
    pub const unpack_half_2x16: u32 = 62;
};

pub const IfBlock = struct {
    else_lbl: u32,
    merge_lbl: u32,
    has_else: bool = false,
};

pub const LoopBlock = struct {
    header_lbl: u32,
    body_lbl: u32,
    continue_lbl: u32,
    merge_lbl: u32,
};

const VecKey = struct { elem_ty: u32, count: u32 };
const ArrKey = struct { elem_ty: u32, count: u32, stride: u32 };
const PtrKey = struct { sc: u32, pointee_ty: u32 };
const ConstKey = struct { ty: u32, bits: u64 };
const PsbWrap = struct { struct_ty: u32, ptr_struct_ty: u32, ptr_elem_ty: u32 };
const PsbArrWrap = struct { struct_ty: u32, ptr_struct_ty: u32, ptr_elem_ty: u32 };
const PsbArrKey = struct { elem_ty: u32, stride: u32 };
const CoopMatKey = struct { elem_ty: u32, scope: u32, rows: u32, cols: u32, use: u32 };

pub const Builder = struct {
    a: std.mem.Allocator,
    version: u32 = VERSION_1_5,
    local_size: [3]u32,
    next_id: u32 = 1,
    glsl_ext_id: u32 = 0,
    main_fn_id: u32 = 0,
    entry_lbl_id: u32 = 0,
    block_terminated: bool = false,
    oom: bool = false,

    caps: std.ArrayList(u32) = .empty,
    exts: std.ArrayList([]const u8) = .empty,
    entry_interface: std.ArrayList(u32) = .empty,
    annotations: std.ArrayList(u32) = .empty,
    types_globals: std.ArrayList(u32) = .empty,
    entry_vars: std.ArrayList(u32) = .empty,
    body: std.ArrayList(u32) = .empty,

    t_void: u32 = 0,
    t_bool: u32 = 0,
    t_u8: u32 = 0,
    t_u16: u32 = 0,
    t_i16: u32 = 0,
    t_u32: u32 = 0,
    t_i32: u32 = 0,
    t_u64: u32 = 0,
    t_f16: u32 = 0,
    t_bf16: u32 = 0,
    t_f32: u32 = 0,
    t_fn_void: u32 = 0,

    push_var_id: u32 = 0,
    push_ptr_u64_ty: u32 = 0,

    vec_types: std.AutoHashMapUnmanaged(VecKey, u32) = .empty,
    arr_types: std.AutoHashMapUnmanaged(ArrKey, u32) = .empty,
    ptr_types: std.AutoHashMapUnmanaged(PtrKey, u32) = .empty,
    const_map: std.AutoHashMapUnmanaged(ConstKey, u32) = .empty,
    const_null_map: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    const_true_id: u32 = 0,
    const_false_id: u32 = 0,
    builtin_vars: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    psb_wraps: std.AutoHashMapUnmanaged(u32, PsbWrap) = .empty,
    psb_arr_wraps: std.AutoHashMapUnmanaged(PsbArrKey, PsbArrWrap) = .empty,
    wg_elem_types: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    coop_mat_types: std.AutoHashMapUnmanaged(CoopMatKey, u32) = .empty,
    coop_mat_elem: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    pub fn init(a: std.mem.Allocator, lx: u32, ly: u32, lz: u32) Builder {
        var b = Builder{
            .a = a,
            .local_size = .{ lx, ly, lz },
        };
        b.glsl_ext_id = b.allocId();
        b.main_fn_id = b.allocId();
        b.entry_lbl_id = b.allocId();
        b.addCap(Cap.shader);
        b.addCap(Cap.int64);
        b.addCap(Cap.vulkan_memory_model);
        b.addCap(Cap.physical_storage_buffer_addresses);
        b.addExt("SPV_KHR_physical_storage_buffer");
        b.addExt("SPV_KHR_vulkan_memory_model");
        return b;
    }

    pub fn deinit(self: *Builder) void {
        self.caps.deinit(self.a);
        self.exts.deinit(self.a);
        self.entry_interface.deinit(self.a);
        self.annotations.deinit(self.a);
        self.types_globals.deinit(self.a);
        self.entry_vars.deinit(self.a);
        self.body.deinit(self.a);
        self.vec_types.deinit(self.a);
        self.arr_types.deinit(self.a);
        self.ptr_types.deinit(self.a);
        self.const_map.deinit(self.a);
        self.const_null_map.deinit(self.a);
        self.builtin_vars.deinit(self.a);
        self.psb_wraps.deinit(self.a);
        self.psb_arr_wraps.deinit(self.a);
        self.wg_elem_types.deinit(self.a);
        self.coop_mat_types.deinit(self.a);
        self.coop_mat_elem.deinit(self.a);
    }

    pub fn allocId(self: *Builder) u32 {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    pub fn addCap(self: *Builder, cap: u32) void {
        for (self.caps.items) |c| {
            if (c == cap) return;
        }
        self.caps.append(self.a, cap) catch {
            self.oom = true;
        };
    }

    pub fn addExt(self: *Builder, ext: []const u8) void {
        for (self.exts.items) |e| {
            if (std.mem.eql(u8, e, ext)) return;
        }
        self.exts.append(self.a, ext) catch {
            self.oom = true;
        };
    }

    fn addInterface(self: *Builder, var_id: u32) void {
        for (self.entry_interface.items) |v| {
            if (v == var_id) return;
        }
        self.entry_interface.append(self.a, var_id) catch {
            self.oom = true;
        };
    }

    fn emitInst(self: *Builder, list: *std.ArrayList(u32), op: u16, ops: []const u32) void {
        if (self.oom) return;
        const wc: u32 = @intCast(1 + ops.len);
        list.append(self.a, (wc << 16) | @as(u32, op)) catch {
            self.oom = true;
            return;
        };
        list.appendSlice(self.a, ops) catch {
            self.oom = true;
        };
    }

    fn emitInstStr(list: *std.ArrayList(u32), a: std.mem.Allocator, op: u16, prefix: []const u32, str: []const u8, suffix: []const u32) !void {
        const str_words = (str.len + 4) / 4;
        const wc: u32 = @intCast(1 + prefix.len + str_words + suffix.len);
        try list.append(a, (wc << 16) | @as(u32, op));
        try list.appendSlice(a, prefix);
        var w_idx: usize = 0;
        while (w_idx < str_words) : (w_idx += 1) {
            var word: u32 = 0;
            var byte_i: usize = 0;
            while (byte_i < 4) : (byte_i += 1) {
                const pos = w_idx * 4 + byte_i;
                const ch: u32 = if (pos < str.len) str[pos] else 0;
                word |= ch << @intCast(byte_i * 8);
            }
            try list.append(a, word);
        }
        try list.appendSlice(a, suffix);
    }

    fn decorate(self: *Builder, target: u32, dec: u32, extra: []const u32) void {
        var buf: [6]u32 = undefined;
        buf[0] = target;
        buf[1] = dec;
        @memcpy(buf[2 .. 2 + extra.len], extra);
        self.emitInst(&self.annotations, Op.decorate, buf[0 .. 2 + extra.len]);
    }

    fn memberDecorate(self: *Builder, struct_ty: u32, member: u32, dec: u32, extra: []const u32) void {
        var buf: [6]u32 = undefined;
        buf[0] = struct_ty;
        buf[1] = member;
        buf[2] = dec;
        @memcpy(buf[3 .. 3 + extra.len], extra);
        self.emitInst(&self.annotations, Op.member_decorate, buf[0 .. 3 + extra.len]);
    }

    pub fn typeVoid(self: *Builder) u32 {
        if (self.t_void == 0) {
            self.t_void = self.allocId();
            self.emitInst(&self.types_globals, Op.type_void, &.{self.t_void});
        }
        return self.t_void;
    }

    pub fn typeBool(self: *Builder) u32 {
        if (self.t_bool == 0) {
            self.t_bool = self.allocId();
            self.emitInst(&self.types_globals, Op.type_bool, &.{self.t_bool});
        }
        return self.t_bool;
    }

    pub fn typeU8(self: *Builder) u32 {
        if (self.t_u8 == 0) {
            self.addCap(Cap.int8);
            self.t_u8 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u8, 8, 0 });
        }
        return self.t_u8;
    }

    pub fn typeU16(self: *Builder) u32 {
        if (self.t_u16 == 0) {
            self.addCap(Cap.int16);
            self.t_u16 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u16, 16, 0 });
        }
        return self.t_u16;
    }

    pub fn typeI16(self: *Builder) u32 {
        if (self.t_i16 == 0) {
            self.addCap(Cap.int16);
            self.t_i16 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_i16, 16, 1 });
        }
        return self.t_i16;
    }

    pub fn typeU32(self: *Builder) u32 {
        if (self.t_u32 == 0) {
            self.t_u32 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u32, 32, 0 });
        }
        return self.t_u32;
    }

    pub fn typeI32(self: *Builder) u32 {
        if (self.t_i32 == 0) {
            self.t_i32 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_i32, 32, 1 });
        }
        return self.t_i32;
    }

    pub fn typeU64(self: *Builder) u32 {
        if (self.t_u64 == 0) {
            self.t_u64 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u64, 64, 0 });
        }
        return self.t_u64;
    }

    pub fn typeF16(self: *Builder) u32 {
        if (self.t_f16 == 0) {
            self.addCap(Cap.float16);
            self.t_f16 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_f16, 16 });
        }
        return self.t_f16;
    }

    pub fn typeBf16(self: *Builder) u32 {
        if (self.t_bf16 == 0) {
            self.addCap(Cap.bfloat16_type_khr);
            self.addExt("SPV_KHR_bfloat16");
            self.t_bf16 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_bf16, 16, 0 });
        }
        return self.t_bf16;
    }

    pub fn typeF32(self: *Builder) u32 {
        if (self.t_f32 == 0) {
            self.t_f32 = self.allocId();
            self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_f32, 32 });
        }
        return self.t_f32;
    }

    pub fn typeVec(self: *Builder, elem_ty: u32, count: u32) u32 {
        const key = VecKey{ .elem_ty = elem_ty, .count = count };
        if (self.vec_types.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.type_vector, &.{ id, elem_ty, count });
        self.vec_types.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn typeV2F32(self: *Builder) u32 {
        return self.typeVec(self.typeF32(), 2);
    }

    pub fn typeV4F32(self: *Builder) u32 {
        return self.typeVec(self.typeF32(), 4);
    }

    pub fn typeV2U32(self: *Builder) u32 {
        return self.typeVec(self.typeU32(), 2);
    }

    pub fn typeV3U32(self: *Builder) u32 {
        return self.typeVec(self.typeU32(), 3);
    }

    pub fn typeV4U32(self: *Builder) u32 {
        return self.typeVec(self.typeU32(), 4);
    }

    pub fn typeV2F16(self: *Builder) u32 {
        return self.typeVec(self.typeF16(), 2);
    }

    pub fn typeV4F16(self: *Builder) u32 {
        return self.typeVec(self.typeF16(), 4);
    }

    pub fn typeV2Bf16(self: *Builder) u32 {
        return self.typeVec(self.typeBf16(), 2);
    }

    pub fn typeArray(self: *Builder, elem_ty: u32, count: u32) u32 {
        return self.typeArrayStrided(elem_ty, count, 0);
    }

    pub fn typeArrayStrided(self: *Builder, elem_ty: u32, count: u32, stride: u32) u32 {
        const key = ArrKey{ .elem_ty = elem_ty, .count = count, .stride = stride };
        if (self.arr_types.get(key)) |id| return id;
        const c_len = self.constU32(count);
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.type_array, &.{ id, elem_ty, c_len });
        if (stride != 0) self.decorate(id, Decoration.array_stride, &.{stride});
        self.arr_types.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn typePointer(self: *Builder, sc: u32, pointee_ty: u32) u32 {
        const key = PtrKey{ .sc = sc, .pointee_ty = pointee_ty };
        if (self.ptr_types.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.type_pointer, &.{ id, sc, pointee_ty });
        self.ptr_types.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    fn typeFunctionVoid(self: *Builder) u32 {
        if (self.t_fn_void == 0) {
            const tv = self.typeVoid();
            self.t_fn_void = self.allocId();
            self.emitInst(&self.types_globals, Op.type_function, &.{ self.t_fn_void, tv });
        }
        return self.t_fn_void;
    }

    pub fn typeCoopMat(self: *Builder, elem_ty: u32, scope: u32, rows: u32, cols: u32, use: u32) u32 {
        const key = CoopMatKey{ .elem_ty = elem_ty, .scope = scope, .rows = rows, .cols = cols, .use = use };
        if (self.coop_mat_types.get(key)) |id| return id;
        self.addCap(Cap.cooperative_matrix_khr);
        self.addExt("SPV_KHR_cooperative_matrix");
        if (elem_ty != 0 and elem_ty == self.t_bf16) {
            self.addCap(Cap.bfloat16_coop_mat_khr);
            self.addExt("SPV_KHR_bfloat16");
        }
        const c_scope = self.constU32(scope);
        const c_rows = self.constU32(rows);
        const c_cols = self.constU32(cols);
        const c_use = self.constU32(use);
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.type_coop_mat_khr, &.{ id, elem_ty, c_scope, c_rows, c_cols, c_use });
        self.coop_mat_types.put(self.a, key, id) catch {
            self.oom = true;
        };
        self.coop_mat_elem.put(self.a, id, elem_ty) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constBool(self: *Builder, v: bool) u32 {
        if (v) {
            if (self.const_true_id == 0) {
                const tb = self.typeBool();
                self.const_true_id = self.allocId();
                self.emitInst(&self.types_globals, Op.constant_true, &.{ tb, self.const_true_id });
            }
            return self.const_true_id;
        } else {
            if (self.const_false_id == 0) {
                const tb = self.typeBool();
                self.const_false_id = self.allocId();
                self.emitInst(&self.types_globals, Op.constant_false, &.{ tb, self.const_false_id });
            }
            return self.const_false_id;
        }
    }

    pub fn constU8(self: *Builder, v: u8) u32 {
        const ty = self.typeU8();
        const key = ConstKey{ .ty = ty, .bits = v };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, v) });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constU16(self: *Builder, v: u16) u32 {
        const ty = self.typeU16();
        const key = ConstKey{ .ty = ty, .bits = v };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, v) });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constU32(self: *Builder, v: u32) u32 {
        const ty = self.typeU32();
        const key = ConstKey{ .ty = ty, .bits = v };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, v });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constI32(self: *Builder, v: i32) u32 {
        const ty = self.typeI32();
        const bits: u32 = @bitCast(v);
        const key = ConstKey{ .ty = ty, .bits = bits };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, bits });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constU64(self: *Builder, v: u64) u32 {
        const ty = self.typeU64();
        const key = ConstKey{ .ty = ty, .bits = v };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        const lo: u32 = @truncate(v);
        const hi: u32 = @truncate(v >> 32);
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, lo, hi });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constF16Bits(self: *Builder, bits: u16) u32 {
        const ty = self.typeF16();
        const key = ConstKey{ .ty = ty, .bits = bits };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, bits) });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constF16(self: *Builder, v: f16) u32 {
        return self.constF16Bits(@bitCast(v));
    }

    pub fn constF32(self: *Builder, v: f32) u32 {
        const ty = self.typeF32();
        const bits: u32 = @bitCast(v);
        const key = ConstKey{ .ty = ty, .bits = bits };
        if (self.const_map.get(key)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, bits });
        self.const_map.put(self.a, key, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constNull(self: *Builder, ty: u32) u32 {
        if (self.const_null_map.get(ty)) |id| return id;
        const id = self.allocId();
        self.emitInst(&self.types_globals, Op.constant_null, &.{ ty, id });
        self.const_null_map.put(self.a, ty, id) catch {
            self.oom = true;
        };
        return id;
    }

    pub fn constComposite(self: *Builder, ty: u32, elems: []const u32) u32 {
        const id = self.allocId();
        var buf: [18]u32 = undefined;
        std.debug.assert(elems.len <= 16);
        buf[0] = ty;
        buf[1] = id;
        @memcpy(buf[2 .. 2 + elems.len], elems);
        self.emitInst(&self.types_globals, Op.constant_composite, buf[0 .. 2 + elems.len]);
        return id;
    }

    pub fn coopMatConstantZero(self: *Builder, mat_ty: u32) u32 {
        const elem_ty = self.coop_mat_elem.get(mat_ty) orelse self.typeF32();
        const zero_scalar = if (elem_ty == self.t_f16)
            self.constF16Bits(0)
        else if (elem_ty != 0 and elem_ty == self.t_bf16)
            self.constNull(self.t_bf16)
        else if (elem_ty == self.t_i32)
            self.constI32(0)
        else if (elem_ty == self.t_u32)
            self.constU32(0)
        else
            self.constF32(0.0);
        return self.constComposite(mat_ty, &.{zero_scalar});
    }

    fn ensurePushConstants(self: *Builder) void {
        if (self.push_var_id != 0) return;
        const tu64 = self.typeU64();
        const arr_ty = self.typeArrayStrided(tu64, 16, 8);
        const st_ty = self.allocId();
        self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, arr_ty });
        self.decorate(st_ty, Decoration.block, &.{});
        self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
        const ptr_st = self.typePointer(StorageClass.push_constant, st_ty);
        self.push_ptr_u64_ty = self.typePointer(StorageClass.push_constant, tu64);
        self.push_var_id = self.allocId();
        self.emitInst(&self.types_globals, Op.variable, &.{ ptr_st, self.push_var_id, StorageClass.push_constant });
        self.addInterface(self.push_var_id);
    }

    pub fn loadSlot(self: *Builder, slot_idx: u32) u32 {
        self.ensurePushConstants();
        const c0 = self.constI32(0);
        const ci = self.constU32(slot_idx);
        const ptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ self.push_ptr_u64_ty, ptr, self.push_var_id, c0, ci });
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ self.typeU64(), val, ptr });
        return val;
    }

    pub fn loadSlotU32Lo(self: *Builder, slot_idx: u32) u32 {
        return self.uConvert(self.typeU32(), self.loadSlot(slot_idx));
    }

    pub fn loadSlotU32Hi(self: *Builder, slot_idx: u32) u32 {
        const s = self.loadSlot(slot_idx);
        const shifted = self.shrU(self.typeU64(), s, self.constU64(32));
        return self.uConvert(self.typeU32(), shifted);
    }

    pub fn loadSlotF32Lo(self: *Builder, slot_idx: u32) u32 {
        return self.bitcast(self.typeF32(), self.loadSlotU32Lo(slot_idx));
    }

    pub fn loadSlotF32Hi(self: *Builder, slot_idx: u32) u32 {
        return self.bitcast(self.typeF32(), self.loadSlotU32Hi(slot_idx));
    }

    fn ensureBuiltin(self: *Builder, builtin_id: u32, val_ty: u32) u32 {
        if (self.builtin_vars.get(builtin_id)) |v| return v;
        if (builtin_id == BuiltIn.subgroup_size or builtin_id == BuiltIn.subgroup_id or builtin_id == BuiltIn.subgroup_local_invocation_id or builtin_id == BuiltIn.num_subgroups) {
            self.addCap(Cap.group_non_uniform);
        }
        const ptr_ty = self.typePointer(StorageClass.input, val_ty);
        const var_id = self.allocId();
        self.emitInst(&self.types_globals, Op.variable, &.{ ptr_ty, var_id, StorageClass.input });
        self.decorate(var_id, Decoration.built_in, &.{builtin_id});
        self.addInterface(var_id);
        self.builtin_vars.put(self.a, builtin_id, var_id) catch {
            self.oom = true;
        };
        return var_id;
    }

    fn loadBuiltinVecComp(self: *Builder, builtin_id: u32, comp: u32) u32 {
        const v3 = self.typeV3U32();
        const var_id = self.ensureBuiltin(builtin_id, v3);
        const ptr_u32 = self.typePointer(StorageClass.input, self.typeU32());
        const c_idx = self.constU32(comp);
        const ptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ ptr_u32, ptr, var_id, c_idx });
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ self.typeU32(), val, ptr });
        return val;
    }

    fn loadBuiltinU32(self: *Builder, builtin_id: u32) u32 {
        const tu32 = self.typeU32();
        const var_id = self.ensureBuiltin(builtin_id, tu32);
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ tu32, val, var_id });
        return val;
    }

    pub fn workgroupId(self: *Builder) u32 {
        const v3 = self.typeV3U32();
        const var_id = self.ensureBuiltin(BuiltIn.workgroup_id, v3);
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
        return val;
    }

    pub fn workgroupIdX(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 0);
    }

    pub fn workgroupIdY(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 1);
    }

    pub fn workgroupIdZ(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 2);
    }

    pub fn localInvocationId(self: *Builder) u32 {
        const v3 = self.typeV3U32();
        const var_id = self.ensureBuiltin(BuiltIn.local_invocation_id, v3);
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
        return val;
    }

    pub fn localIdX(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 0);
    }

    pub fn localIdY(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 1);
    }

    pub fn localIdZ(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 2);
    }

    pub fn globalInvocationId(self: *Builder) u32 {
        const v3 = self.typeV3U32();
        const var_id = self.ensureBuiltin(BuiltIn.global_invocation_id, v3);
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
        return val;
    }

    pub fn globalIdX(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 0);
    }

    pub fn globalIdY(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 1);
    }

    pub fn globalIdZ(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 2);
    }

    pub fn localInvocationIndex(self: *Builder) u32 {
        return self.loadBuiltinU32(BuiltIn.local_invocation_index);
    }

    pub fn numWorkgroupsX(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 0);
    }

    pub fn numWorkgroupsY(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 1);
    }

    pub fn numWorkgroupsZ(self: *Builder) u32 {
        return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 2);
    }

    pub fn subgroupSize(self: *Builder) u32 {
        return self.loadBuiltinU32(BuiltIn.subgroup_size);
    }

    pub fn subgroupId(self: *Builder) u32 {
        return self.loadBuiltinU32(BuiltIn.subgroup_id);
    }

    pub fn subgroupLocalId(self: *Builder) u32 {
        return self.loadBuiltinU32(BuiltIn.subgroup_local_invocation_id);
    }

    // PhysicalStorageBuffer wrapper struct cache for aligned raw 64-bit pointer loads/stores
    fn ensurePsbWrap(self: *Builder, elem_ty: u32) PsbWrap {
        if (self.psb_wraps.get(elem_ty)) |w| return w;
        if (elem_ty == self.t_f16 or (elem_ty != 0 and elem_ty == self.t_bf16) or elem_ty == self.t_u16 or elem_ty == self.t_i16) {
            self.addCap(Cap.storage_buffer_16bit_access);
            self.addExt("SPV_KHR_16bit_storage");
        } else if (elem_ty == self.t_u8) {
            self.addCap(Cap.storage_buffer_8bit_access);
            self.addExt("SPV_KHR_8bit_storage");
        }
        const st_ty = self.allocId();
        self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, elem_ty });
        self.decorate(st_ty, Decoration.block, &.{});
        self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
        const ptr_st = self.typePointer(StorageClass.physical_storage_buffer, st_ty);
        const ptr_el = self.typePointer(StorageClass.physical_storage_buffer, elem_ty);
        const w = PsbWrap{ .struct_ty = st_ty, .ptr_struct_ty = ptr_st, .ptr_elem_ty = ptr_el };
        self.psb_wraps.put(self.a, elem_ty, w) catch {
            self.oom = true;
        };
        return w;
    }

    pub fn psbArrayElemPtr(self: *Builder, elem_ty: u32, elem_stride_bytes: u32, base_addr_u64: u32, elem_idx_u32: u32) u32 {
        const key = PsbArrKey{ .elem_ty = elem_ty, .stride = elem_stride_bytes };
        const w = self.psb_arr_wraps.get(key) orelse blk: {
            if (elem_ty == self.t_f16 or (elem_ty != 0 and elem_ty == self.t_bf16) or elem_ty == self.t_u16 or elem_ty == self.t_i16) {
                self.addCap(Cap.storage_buffer_16bit_access);
                self.addExt("SPV_KHR_16bit_storage");
            }
            const rarr_ty = self.allocId();
            self.emitInst(&self.types_globals, Op.type_runtime_array, &.{ rarr_ty, elem_ty });
            self.decorate(rarr_ty, Decoration.array_stride, &.{elem_stride_bytes});
            const st_ty = self.allocId();
            self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, rarr_ty });
            self.decorate(st_ty, Decoration.block, &.{});
            self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
            const ptr_st = self.typePointer(StorageClass.physical_storage_buffer, st_ty);
            const ptr_el = self.typePointer(StorageClass.physical_storage_buffer, elem_ty);
            const nw = PsbArrWrap{ .struct_ty = st_ty, .ptr_struct_ty = ptr_st, .ptr_elem_ty = ptr_el };
            self.psb_arr_wraps.put(self.a, key, nw) catch {
                self.oom = true;
            };
            break :blk nw;
        };
        const sptr = self.allocId();
        self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, base_addr_u64 });
        const c0 = self.constI32(0);
        const fptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0, elem_idx_u32 });
        return fptr;
    }

    pub fn loadPsbEx(self: *Builder, elem_ty: u32, addr_u64: u32, alignment: u32, comptime nontemporal: bool) u32 {
        const w = self.ensurePsbWrap(elem_ty);
        const sptr = self.allocId();
        self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
        const c0 = self.constI32(0);
        const fptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
        const val = self.allocId();
        const base_ops: u32 = MemoryOperands.aligned | MemoryOperands.non_private_pointer;
        const mem_ops: u32 = if (nontemporal) (base_ops | MemoryOperands.nontemporal) else base_ops;
        self.emitInst(&self.body, Op.load, &.{ elem_ty, val, fptr, mem_ops, alignment });
        return val;
    }

    pub fn loadPsb(self: *Builder, elem_ty: u32, addr_u64: u32, alignment: u32) u32 {
        return self.loadPsbEx(elem_ty, addr_u64, alignment, false);
    }

    pub fn loadU32Nt(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsbEx(self.typeU32(), addr_u64, 4, true);
    }

    pub fn loadV2U32Nt(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsbEx(self.typeV2U32(), addr_u64, 8, true);
    }

    pub fn loadV4U32Nt(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsbEx(self.typeV4U32(), addr_u64, 16, true);
    }

    pub fn loadV4U32ANt(self: *Builder, addr_u64: u32, alignment: u32) u32 {
        return self.loadPsbEx(self.typeV4U32(), addr_u64, alignment, true);
    }

    pub fn storePsb(self: *Builder, elem_ty: u32, addr_u64: u32, val: u32, alignment: u32) void {
        const w = self.ensurePsbWrap(elem_ty);
        const sptr = self.allocId();
        self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
        const c0 = self.constI32(0);
        const fptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
        self.emitInst(&self.body, Op.store, &.{ fptr, val, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
    }

    pub fn loadU8(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeU8(), addr_u64, 1);
    }

    pub fn storeU8(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeU8(), addr_u64, val, 1);
    }

    pub fn loadU16(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeU16(), addr_u64, 2);
    }

    pub fn storeU16(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeU16(), addr_u64, val, 2);
    }

    pub fn loadF16(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeF16(), addr_u64, 2);
    }

    pub fn storeF16(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeF16(), addr_u64, val, 2);
    }

    pub fn loadU32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeU32(), addr_u64, 4);
    }

    pub fn storeU32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeU32(), addr_u64, val, 4);
    }

    pub fn loadI32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeI32(), addr_u64, 4);
    }

    pub fn storeI32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeI32(), addr_u64, val, 4);
    }

    pub fn loadF32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeF32(), addr_u64, 4);
    }

    pub fn storeF32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeF32(), addr_u64, val, 4);
    }

    pub fn atomicFAddF32(self: *Builder, addr_u64: u32, val_f32: u32) void {
        self.addCap(Cap.atomic_float32_add_ext);
        self.addCap(Cap.vulkan_memory_model_device_scope);
        self.addExt("SPV_EXT_shader_atomic_float_add");
        const tf32 = self.typeF32();
        const w = self.ensurePsbWrap(tf32);
        const sptr = self.allocId();
        self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
        const c0 = self.constI32(0);
        const fptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
        const res = self.allocId();
        const scope = self.constU32(Scope.device);
        const sem = self.constU32(MemorySemantics.none);
        self.emitInst(&self.body, Op.atomic_f_add_ext, &.{ tf32, res, fptr, scope, sem, val_f32 });
    }

    pub fn loadU64(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeU64(), addr_u64, 8);
    }

    pub fn storeU64(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeU64(), addr_u64, val, 8);
    }

    pub fn loadV2U32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeV2U32(), addr_u64, 8);
    }

    pub fn storeV2U32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeV2U32(), addr_u64, val, 8);
    }

    pub fn loadV2F32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeV2F32(), addr_u64, 8);
    }

    pub fn storeV2F32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeV2F32(), addr_u64, val, 8);
    }

    pub fn loadV4U32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeV4U32(), addr_u64, 16);
    }

    pub fn storeV4U32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeV4U32(), addr_u64, val, 16);
    }

    pub fn loadV4F32(self: *Builder, addr_u64: u32) u32 {
        return self.loadPsb(self.typeV4F32(), addr_u64, 16);
    }

    pub fn storeV4F32(self: *Builder, addr_u64: u32, val: u32) void {
        self.storePsb(self.typeV4F32(), addr_u64, val, 16);
    }

    pub fn loadV4U32A(self: *Builder, addr_u64: u32, alignment: u32) u32 {
        return self.loadPsb(self.typeV4U32(), addr_u64, alignment);
    }

    pub fn loadV4F32A(self: *Builder, addr_u64: u32, alignment: u32) u32 {
        return self.loadPsb(self.typeV4F32(), addr_u64, alignment);
    }

    pub fn storeV4F32A(self: *Builder, addr_u64: u32, val: u32, alignment: u32) void {
        self.storePsb(self.typeV4F32(), addr_u64, val, alignment);
    }

    pub fn loadF16AsF32(self: *Builder, addr_u64: u32) u32 {
        return self.fConvert(self.typeF32(), self.loadF16(addr_u64));
    }

    pub fn loadBf16AsF32(self: *Builder, addr_u64: u32) u32 {
        return self.bf16ToF32(self.loadU16(addr_u64));
    }

    pub fn storeF32AsF16(self: *Builder, addr_u64: u32, val_f32: u32) void {
        self.storeF16(addr_u64, self.fConvert(self.typeF16(), val_f32));
    }

    pub fn storeF32AsBf16(self: *Builder, addr_u64: u32, val_f32: u32) void {
        self.storeU16(addr_u64, self.f32ToBf16(val_f32));
    }

    pub fn bf16ToF32(self: *Builder, u16_id: u32) u32 {
        const u = self.uConvert(self.typeU32(), u16_id);
        const s = self.shl(self.typeU32(), u, self.constU32(16));
        return self.bitcast(self.typeF32(), s);
    }

    pub fn bf16FromU32Lo(self: *Builder, u32_id: u32) u32 {
        const s = self.shl(self.typeU32(), u32_id, self.constU32(16));
        return self.bitcast(self.typeF32(), s);
    }

    pub fn bf16FromU32Hi(self: *Builder, u32_id: u32) u32 {
        const m = self.bitAnd(self.typeU32(), u32_id, self.constU32(0xFFFF0000));
        return self.bitcast(self.typeF32(), m);
    }

    pub fn f32ToBf16(self: *Builder, f32_id: u32) u32 {
        const tu32 = self.typeU32();
        const bits = self.bitcast(tu32, f32_id);
        const shifted_lsb = self.shrU(tu32, bits, self.constU32(16));
        const lsb = self.bitAnd(tu32, shifted_lsb, self.constU32(1));
        const bias = self.iadd(tu32, self.constU32(0x7FFF), lsb);
        const rounded = self.iadd(tu32, bits, bias);
        const hi = self.shrU(tu32, rounded, self.constU32(16));
        return self.uConvert(self.typeU16(), hi);
    }

    pub fn unpackF16Pair(self: *Builder, u32_id: u32) u32 {
        return self.extInst(self.typeV2F32(), Glsl.unpack_half_2x16, &.{u32_id});
    }

    pub fn packF16Pair(self: *Builder, v2f32_id: u32) u32 {
        return self.extInst(self.typeU32(), Glsl.pack_half_2x16, &.{v2f32_id});
    }

    // 64-bit byte address arithmetic helpers
    pub fn u32ToU64(self: *Builder, v_u32: u32) u32 {
        return self.uConvert(self.typeU64(), v_u32);
    }

    pub fn u64ToU32(self: *Builder, v_u64: u32) u32 {
        return self.uConvert(self.typeU32(), v_u64);
    }

    pub fn addU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
        return self.iadd(self.typeU64(), a_u64, b_u64);
    }

    pub fn subU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
        return self.isub(self.typeU64(), a_u64, b_u64);
    }

    pub fn mulU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
        return self.imul(self.typeU64(), a_u64, b_u64);
    }

    pub fn shlU64(self: *Builder, a_u64: u32, shift: u32) u32 {
        return self.shl(self.typeU64(), a_u64, self.constU64(shift));
    }

    pub fn addrOff(self: *Builder, base_u64: u32, byte_off_u64: u32) u32 {
        return self.addU64(base_u64, byte_off_u64);
    }

    pub fn addrOffU32(self: *Builder, base_u64: u32, byte_off_u32: u32) u32 {
        return self.addU64(base_u64, self.u32ToU64(byte_off_u32));
    }

    pub fn addrElem(self: *Builder, base_u64: u32, elem_idx_u32: u32, elem_shift: u32) u32 {
        const idx64 = self.u32ToU64(elem_idx_u32);
        const off = if (elem_shift == 0) idx64 else self.shlU64(idx64, elem_shift);
        return self.addU64(base_u64, off);
    }

    pub fn addrU8(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
        return self.addrElem(base_u64, idx_u32, 0);
    }

    pub fn addrU16(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
        return self.addrElem(base_u64, idx_u32, 1);
    }

    pub fn addrF16(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
        return self.addrElem(base_u64, idx_u32, 1);
    }

    pub fn addrU32(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
        return self.addrElem(base_u64, idx_u32, 2);
    }

    pub fn addrF32(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
        return self.addrElem(base_u64, idx_u32, 2);
    }

    pub fn addrV4(self: *Builder, base_u64: u32, vec_idx_u32: u32) u32 {
        return self.addrElem(base_u64, vec_idx_u32, 4);
    }

    pub fn addr2D(self: *Builder, base_u64: u32, row_u32: u32, stride_u32: u32, col_u32: u32, elem_shift: u32) u32 {
        const r64 = self.u32ToU64(row_u32);
        const s64 = self.u32ToU64(stride_u32);
        const c64 = self.u32ToU64(col_u32);
        const elem_idx = self.addU64(self.mulU64(r64, s64), c64);
        const off = if (elem_shift == 0) elem_idx else self.shlU64(elem_idx, elem_shift);
        return self.addU64(base_u64, off);
    }

    // Workgroup LDS arrays and synchronization
    pub fn declareWorkgroupArray(self: *Builder, elem_ty: u32, count: u32) u32 {
        const arr_ty = self.typeArray(elem_ty, count);
        const ptr_arr = self.typePointer(StorageClass.workgroup, arr_ty);
        const var_id = self.allocId();
        self.emitInst(&self.types_globals, Op.variable, &.{ ptr_arr, var_id, StorageClass.workgroup });
        self.addInterface(var_id);
        self.wg_elem_types.put(self.a, var_id, elem_ty) catch {
            self.oom = true;
        };
        return var_id;
    }

    pub fn workgroupElemPtr(self: *Builder, arr_var: u32, idx_u32: u32) u32 {
        const elem_ty = self.wg_elem_types.get(arr_var) orelse self.typeF32();
        const ptr_elem = self.typePointer(StorageClass.workgroup, elem_ty);
        const ptr = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ ptr_elem, ptr, arr_var, idx_u32 });
        return ptr;
    }

    pub fn loadWorkgroup(self: *Builder, arr_var: u32, idx_u32: u32) u32 {
        const elem_ty = self.wg_elem_types.get(arr_var) orelse self.typeF32();
        const ptr = self.workgroupElemPtr(arr_var, idx_u32);
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ elem_ty, val, ptr, MemoryOperands.non_private_pointer });
        return val;
    }

    pub fn storeWorkgroup(self: *Builder, arr_var: u32, idx_u32: u32, val: u32) void {
        const ptr = self.workgroupElemPtr(arr_var, idx_u32);
        self.emitInst(&self.body, Op.store, &.{ ptr, val, MemoryOperands.non_private_pointer });
    }

    pub fn workgroupBarrier(self: *Builder) void {
        const sc_wg = self.constU32(Scope.workgroup);
        const sem = self.constU32(MemorySemantics.acquire_release | MemorySemantics.workgroup_memory);
        self.emitInst(&self.body, Op.control_barrier, &.{ sc_wg, sc_wg, sem });
    }

    pub fn subgroupBarrier(self: *Builder) void {
        self.addCap(Cap.group_non_uniform);
        const sc_sg = self.constU32(Scope.subgroup);
        const sem = self.constU32(MemorySemantics.acquire_release | MemorySemantics.workgroup_memory);
        self.emitInst(&self.body, Op.control_barrier, &.{ sc_sg, sc_sg, sem });
    }

    // Function-scope local variables emitted at the top of the entry block
    pub fn declVar(self: *Builder, ty: u32) u32 {
        const ptr_ty = self.typePointer(StorageClass.function, ty);
        const var_id = self.allocId();
        self.emitInst(&self.entry_vars, Op.variable, &.{ ptr_ty, var_id, StorageClass.function });
        return var_id;
    }

    pub fn declVarInit(self: *Builder, ty: u32, init_val: u32) u32 {
        const v = self.declVar(ty);
        self.storeVar(v, init_val);
        return v;
    }

    pub fn loadVar(self: *Builder, var_id: u32, ty: u32) u32 {
        const val = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ ty, val, var_id });
        return val;
    }

    pub fn storeVar(self: *Builder, var_id: u32, val: u32) void {
        self.emitInst(&self.body, Op.store, &.{ var_id, val });
    }

    // Structured control flow helpers
    fn emitLabel(self: *Builder, lbl: u32) void {
        self.emitInst(&self.body, Op.label, &.{lbl});
        self.block_terminated = false;
    }

    fn emitBranch(self: *Builder, target: u32) void {
        if (self.block_terminated) return;
        self.emitInst(&self.body, Op.branch, &.{target});
        self.block_terminated = true;
    }

    pub fn ifBegin(self: *Builder, cond_bool: u32) IfBlock {
        const then_lbl = self.allocId();
        const else_lbl = self.allocId();
        const merge_lbl = self.allocId();
        self.emitInst(&self.body, Op.selection_merge, &.{ merge_lbl, 0 });
        self.emitInst(&self.body, Op.branch_conditional, &.{ cond_bool, then_lbl, else_lbl });
        self.emitLabel(then_lbl);
        return .{ .else_lbl = else_lbl, .merge_lbl = merge_lbl, .has_else = false };
    }

    pub fn elseBegin(self: *Builder, blk: *IfBlock) void {
        self.emitBranch(blk.merge_lbl);
        self.emitLabel(blk.else_lbl);
        blk.has_else = true;
    }

    pub fn ifEnd(self: *Builder, blk: IfBlock) void {
        self.emitBranch(blk.merge_lbl);
        if (!blk.has_else) {
            self.emitLabel(blk.else_lbl);
            self.emitBranch(blk.merge_lbl);
        }
        self.emitLabel(blk.merge_lbl);
    }

    pub fn loopBegin(self: *Builder) LoopBlock {
        const lp = LoopBlock{
            .header_lbl = self.allocId(),
            .body_lbl = self.allocId(),
            .continue_lbl = self.allocId(),
            .merge_lbl = self.allocId(),
        };
        self.emitBranch(lp.header_lbl);
        self.emitLabel(lp.header_lbl);
        return lp;
    }

    pub fn loopCond(self: *Builder, lp: LoopBlock, cond_bool: u32) void {
        self.emitInst(&self.body, Op.loop_merge, &.{ lp.merge_lbl, lp.continue_lbl, 0 });
        self.emitInst(&self.body, Op.branch_conditional, &.{ cond_bool, lp.body_lbl, lp.merge_lbl });
        self.emitLabel(lp.body_lbl);
    }

    pub fn loopBody(self: *Builder, lp: LoopBlock) void {
        self.emitInst(&self.body, Op.loop_merge, &.{ lp.merge_lbl, lp.continue_lbl, 0 });
        self.emitBranch(lp.body_lbl);
        self.emitLabel(lp.body_lbl);
    }

    pub fn loopContinue(self: *Builder, lp: LoopBlock) void {
        self.emitBranch(lp.continue_lbl);
        self.emitLabel(lp.continue_lbl);
    }

    pub fn loopEnd(self: *Builder, lp: LoopBlock) void {
        self.emitBranch(lp.header_lbl);
        self.emitLabel(lp.merge_lbl);
    }

    pub fn loopBreak(self: *Builder, lp: LoopBlock) void {
        self.emitBranch(lp.merge_lbl);
    }

    pub fn loopJumpContinue(self: *Builder, lp: LoopBlock) void {
        self.emitBranch(lp.continue_lbl);
    }

    pub fn ret(self: *Builder) void {
        if (self.block_terminated) return;
        self.emitInst(&self.body, Op.ret, &.{});
        self.block_terminated = true;
    }

    // Core unary/binary/ternary emitters
    fn unOp(self: *Builder, op: u16, ty: u32, a: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, op, &.{ ty, id, a });
        return id;
    }

    fn binOp(self: *Builder, op: u16, ty: u32, a: u32, b: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, op, &.{ ty, id, a, b });
        return id;
    }

    pub fn extInst(self: *Builder, res_ty: u32, glsl_op: u32, args: []const u32) u32 {
        const id = self.allocId();
        var buf: [10]u32 = undefined;
        std.debug.assert(args.len <= 6);
        buf[0] = res_ty;
        buf[1] = id;
        buf[2] = self.glsl_ext_id;
        buf[3] = glsl_op;
        @memcpy(buf[4 .. 4 + args.len], args);
        self.emitInst(&self.body, Op.ext_inst, buf[0 .. 4 + args.len]);
        return id;
    }

    // Floating-point arithmetic
    pub fn fadd(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_add, self.typeF32(), a, b);
    }

    pub fn fsub(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_sub, self.typeF32(), a, b);
    }

    pub fn fmul(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_mul, self.typeF32(), a, b);
    }

    pub fn fdiv(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_div, self.typeF32(), a, b);
    }

    pub fn fneg(self: *Builder, a: u32) u32 {
        return self.unOp(Op.f_negate, self.typeF32(), a);
    }

    pub fn faddT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.f_add, ty, a, b);
    }

    pub fn fsubT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.f_sub, ty, a, b);
    }

    pub fn fmulT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.f_mul, ty, a, b);
    }

    pub fn fdivT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.f_div, ty, a, b);
    }

    pub fn fnegT(self: *Builder, ty: u32, a: u32) u32 {
        return self.unOp(Op.f_negate, ty, a);
    }

    pub fn dot(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.dot, self.typeF32(), a, b);
    }

    pub fn vecTimesScalar(self: *Builder, vec_ty: u32, vec: u32, scalar: u32) u32 {
        return self.binOp(Op.vec_times_scalar, vec_ty, vec, scalar);
    }

    // Integer arithmetic
    pub fn iadd(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.i_add, ty, a, b);
    }

    pub fn isub(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.i_sub, ty, a, b);
    }

    pub fn imul(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.i_mul, ty, a, b);
    }

    pub fn udiv(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.u_div, ty, a, b);
    }

    pub fn umod(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.u_mod, ty, a, b);
    }

    pub fn sdiv(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.s_div, ty, a, b);
    }

    pub fn srem(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.s_rem, ty, a, b);
    }

    pub fn sneg(self: *Builder, ty: u32, a: u32) u32 {
        return self.unOp(Op.s_negate, ty, a);
    }

    pub fn uadd(self: *Builder, a: u32, b: u32) u32 {
        return self.iadd(self.typeU32(), a, b);
    }

    pub fn usub(self: *Builder, a: u32, b: u32) u32 {
        return self.isub(self.typeU32(), a, b);
    }

    pub fn umul(self: *Builder, a: u32, b: u32) u32 {
        return self.imul(self.typeU32(), a, b);
    }

    pub fn udiv32(self: *Builder, a: u32, b: u32) u32 {
        return self.udiv(self.typeU32(), a, b);
    }

    pub fn umod32(self: *Builder, a: u32, b: u32) u32 {
        return self.umod(self.typeU32(), a, b);
    }

    // Bitwise operations
    pub fn shl(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.shift_left_logical, ty, a, b);
    }

    pub fn shrU(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.shift_right_logical, ty, a, b);
    }

    pub fn shrS(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.shift_right_arithmetic, ty, a, b);
    }

    pub fn bitAnd(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.bitwise_and, ty, a, b);
    }

    pub fn bitOr(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.bitwise_or, ty, a, b);
    }

    pub fn bitXor(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.binOp(Op.bitwise_xor, ty, a, b);
    }

    pub fn bitNot(self: *Builder, ty: u32, a: u32) u32 {
        return self.unOp(Op.bit_not, ty, a);
    }

    pub fn bitFieldUExtract(self: *Builder, ty: u32, base: u32, offset: u32, count: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, Op.bit_field_u_extract, &.{ ty, id, base, offset, count });
        return id;
    }

    pub fn shl32(self: *Builder, a: u32, b: u32) u32 {
        return self.shl(self.typeU32(), a, b);
    }

    pub fn shr32(self: *Builder, a: u32, b: u32) u32 {
        return self.shrU(self.typeU32(), a, b);
    }

    pub fn and32(self: *Builder, a: u32, b: u32) u32 {
        return self.bitAnd(self.typeU32(), a, b);
    }

    pub fn or32(self: *Builder, a: u32, b: u32) u32 {
        return self.bitOr(self.typeU32(), a, b);
    }

    pub fn xor32(self: *Builder, a: u32, b: u32) u32 {
        return self.bitXor(self.typeU32(), a, b);
    }

    // Comparisons and logical operations
    pub fn iEqual(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.i_equal, self.typeBool(), a, b);
    }

    pub fn iNotEqual(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.i_not_equal, self.typeBool(), a, b);
    }

    pub fn uLt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.u_less_than, self.typeBool(), a, b);
    }

    pub fn uLe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.u_less_than_equal, self.typeBool(), a, b);
    }

    pub fn uGt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.u_greater_than, self.typeBool(), a, b);
    }

    pub fn uGe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.u_greater_than_equal, self.typeBool(), a, b);
    }

    pub fn sLt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.s_less_than, self.typeBool(), a, b);
    }

    pub fn sLe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.s_less_than_equal, self.typeBool(), a, b);
    }

    pub fn sGt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.s_greater_than, self.typeBool(), a, b);
    }

    pub fn sGe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.s_greater_than_equal, self.typeBool(), a, b);
    }

    pub fn fEq(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_equal, self.typeBool(), a, b);
    }

    pub fn fNe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_not_equal, self.typeBool(), a, b);
    }

    pub fn fGt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_greater_than, self.typeBool(), a, b);
    }

    pub fn fGe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_greater_than_equal, self.typeBool(), a, b);
    }

    pub fn fLt(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_less_than, self.typeBool(), a, b);
    }

    pub fn fLe(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.f_ord_less_than_equal, self.typeBool(), a, b);
    }

    pub fn logicalAnd(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.logical_and, self.typeBool(), a, b);
    }

    pub fn logicalOr(self: *Builder, a: u32, b: u32) u32 {
        return self.binOp(Op.logical_or, self.typeBool(), a, b);
    }

    pub fn logicalNot(self: *Builder, a: u32) u32 {
        return self.unOp(Op.logical_not, self.typeBool(), a);
    }

    pub fn select(self: *Builder, ty: u32, cond: u32, t_val: u32, f_val: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, Op.select, &.{ ty, id, cond, t_val, f_val });
        return id;
    }

    // Conversions and composites
    pub fn uToF(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.convert_u_to_f, dst_ty, v);
    }

    pub fn sToF(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.convert_s_to_f, dst_ty, v);
    }

    pub fn fToU(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.convert_f_to_u, dst_ty, v);
    }

    pub fn fToS(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.convert_f_to_s, dst_ty, v);
    }

    pub fn bitcast(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.bitcast, dst_ty, v);
    }

    pub fn uConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.u_convert, dst_ty, v);
    }

    pub fn sConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.s_convert, dst_ty, v);
    }

    pub fn fConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
        return self.unOp(Op.f_convert, dst_ty, v);
    }

    pub fn compositeExtract(self: *Builder, res_ty: u32, comp: u32, idx: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, Op.composite_extract, &.{ res_ty, id, comp, idx });
        return id;
    }

    pub fn compositeConstruct(self: *Builder, res_ty: u32, elems: []const u32) u32 {
        const id = self.allocId();
        var buf: [18]u32 = undefined;
        std.debug.assert(elems.len <= 16);
        buf[0] = res_ty;
        buf[1] = id;
        @memcpy(buf[2 .. 2 + elems.len], elems);
        self.emitInst(&self.body, Op.composite_construct, buf[0 .. 2 + elems.len]);
        return id;
    }

    pub fn compositeInsert(self: *Builder, res_ty: u32, obj: u32, comp: u32, idx: u32) u32 {
        const id = self.allocId();
        self.emitInst(&self.body, Op.composite_insert, &.{ res_ty, id, obj, comp, idx });
        return id;
    }

    // GLSL.std.450 math helpers
    pub fn exp(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.exp, &.{x});
    }

    pub fn exp2(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.exp2, &.{x});
    }

    pub fn log(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.log, &.{x});
    }

    pub fn log2(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.log2, &.{x});
    }

    pub fn sqrt(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.sqrt, &.{x});
    }

    pub fn inverseSqrt(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.inverse_sqrt, &.{x});
    }

    pub fn tanh(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.tanh, &.{x});
    }

    pub fn sin(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.sin, &.{x});
    }

    pub fn cos(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.cos, &.{x});
    }

    pub fn fAbs(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.f_abs, &.{x});
    }

    pub fn floor(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.floor, &.{x});
    }

    pub fn ceil(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.ceil, &.{x});
    }

    pub fn roundEven(self: *Builder, x: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.round_even, &.{x});
    }

    pub fn pow(self: *Builder, x: u32, y: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.pow, &.{ x, y });
    }

    pub fn fMax(self: *Builder, a: u32, b: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.f_max, &.{ a, b });
    }

    pub fn fMin(self: *Builder, a: u32, b: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.f_min, &.{ a, b });
    }

    pub fn fma(self: *Builder, a: u32, b: u32, c: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.fma, &.{ a, b, c });
    }

    pub fn fmaT(self: *Builder, ty: u32, a: u32, b: u32, c: u32) u32 {
        return self.extInst(ty, Glsl.fma, &.{ a, b, c });
    }

    pub fn fMaxT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.f_max, &.{ a, b });
    }

    pub fn fMinT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.f_min, &.{ a, b });
    }

    pub fn fClamp(self: *Builder, x: u32, lo: u32, hi: u32) u32 {
        return self.extInst(self.typeF32(), Glsl.f_clamp, &.{ x, lo, hi });
    }

    pub fn sMax(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.s_max, &.{ a, b });
    }

    pub fn sMin(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.s_min, &.{ a, b });
    }

    pub fn uMax(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.u_max, &.{ a, b });
    }

    pub fn uMin(self: *Builder, ty: u32, a: u32, b: u32) u32 {
        return self.extInst(ty, Glsl.u_min, &.{ a, b });
    }

    // GroupNonUniform subgroup operations
    pub fn subgroupFAdd(self: *Builder, val_f32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_f_add, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
        return id;
    }

    pub fn subgroupIAdd(self: *Builder, ty: u32, val: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_i_add, &.{ ty, id, sc, GroupOp.reduce, val });
        return id;
    }

    pub fn subgroupFMax(self: *Builder, val_f32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_f_max, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
        return id;
    }

    pub fn subgroupFMin(self: *Builder, val_f32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_f_min, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
        return id;
    }

    pub fn subgroupUMax(self: *Builder, val_u32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_u_max, &.{ self.typeU32(), id, sc, GroupOp.reduce, val_u32 });
        return id;
    }

    pub fn subgroupUMin(self: *Builder, val_u32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_arithmetic);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_u_min, &.{ self.typeU32(), id, sc, GroupOp.reduce, val_u32 });
        return id;
    }

    pub fn subgroupShuffle(self: *Builder, ty: u32, val: u32, lane_id: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_shuffle);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_shuffle, &.{ ty, id, sc, val, lane_id });
        return id;
    }

    pub fn subgroupShuffleXor(self: *Builder, ty: u32, val: u32, mask_id: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_shuffle);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_shuffle_xor, &.{ ty, id, sc, val, mask_id });
        return id;
    }

    pub fn subgroupShuffleDown(self: *Builder, ty: u32, val: u32, delta_id: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_shuffle_relative);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_shuffle_down, &.{ ty, id, sc, val, delta_id });
        return id;
    }

    pub fn subgroupShuffleUp(self: *Builder, ty: u32, val: u32, delta_id: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_shuffle_relative);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_shuffle_up, &.{ ty, id, sc, val, delta_id });
        return id;
    }

    pub fn subgroupBroadcast(self: *Builder, ty: u32, val: u32, lane_id: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_ballot);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_broadcast, &.{ ty, id, sc, val, lane_id });
        return id;
    }

    pub fn subgroupBroadcastFirst(self: *Builder, ty: u32, val: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_ballot);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_broadcast_first, &.{ ty, id, sc, val });
        return id;
    }

    pub fn subgroupBallot(self: *Builder, pred_bool: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_ballot);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_ballot, &.{ self.typeV4U32(), id, sc, pred_bool });
        return id;
    }

    pub fn subgroupBallotFindLSB(self: *Builder, ballot_v4u32: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_ballot);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_ballot_find_lsb, &.{ self.typeU32(), id, sc, ballot_v4u32 });
        return id;
    }

    pub fn subgroupElect(self: *Builder) u32 {
        self.addCap(Cap.group_non_uniform);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_elect, &.{ self.typeBool(), id, sc });
        return id;
    }

    pub fn subgroupAll(self: *Builder, pred_bool: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_vote);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_all, &.{ self.typeBool(), id, sc, pred_bool });
        return id;
    }

    pub fn subgroupAny(self: *Builder, pred_bool: u32) u32 {
        self.addCap(Cap.group_non_uniform);
        self.addCap(Cap.group_non_uniform_vote);
        const sc = self.constU32(Scope.subgroup);
        const id = self.allocId();
        self.emitInst(&self.body, Op.group_non_uniform_any, &.{ self.typeBool(), id, sc, pred_bool });
        return id;
    }

    // CooperativeMatrixKHR operations
    pub fn coopMatLoad(self: *Builder, mat_ty: u32, ptr: u32, stride_u32: u32, layout: u32) u32 {
        const c_layout = self.constU32(layout);
        const id = self.allocId();
        self.emitInst(&self.body, Op.coop_mat_load_khr, &.{ mat_ty, id, ptr, c_layout, stride_u32, MemoryOperands.non_private_pointer });
        return id;
    }

    pub fn coopMatLoadAligned(self: *Builder, mat_ty: u32, ptr: u32, stride_u32: u32, layout: u32, alignment: u32) u32 {
        const c_layout = self.constU32(layout);
        const id = self.allocId();
        self.emitInst(&self.body, Op.coop_mat_load_khr, &.{ mat_ty, id, ptr, c_layout, stride_u32, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
        return id;
    }

    pub fn coopMatStore(self: *Builder, ptr: u32, obj: u32, stride_u32: u32, layout: u32) void {
        const c_layout = self.constU32(layout);
        self.emitInst(&self.body, Op.coop_mat_store_khr, &.{ ptr, obj, c_layout, stride_u32, MemoryOperands.non_private_pointer });
    }

    pub fn coopMatStoreAligned(self: *Builder, ptr: u32, obj: u32, stride_u32: u32, layout: u32, alignment: u32) void {
        const c_layout = self.constU32(layout);
        self.emitInst(&self.body, Op.coop_mat_store_khr, &.{ ptr, obj, c_layout, stride_u32, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
    }

    pub fn coopMatMulAdd(self: *Builder, res_ty: u32, a: u32, b: u32, c: u32, operands: u32) u32 {
        const id = self.allocId();
        if (operands == 0) {
            self.emitInst(&self.body, Op.coop_mat_mul_add_khr, &.{ res_ty, id, a, b, c });
        } else {
            self.emitInst(&self.body, Op.coop_mat_mul_add_khr, &.{ res_ty, id, a, b, c, operands });
        }
        return id;
    }

    pub fn coopMatElemLoad(self: *Builder, elem_ty: u32, mat_var_id: u32, idx_id: u32) u32 {
        const ptr_ty = self.typePointer(StorageClass.function, elem_ty);
        const ptr_id = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ ptr_ty, ptr_id, mat_var_id, idx_id });
        const val_id = self.allocId();
        self.emitInst(&self.body, Op.load, &.{ elem_ty, val_id, ptr_id });
        return val_id;
    }

    pub fn coopMatElemStore(self: *Builder, elem_ty: u32, mat_var_id: u32, idx_id: u32, val_id: u32) void {
        const ptr_ty = self.typePointer(StorageClass.function, elem_ty);
        const ptr_id = self.allocId();
        self.emitInst(&self.body, Op.access_chain, &.{ ptr_ty, ptr_id, mat_var_id, idx_id });
        self.emitInst(&self.body, Op.store, &.{ ptr_id, val_id });
    }

    // Finalize and assemble the complete SPIR-V binary word stream
    pub fn finish(self: *Builder) ![]u32 {
        if (self.oom) return error.OutOfMemory;
        const tv = self.typeVoid();
        const tfn = self.typeFunctionVoid();
        if (!self.block_terminated) self.ret();
        if (self.oom) return error.OutOfMemory;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.a);

        try out.appendSlice(self.a, &.{ MAGIC, self.version, 0, self.next_id, 0 });

        for (self.caps.items) |cap| {
            try out.appendSlice(self.a, &.{ (2 << 16) | @as(u32, Op.capability), cap });
        }

        for (self.exts.items) |ext| {
            try emitInstStr(&out, self.a, Op.extension, &.{}, ext, &.{});
        }

        try emitInstStr(&out, self.a, Op.ext_inst_import, &.{self.glsl_ext_id}, "GLSL.std.450", &.{});

        try out.appendSlice(self.a, &.{
            (3 << 16) | @as(u32, Op.memory_model),
            AddressingModel.physical_storage_buffer_64,
            MemoryModel.vulkan,
        });

        try emitInstStr(&out, self.a, Op.entry_point, &.{ ExecutionModel.gl_compute, self.main_fn_id }, "main", self.entry_interface.items);

        try out.appendSlice(self.a, &.{
            (6 << 16) | @as(u32, Op.execution_mode),
            self.main_fn_id,
            ExecutionMode.local_size,
            self.local_size[0],
            self.local_size[1],
            self.local_size[2],
        });

        try out.appendSlice(self.a, self.annotations.items);
        try out.appendSlice(self.a, self.types_globals.items);

        try out.appendSlice(self.a, &.{
            (5 << 16) | @as(u32, Op.function),
            tv,
            self.main_fn_id,
            0,
            tfn,
        });
        try out.appendSlice(self.a, &.{ (2 << 16) | @as(u32, Op.label), self.entry_lbl_id });
        try out.appendSlice(self.a, self.entry_vars.items);
        try out.appendSlice(self.a, self.body.items);
        try out.append(self.a, (1 << 16) | @as(u32, Op.function_end));

        return out.toOwnedSlice(self.a);
    }
};

// Structural SPIR-V binary validator for offline testing
pub fn validateModule(words: []const u32) !void {
    if (words.len < 5) return error.InvalidHeader;
    if (words[0] != MAGIC) return error.BadMagic;
    if (words[1] != VERSION_1_5 and words[1] != VERSION_1_6) return error.BadVersion;
    const bound = words[3];
    if (bound < 2) return error.BadBound;
    if (words[4] != 0) return error.BadSchema;

    var pos: usize = 5;
    var section: u8 = 0;
    var in_func = false;
    var in_entry_block = false;
    var seen_non_var_in_entry = false;
    var need_label = false;
    var has_entry = false;
    var has_mem_model = false;

    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc == 0 or pos + wc > words.len) return error.TruncatedInstruction;
        const inst = words[pos .. pos + wc];

        if (!in_func) {
            const target_sec: u8 = switch (op) {
                Op.capability => 1,
                Op.extension => 2,
                Op.ext_inst_import => 3,
                Op.memory_model => blk: {
                    has_mem_model = true;
                    break :blk 4;
                },
                Op.entry_point => blk: {
                    has_entry = true;
                    break :blk 5;
                },
                Op.execution_mode => 6,
                Op.name => 7,
                Op.decorate, Op.member_decorate => 8,
                Op.type_void, Op.type_bool, Op.type_int, Op.type_float, Op.type_vector, Op.type_array, Op.type_runtime_array, Op.type_struct, Op.type_pointer, Op.type_function, Op.type_coop_mat_khr, Op.constant_true, Op.constant_false, Op.constant, Op.constant_composite, Op.constant_null, Op.variable => 9,
                Op.function => 10,
                else => return error.UnexpectedGlobalOpcode,
            };
            if (target_sec < section) return error.OutOfOrderSection;
            section = target_sec;
            if (op == Op.function) {
                in_func = true;
                in_entry_block = true;
                seen_non_var_in_entry = false;
                need_label = true;
            }
        } else {
            if (op == Op.function_end) {
                if (!need_label) return error.UnterminatedBlock;
                in_func = false;
            } else if (op == Op.label) {
                if (!need_label) return error.MissingTerminatorBeforeLabel;
                if (inst[1] == 0 or inst[1] >= bound) return error.IdOutOfBound;
                need_label = false;
                if (seen_non_var_in_entry) in_entry_block = false;
            } else {
                if (need_label) return error.InstructionAfterTerminator;
                if (op == Op.variable) {
                    if (!in_entry_block or seen_non_var_in_entry) return error.VarNotInEntryBlock;
                } else {
                    seen_non_var_in_entry = true;
                }
                if (op == Op.branch or op == Op.branch_conditional or op == Op.ret or op == Op.unreachable_op) {
                    need_label = true;
                }
            }
        }
        pos += wc;
    }

    if (in_func or !has_entry or !has_mem_model) return error.IncompleteModule;
}

test "spv builder basic copy and control flow" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, n));
    b.ret();
    b.ifEnd(oob);

    const acc_v = b.declVarInit(b.typeF32(), b.constF32(0.0));
    const lp = b.loopBegin();
    const cur = b.loadVar(acc_v, b.typeF32());
    b.loopCond(lp, b.fLt(cur, b.constF32(1.0)));
    const val = b.loadF32(b.addrF32(src, gid));
    b.storeVar(acc_v, b.fadd(cur, b.fMax(val, b.constF32(1.0))));
    b.loopContinue(lp);
    b.loopEnd(lp);

    b.storeF32(b.addrF32(dst, gid), b.loadVar(acc_v, b.typeF32()));

    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
}

test "spv builder coopmat and workgroup lds" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const lds_a = b.declareWorkgroupArray(b.typeF16(), 64 * 24);
    const mat_a_ty = b.typeCoopMat(b.typeF16(), Scope.subgroup, 16, 16, CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(b.typeF16(), Scope.subgroup, 16, 16, CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(b.typeF32(), Scope.subgroup, 16, 16, CoopMatUse.accumulator);

    const acc = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    b.storeWorkgroup(lds_a, b.localIdX(), b.constF16(1.0));
    b.workgroupBarrier();
    const ptr = b.workgroupElemPtr(lds_a, b.constU32(0));
    const ma = b.coopMatLoad(mat_a_ty, ptr, b.constU32(24), CoopMatLayout.row_major);
    const mb = b.coopMatLoad(mat_b_ty, ptr, b.constU32(24), CoopMatLayout.row_major);
    const mc = b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc, mat_c_ty), CoopMatOperands.none);
    b.storeVar(acc, mc);

    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
}

test "spv builder atomicFAddF32 and subgroupBarrier" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const dst = b.loadSlot(0);
    const gid = b.globalIdX();
    const lid = b.localIdX();
    const lds = b.declareWorkgroupArray(b.typeF32(), 32);

    b.storeWorkgroup(lds, lid, b.constF32(1.5));
    b.subgroupBarrier();
    const v = b.loadWorkgroup(lds, lid);
    b.atomicFAddF32(b.addrF32(dst, gid), v);

    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);

    var saw_atomic_cap = false;
    var saw_dev_scope_cap = false;
    var saw_atomic_op = false;
    var saw_barrier_op = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (op == Op.capability and wc == 2) {
            if (words[pos + 1] == Cap.atomic_float32_add_ext) saw_atomic_cap = true;
            if (words[pos + 1] == Cap.vulkan_memory_model_device_scope) saw_dev_scope_cap = true;
        } else if (op == Op.atomic_f_add_ext) {
            saw_atomic_op = true;
        } else if (op == Op.control_barrier) {
            saw_barrier_op = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_atomic_cap);
    try std.testing.expect(saw_dev_scope_cap);
    try std.testing.expect(saw_atomic_op);
    try std.testing.expect(saw_barrier_op);
}

test "spv builder emits NonPrivatePointer on PSB, workgroup, and native bf16 coopMat" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tbf16 = b.typeBf16();
    const tf32 = b.typeF32();
    const sh_a = b.declareWorkgroupArray(tbf16, 16 * 16);
    const sh_c = b.declareWorkgroupArray(tf32, 16 * 16);
    const mat_a = b.typeCoopMat(tbf16, Scope.subgroup, 16, 16, CoopMatUse.matrix_a);
    const mat_b = b.typeCoopMat(tbf16, Scope.subgroup, 16, 16, CoopMatUse.matrix_b);
    const mat_c = b.typeCoopMat(tf32, Scope.subgroup, 16, 16, CoopMatUse.accumulator);

    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const lid = b.localIdX();
    const raw = b.loadU16(b.addrU16(src, lid));
    b.storeWorkgroup(sh_a, lid, b.bitcast(tbf16, raw));
    b.workgroupBarrier();

    const ptr_a = b.workgroupElemPtr(sh_a, b.constU32(0));
    const ptr_c = b.workgroupElemPtr(sh_c, b.constU32(0));
    const ma = b.coopMatLoad(mat_a, ptr_a, b.constU32(16), CoopMatLayout.row_major);
    const mb = b.coopMatLoad(mat_b, ptr_a, b.constU32(16), CoopMatLayout.col_major);
    const mc = b.coopMatMulAdd(mat_c, ma, mb, b.coopMatConstantZero(mat_c), CoopMatOperands.none);
    b.coopMatStore(ptr_c, mc, b.constU32(16), CoopMatLayout.row_major);
    b.workgroupBarrier();
    b.storeF32(b.addrF32(dst, lid), b.loadWorkgroup(sh_c, lid));

    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);

    var saw_bf16_type = false;
    var saw_bf16_cm = false;
    var coop_loads: u32 = 0;
    var coop_stores: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == Op.capability and wc >= 2) {
            if (words[pos + 1] == Cap.bfloat16_type_khr) saw_bf16_type = true;
            if (words[pos + 1] == Cap.bfloat16_coop_mat_khr) saw_bf16_cm = true;
        } else if (op == Op.coop_mat_load_khr) {
            coop_loads += 1;
            try std.testing.expect(wc >= 7);
            try std.testing.expect((words[pos + 6] & MemoryOperands.non_private_pointer) != 0);
        } else if (op == Op.coop_mat_store_khr) {
            coop_stores += 1;
            try std.testing.expect(wc >= 6);
            try std.testing.expect((words[pos + 5] & MemoryOperands.non_private_pointer) != 0);
        }
        pos += wc;
    }
    try std.testing.expect(saw_bf16_type);
    try std.testing.expect(saw_bf16_cm);
    try std.testing.expectEqual(@as(u32, 2), coop_loads);
    try std.testing.expectEqual(@as(u32, 1), coop_stores);
}
