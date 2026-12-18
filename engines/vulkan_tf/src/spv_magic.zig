//! spv implementation.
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
    pub const is_nan: u16 = 156;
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
    pub const atomic_i_add: u16 = 234;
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

pub const VecKey = struct { elem_ty: u32, count: u32 };

pub const ArrKey = struct { elem_ty: u32, count: u32, stride: u32 };

pub const PtrKey = struct { sc: u32, pointee_ty: u32 };

pub const ConstKey = struct { ty: u32, bits: u64 };

pub const PsbWrap = struct { struct_ty: u32, ptr_struct_ty: u32, ptr_elem_ty: u32 };

pub const PsbArrWrap = struct { struct_ty: u32, ptr_struct_ty: u32, ptr_elem_ty: u32 };

pub const PsbArrKey = struct { elem_ty: u32, stride: u32 };

pub const CoopMatKey = struct { elem_ty: u32, scope: u32, rows: u32, cols: u32, use: u32 };
