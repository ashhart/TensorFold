//! spv implementation.
const std = @import("std");
const module_owner = @import("spv.zig");
const ArrKey = module_owner.ArrKey;
const ConstKey = module_owner.ConstKey;
const CoopMatKey = module_owner.CoopMatKey;
const MAGIC = module_owner.MAGIC;
const Op = module_owner.Op;
const PsbArrKey = module_owner.PsbArrKey;
const PsbArrWrap = module_owner.PsbArrWrap;
const PsbWrap = module_owner.PsbWrap;
const PtrKey = module_owner.PtrKey;
const VERSION_1_5 = module_owner.VERSION_1_5;
const VERSION_1_6 = module_owner.VERSION_1_6;
const VecKey = module_owner.VecKey;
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
    pub const init = @import("spv_builder_core.zig").init;
    pub const deinit = @import("spv_builder_core.zig").deinit;
    pub const allocId = @import("spv_builder_core.zig").allocId;
    pub const addCap = @import("spv_builder_core.zig").addCap;
    pub const addExt = @import("spv_builder_core.zig").addExt;
    pub const addInterface = @import("spv_builder_core.zig").addInterface;
    pub const emitInst = @import("spv_builder_core.zig").emitInst;
    pub const emitInstSplit = @import("spv_builder_core.zig").emitInstSplit;
    pub const emitInstStr = @import("spv_builder_core.zig").emitInstStr;
    pub const decorate = @import("spv_builder_core.zig").decorate;
    pub const memberDecorate = @import("spv_builder_core.zig").memberDecorate;
    pub const typeVoid = @import("spv_builder_types.zig").typeVoid;
    pub const typeBool = @import("spv_builder_types.zig").typeBool;
    pub const typeU8 = @import("spv_builder_types.zig").typeU8;
    pub const typeU16 = @import("spv_builder_types.zig").typeU16;
    pub const typeI16 = @import("spv_builder_types.zig").typeI16;
    pub const typeU32 = @import("spv_builder_types.zig").typeU32;
    pub const typeI32 = @import("spv_builder_types.zig").typeI32;
    pub const typeU64 = @import("spv_builder_types.zig").typeU64;
    pub const typeF16 = @import("spv_builder_types.zig").typeF16;
    pub const typeBf16 = @import("spv_builder_types.zig").typeBf16;
    pub const typeF32 = @import("spv_builder_types.zig").typeF32;
    pub const typeVec = @import("spv_builder_types.zig").typeVec;
    pub const typeV2F32 = @import("spv_builder_types.zig").typeV2F32;
    pub const typeV4F32 = @import("spv_builder_types.zig").typeV4F32;
    pub const typeV2U32 = @import("spv_builder_types.zig").typeV2U32;
    pub const typeV3U32 = @import("spv_builder_types.zig").typeV3U32;
    pub const typeV4U32 = @import("spv_builder_types.zig").typeV4U32;
    pub const typeV2F16 = @import("spv_builder_types.zig").typeV2F16;
    pub const typeV4F16 = @import("spv_builder_types.zig").typeV4F16;
    pub const typeV2Bf16 = @import("spv_builder_types.zig").typeV2Bf16;
    pub const typeArray = @import("spv_builder_types.zig").typeArray;
    pub const typeArrayStrided = @import("spv_builder_types.zig").typeArrayStrided;
    pub const typePointer = @import("spv_builder_types.zig").typePointer;
    pub const typeFunctionVoid = @import("spv_builder_types.zig").typeFunctionVoid;
    pub const typeCoopMat = @import("spv_builder_types.zig").typeCoopMat;
    pub const constBool = @import("spv_builder_constants.zig").constBool;
    pub const constU8 = @import("spv_builder_constants.zig").constU8;
    pub const constU16 = @import("spv_builder_constants.zig").constU16;
    pub const constU32 = @import("spv_builder_constants.zig").constU32;
    pub const constI32 = @import("spv_builder_constants.zig").constI32;
    pub const constU64 = @import("spv_builder_constants.zig").constU64;
    pub const constF16Bits = @import("spv_builder_constants.zig").constF16Bits;
    pub const constF16 = @import("spv_builder_constants.zig").constF16;
    pub const constF32 = @import("spv_builder_constants.zig").constF32;
    pub const constNull = @import("spv_builder_constants.zig").constNull;
    pub const constComposite = @import("spv_builder_constants.zig").constComposite;
    pub const coopMatConstantZero = @import("spv_builder_constants.zig").coopMatConstantZero;
    pub const ensurePushConstants = @import("spv_builder_interface.zig").ensurePushConstants;
    pub const loadSlot = @import("spv_builder_interface.zig").loadSlot;
    pub const loadSlotU32Lo = @import("spv_builder_interface.zig").loadSlotU32Lo;
    pub const loadSlotU32Hi = @import("spv_builder_interface.zig").loadSlotU32Hi;
    pub const loadSlotF32Lo = @import("spv_builder_interface.zig").loadSlotF32Lo;
    pub const loadSlotF32Hi = @import("spv_builder_interface.zig").loadSlotF32Hi;
    pub const ensureBuiltin = @import("spv_builder_interface.zig").ensureBuiltin;
    pub const loadBuiltinVecComp = @import("spv_builder_interface.zig").loadBuiltinVecComp;
    pub const loadBuiltinU32 = @import("spv_builder_interface.zig").loadBuiltinU32;
    pub const workgroupId = @import("spv_builder_interface.zig").workgroupId;
    pub const workgroupIdX = @import("spv_builder_interface.zig").workgroupIdX;
    pub const workgroupIdY = @import("spv_builder_interface.zig").workgroupIdY;
    pub const workgroupIdZ = @import("spv_builder_interface.zig").workgroupIdZ;
    pub const localInvocationId = @import("spv_builder_interface.zig").localInvocationId;
    pub const localIdX = @import("spv_builder_interface.zig").localIdX;
    pub const localIdY = @import("spv_builder_interface.zig").localIdY;
    pub const localIdZ = @import("spv_builder_interface.zig").localIdZ;
    pub const globalInvocationId = @import("spv_builder_interface.zig").globalInvocationId;
    pub const globalIdX = @import("spv_builder_interface.zig").globalIdX;
    pub const globalIdY = @import("spv_builder_interface.zig").globalIdY;
    pub const globalIdZ = @import("spv_builder_interface.zig").globalIdZ;
    pub const localInvocationIndex = @import("spv_builder_interface.zig").localInvocationIndex;
    pub const numWorkgroupsX = @import("spv_builder_interface.zig").numWorkgroupsX;
    pub const numWorkgroupsY = @import("spv_builder_interface.zig").numWorkgroupsY;
    pub const numWorkgroupsZ = @import("spv_builder_interface.zig").numWorkgroupsZ;
    pub const subgroupSize = @import("spv_builder_interface.zig").subgroupSize;
    pub const subgroupId = @import("spv_builder_interface.zig").subgroupId;
    pub const subgroupLocalId = @import("spv_builder_interface.zig").subgroupLocalId;
    // PhysicalStorageBuffer wrapper struct cache for aligned raw 64-bit pointer loads/stores
    pub const ensurePsbWrap = @import("spv_builder_memory.zig").ensurePsbWrap;
    pub const psbArrayElemPtr = @import("spv_builder_memory.zig").psbArrayElemPtr;
    pub const loadPsbEx = @import("spv_builder_memory.zig").loadPsbEx;
    pub const loadPsb = @import("spv_builder_memory.zig").loadPsb;
    pub const loadU32Nt = @import("spv_builder_memory.zig").loadU32Nt;
    pub const loadV2U32Nt = @import("spv_builder_memory.zig").loadV2U32Nt;
    pub const loadV4U32Nt = @import("spv_builder_memory.zig").loadV4U32Nt;
    pub const loadV4U32ANt = @import("spv_builder_memory.zig").loadV4U32ANt;
    pub const storePsb = @import("spv_builder_memory.zig").storePsb;
    pub const loadU8 = @import("spv_builder_memory.zig").loadU8;
    pub const storeU8 = @import("spv_builder_memory.zig").storeU8;
    pub const loadU16 = @import("spv_builder_memory.zig").loadU16;
    pub const storeU16 = @import("spv_builder_memory.zig").storeU16;
    pub const loadF16 = @import("spv_builder_memory.zig").loadF16;
    pub const storeF16 = @import("spv_builder_memory.zig").storeF16;
    pub const loadU32 = @import("spv_builder_memory.zig").loadU32;
    pub const storeU32 = @import("spv_builder_memory.zig").storeU32;
    pub const loadI32 = @import("spv_builder_memory.zig").loadI32;
    pub const storeI32 = @import("spv_builder_memory.zig").storeI32;
    pub const loadF32 = @import("spv_builder_memory.zig").loadF32;
    pub const storeF32 = @import("spv_builder_memory.zig").storeF32;
    pub const atomicFAddF32 = @import("spv_builder_memory.zig").atomicFAddF32;
    pub const loadU64 = @import("spv_builder_memory.zig").loadU64;
    pub const storeU64 = @import("spv_builder_memory.zig").storeU64;
    pub const loadV2U32 = @import("spv_builder_memory.zig").loadV2U32;
    pub const storeV2U32 = @import("spv_builder_memory.zig").storeV2U32;
    pub const loadV2F32 = @import("spv_builder_memory.zig").loadV2F32;
    pub const storeV2F32 = @import("spv_builder_memory.zig").storeV2F32;
    pub const loadV4U32 = @import("spv_builder_memory.zig").loadV4U32;
    pub const storeV4U32 = @import("spv_builder_memory.zig").storeV4U32;
    pub const loadV4F32 = @import("spv_builder_memory.zig").loadV4F32;
    pub const storeV4F32 = @import("spv_builder_memory.zig").storeV4F32;
    pub const loadV4U32A = @import("spv_builder_memory.zig").loadV4U32A;
    pub const loadV4F32A = @import("spv_builder_memory.zig").loadV4F32A;
    pub const storeV4F32A = @import("spv_builder_memory.zig").storeV4F32A;
    pub const loadF16AsF32 = @import("spv_builder_memory.zig").loadF16AsF32;
    pub const loadBf16AsF32 = @import("spv_builder_memory.zig").loadBf16AsF32;
    pub const storeF32AsF16 = @import("spv_builder_memory.zig").storeF32AsF16;
    pub const storeF32AsBf16 = @import("spv_builder_memory.zig").storeF32AsBf16;
    pub const bf16ToF32 = @import("spv_builder_memory.zig").bf16ToF32;
    pub const bf16FromU32Lo = @import("spv_builder_memory.zig").bf16FromU32Lo;
    pub const bf16FromU32Hi = @import("spv_builder_memory.zig").bf16FromU32Hi;
    pub const f32ToBf16 = @import("spv_builder_memory.zig").f32ToBf16;
    pub const unpackF16Pair = @import("spv_builder_memory.zig").unpackF16Pair;
    pub const packF16Pair = @import("spv_builder_memory.zig").packF16Pair;
    // 64-bit byte address arithmetic helpers
    pub const u32ToU64 = @import("spv_builder_memory.zig").u32ToU64;
    pub const u64ToU32 = @import("spv_builder_memory.zig").u64ToU32;
    pub const addU64 = @import("spv_builder_memory.zig").addU64;
    pub const subU64 = @import("spv_builder_memory.zig").subU64;
    pub const mulU64 = @import("spv_builder_memory.zig").mulU64;
    pub const shlU64 = @import("spv_builder_memory.zig").shlU64;
    pub const addrOff = @import("spv_builder_memory.zig").addrOff;
    pub const addrOffU32 = @import("spv_builder_memory.zig").addrOffU32;
    pub const addrElem = @import("spv_builder_memory.zig").addrElem;
    pub const addrU8 = @import("spv_builder_memory.zig").addrU8;
    pub const addrU16 = @import("spv_builder_memory.zig").addrU16;
    pub const addrF16 = @import("spv_builder_memory.zig").addrF16;
    pub const addrU32 = @import("spv_builder_memory.zig").addrU32;
    pub const addrF32 = @import("spv_builder_memory.zig").addrF32;
    pub const addrV4 = @import("spv_builder_memory.zig").addrV4;
    pub const addr2D = @import("spv_builder_memory.zig").addr2D;
    // Workgroup LDS arrays and synchronization
    pub const declareWorkgroupArray = @import("spv_builder_memory.zig").declareWorkgroupArray;
    pub const workgroupElemPtr = @import("spv_builder_memory.zig").workgroupElemPtr;
    pub const loadWorkgroup = @import("spv_builder_memory.zig").loadWorkgroup;
    pub const storeWorkgroup = @import("spv_builder_memory.zig").storeWorkgroup;
    pub const atomicAddWorkgroup = @import("spv_builder_memory.zig").atomicAddWorkgroup;
    pub const workgroupBarrier = @import("spv_builder_memory.zig").workgroupBarrier;
    pub const subgroupBarrier = @import("spv_builder_memory.zig").subgroupBarrier;
    // Function-scope local variables emitted at the top of the entry block
    pub const declVar = @import("spv_builder_memory.zig").declVar;
    pub const declVarInit = @import("spv_builder_memory.zig").declVarInit;
    pub const loadVar = @import("spv_builder_memory.zig").loadVar;
    pub const storeVar = @import("spv_builder_control.zig").storeVar;
    // Structured control flow helpers
    pub const emitLabel = @import("spv_builder_control.zig").emitLabel;
    pub const emitBranch = @import("spv_builder_control.zig").emitBranch;
    pub const ifBegin = @import("spv_builder_control.zig").ifBegin;
    pub const elseBegin = @import("spv_builder_control.zig").elseBegin;
    pub const ifEnd = @import("spv_builder_control.zig").ifEnd;
    pub const loopBegin = @import("spv_builder_control.zig").loopBegin;
    pub const loopCond = @import("spv_builder_control.zig").loopCond;
    pub const loopBody = @import("spv_builder_control.zig").loopBody;
    pub const loopContinue = @import("spv_builder_control.zig").loopContinue;
    pub const loopEnd = @import("spv_builder_control.zig").loopEnd;
    pub const loopBreak = @import("spv_builder_control.zig").loopBreak;
    pub const loopJumpContinue = @import("spv_builder_control.zig").loopJumpContinue;
    pub const ret = @import("spv_builder_control.zig").ret;
    // Core unary/binary/ternary emitters
    pub const unOp = @import("spv_builder_control.zig").unOp;
    pub const binOp = @import("spv_builder_arithmetic.zig").binOp;
    pub const extInst = @import("spv_builder_arithmetic.zig").extInst;
    // Floating-point arithmetic
    pub const fadd = @import("spv_builder_arithmetic.zig").fadd;
    pub const fsub = @import("spv_builder_arithmetic.zig").fsub;
    pub const fmul = @import("spv_builder_arithmetic.zig").fmul;
    pub const fdiv = @import("spv_builder_arithmetic.zig").fdiv;
    pub const fneg = @import("spv_builder_arithmetic.zig").fneg;
    pub const faddT = @import("spv_builder_arithmetic.zig").faddT;
    pub const fsubT = @import("spv_builder_arithmetic.zig").fsubT;
    pub const fmulT = @import("spv_builder_arithmetic.zig").fmulT;
    pub const fdivT = @import("spv_builder_arithmetic.zig").fdivT;
    pub const fnegT = @import("spv_builder_arithmetic.zig").fnegT;
    pub const dot = @import("spv_builder_arithmetic.zig").dot;
    pub const vecTimesScalar = @import("spv_builder_arithmetic.zig").vecTimesScalar;
    // Integer arithmetic
    pub const iadd = @import("spv_builder_arithmetic.zig").iadd;
    pub const isub = @import("spv_builder_arithmetic.zig").isub;
    pub const imul = @import("spv_builder_arithmetic.zig").imul;
    pub const udiv = @import("spv_builder_arithmetic.zig").udiv;
    pub const umod = @import("spv_builder_arithmetic.zig").umod;
    pub const sdiv = @import("spv_builder_arithmetic.zig").sdiv;
    pub const srem = @import("spv_builder_arithmetic.zig").srem;
    pub const sneg = @import("spv_builder_arithmetic.zig").sneg;
    pub const uadd = @import("spv_builder_arithmetic.zig").uadd;
    pub const usub = @import("spv_builder_arithmetic.zig").usub;
    pub const umul = @import("spv_builder_arithmetic.zig").umul;
    pub const udiv32 = @import("spv_builder_arithmetic.zig").udiv32;
    pub const umod32 = @import("spv_builder_arithmetic.zig").umod32;
    // Bitwise operations
    pub const shl = @import("spv_builder_arithmetic.zig").shl;
    pub const shrU = @import("spv_builder_arithmetic.zig").shrU;
    pub const shrS = @import("spv_builder_arithmetic.zig").shrS;
    pub const bitAnd = @import("spv_builder_arithmetic.zig").bitAnd;
    pub const bitOr = @import("spv_builder_arithmetic.zig").bitOr;
    pub const bitXor = @import("spv_builder_arithmetic.zig").bitXor;
    pub const bitNot = @import("spv_builder_arithmetic.zig").bitNot;
    pub const bitFieldUExtract = @import("spv_builder_arithmetic.zig").bitFieldUExtract;
    pub const shl32 = @import("spv_builder_arithmetic.zig").shl32;
    pub const shr32 = @import("spv_builder_arithmetic.zig").shr32;
    pub const and32 = @import("spv_builder_arithmetic.zig").and32;
    pub const or32 = @import("spv_builder_arithmetic.zig").or32;
    pub const xor32 = @import("spv_builder_arithmetic.zig").xor32;
    // Comparisons and logical operations
    pub const iEqual = @import("spv_builder_arithmetic.zig").iEqual;
    pub const iNotEqual = @import("spv_builder_arithmetic.zig").iNotEqual;
    pub const uLt = @import("spv_builder_arithmetic.zig").uLt;
    pub const uLe = @import("spv_builder_arithmetic.zig").uLe;
    pub const uGt = @import("spv_builder_arithmetic.zig").uGt;
    pub const uGe = @import("spv_builder_arithmetic.zig").uGe;
    pub const sLt = @import("spv_builder_arithmetic.zig").sLt;
    pub const sLe = @import("spv_builder_arithmetic.zig").sLe;
    pub const sGt = @import("spv_builder_arithmetic.zig").sGt;
    pub const sGe = @import("spv_builder_arithmetic.zig").sGe;
    pub const fEq = @import("spv_builder_arithmetic.zig").fEq;
    pub const fNe = @import("spv_builder_arithmetic.zig").fNe;
    pub const fGt = @import("spv_builder_arithmetic.zig").fGt;
    pub const isNan = @import("spv_builder_arithmetic.zig").isNan;
    pub const fGe = @import("spv_builder_arithmetic.zig").fGe;
    pub const fLt = @import("spv_builder_arithmetic.zig").fLt;
    pub const fLe = @import("spv_builder_arithmetic.zig").fLe;
    pub const logicalAnd = @import("spv_builder_arithmetic.zig").logicalAnd;
    pub const logicalOr = @import("spv_builder_arithmetic.zig").logicalOr;
    pub const logicalNot = @import("spv_builder_arithmetic.zig").logicalNot;
    pub const select = @import("spv_builder_arithmetic.zig").select;
    // Conversions and composites
    pub const uToF = @import("spv_builder_arithmetic.zig").uToF;
    pub const sToF = @import("spv_builder_arithmetic.zig").sToF;
    pub const fToU = @import("spv_builder_arithmetic.zig").fToU;
    pub const fToS = @import("spv_builder_arithmetic.zig").fToS;
    pub const bitcast = @import("spv_builder_arithmetic.zig").bitcast;
    pub const uConvert = @import("spv_builder_arithmetic.zig").uConvert;
    pub const sConvert = @import("spv_builder_arithmetic.zig").sConvert;
    pub const fConvert = @import("spv_builder_arithmetic.zig").fConvert;
    pub const compositeExtract = @import("spv_builder_arithmetic.zig").compositeExtract;
    pub const compositeConstruct = @import("spv_builder_arithmetic.zig").compositeConstruct;
    pub const compositeInsert = @import("spv_builder_arithmetic.zig").compositeInsert;
    // GLSL.std.450 math helpers
    pub const exp = @import("spv_builder_arithmetic.zig").exp;
    pub const exp2 = @import("spv_builder_arithmetic.zig").exp2;
    pub const log = @import("spv_builder_arithmetic.zig").log;
    pub const log2 = @import("spv_builder_arithmetic.zig").log2;
    pub const sqrt = @import("spv_builder_arithmetic.zig").sqrt;
    pub const inverseSqrt = @import("spv_builder_arithmetic.zig").inverseSqrt;
    pub const tanh = @import("spv_builder_arithmetic.zig").tanh;
    pub const sin = @import("spv_builder_arithmetic.zig").sin;
    pub const cos = @import("spv_builder_arithmetic.zig").cos;
    pub const fAbs = @import("spv_builder_arithmetic.zig").fAbs;
    pub const floor = @import("spv_builder_arithmetic.zig").floor;
    pub const ceil = @import("spv_builder_arithmetic.zig").ceil;
    pub const roundEven = @import("spv_builder_arithmetic.zig").roundEven;
    pub const pow = @import("spv_builder_arithmetic.zig").pow;
    pub const fMax = @import("spv_builder_arithmetic.zig").fMax;
    pub const fMin = @import("spv_builder_arithmetic.zig").fMin;
    pub const fma = @import("spv_builder_arithmetic.zig").fma;
    pub const fmaT = @import("spv_builder_arithmetic.zig").fmaT;
    pub const fMaxT = @import("spv_builder_arithmetic.zig").fMaxT;
    pub const fMinT = @import("spv_builder_arithmetic.zig").fMinT;
    pub const fClamp = @import("spv_builder_arithmetic.zig").fClamp;
    pub const sMax = @import("spv_builder_arithmetic.zig").sMax;
    pub const sMin = @import("spv_builder_arithmetic.zig").sMin;
    pub const uMax = @import("spv_builder_arithmetic.zig").uMax;
    pub const uMin = @import("spv_builder_arithmetic.zig").uMin;
    // GroupNonUniform subgroup operations
    pub const subgroupFAdd = @import("spv_builder_subgroups.zig").subgroupFAdd;
    pub const subgroupIAdd = @import("spv_builder_subgroups.zig").subgroupIAdd;
    pub const subgroupExclusiveIAdd = @import("spv_builder_subgroups.zig").subgroupExclusiveIAdd;
    pub const subgroupFMax = @import("spv_builder_subgroups.zig").subgroupFMax;
    pub const subgroupFMin = @import("spv_builder_subgroups.zig").subgroupFMin;
    pub const subgroupUMax = @import("spv_builder_subgroups.zig").subgroupUMax;
    pub const subgroupUMin = @import("spv_builder_subgroups.zig").subgroupUMin;
    pub const subgroupShuffle = @import("spv_builder_subgroups.zig").subgroupShuffle;
    pub const subgroupShuffleXor = @import("spv_builder_subgroups.zig").subgroupShuffleXor;
    pub const subgroupShuffleDown = @import("spv_builder_subgroups.zig").subgroupShuffleDown;
    pub const subgroupShuffleUp = @import("spv_builder_subgroups.zig").subgroupShuffleUp;
    pub const subgroupBroadcast = @import("spv_builder_subgroups.zig").subgroupBroadcast;
    pub const subgroupBroadcastFirst = @import("spv_builder_subgroups.zig").subgroupBroadcastFirst;
    pub const subgroupBallot = @import("spv_builder_subgroups.zig").subgroupBallot;
    pub const subgroupBallotFindLSB = @import("spv_builder_subgroups.zig").subgroupBallotFindLSB;
    pub const subgroupElect = @import("spv_builder_subgroups.zig").subgroupElect;
    pub const subgroupAll = @import("spv_builder_subgroups.zig").subgroupAll;
    pub const subgroupAny = @import("spv_builder_subgroups.zig").subgroupAny;
    // CooperativeMatrixKHR operations
    pub const coopMatLoad = @import("spv_builder_matrices.zig").coopMatLoad;
    pub const coopMatLoadAligned = @import("spv_builder_matrices.zig").coopMatLoadAligned;
    pub const coopMatStore = @import("spv_builder_matrices.zig").coopMatStore;
    pub const coopMatStoreAligned = @import("spv_builder_matrices.zig").coopMatStoreAligned;
    pub const coopMatMulAdd = @import("spv_builder_matrices.zig").coopMatMulAdd;
    pub const coopMatElemLoad = @import("spv_builder_matrices.zig").coopMatElemLoad;
    pub const coopMatElemStore = @import("spv_builder_matrices.zig").coopMatElemStore;
    // Finalize and assemble the complete SPIR-V binary word stream
    pub const finish = @import("spv_builder_core.zig").finish;
};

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
                if (wc != 2) return error.TruncatedInstruction;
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

test "validateModule rejects malformed OpLabel word counts without OOB panic" {
    const opWord = struct {
        fn make(wc: u32, op: u16) u32 {
            return (wc << 16) | @as(u32, op);
        }
    }.make;

    const truncated_label = [_]u32{
        MAGIC,
        VERSION_1_5,
        0,
        16,
        0,
        opWord(3, Op.memory_model),
        0,
        1,
        opWord(4, Op.entry_point),
        5,
        1,
        0,
        opWord(5, Op.function),
        2,
        1,
        0,
        3,
        opWord(1, Op.label),
        opWord(1, Op.function_end),
    };
    try std.testing.expectError(error.TruncatedInstruction, validateModule(&truncated_label));

    const oversized_label = [_]u32{
        MAGIC,
        VERSION_1_5,
        0,
        16,
        0,
        opWord(3, Op.memory_model),
        0,
        1,
        opWord(4, Op.entry_point),
        5,
        1,
        0,
        opWord(5, Op.function),
        2,
        1,
        0,
        3,
        opWord(3, Op.label),
        4,
        5,
        opWord(1, Op.ret),
        opWord(1, Op.function_end),
    };
    try std.testing.expectError(error.TruncatedInstruction, validateModule(&oversized_label));

    const valid_module = [_]u32{
        MAGIC,
        VERSION_1_5,
        0,
        16,
        0,
        opWord(3, Op.memory_model),
        0,
        1,
        opWord(4, Op.entry_point),
        5,
        1,
        0,
        opWord(5, Op.function),
        2,
        1,
        0,
        3,
        opWord(2, Op.label),
        4,
        opWord(1, Op.ret),
        opWord(1, Op.function_end),
    };
    try validateModule(&valid_module);
}
