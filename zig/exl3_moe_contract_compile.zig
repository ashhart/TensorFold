//! Force emission of every registered MoE hook without executing Metal or linking Apple's runtime.
export fn tf_exl3_moe_contract_compile() void {
    @import("fixture").compileFixture();
}
