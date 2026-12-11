// Mistral-Contrastive BF16 GEMM on the tensor units; after prefill/gemm_nax.metal + prefill/gemm_nax_kernel.metal.

TF_GEMM_NAX_KERNEL(mc_gemm_bf16, bfloat16_t, false, true, false, false)
