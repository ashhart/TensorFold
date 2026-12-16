// Final store for qwen4_gdn_prompt, inserted after the generated production token loop.
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
