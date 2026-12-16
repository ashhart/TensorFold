// Dispatch micro for the native linear-attention input [QKV | Z | B | A]. All four consume the same X.
static void packed(int rows, int rounds) {
    constexpr int stride = 8192 + 4096 + 32 + 32;
    auto params = [=](int n) { return TfWeightOnly{rows,n,2048,0,64,0,0,0,1.0f}; };
    Data qkv(params(8192),0,normal,0,42);
    Data z(params(4096),0,normal,0,43);
    Data b(params(32),0,normal,0,44);
    Data a(params(32),0,normal,0,45);
    Device<Word> x(qkv.x), tmp(size_t(16)*8192), output(size_t(rows)*stride+2);
    Device<Byte> w[] = {Device<Byte>(qkv.w),Device<Byte>(z.w),Device<Byte>(b.w),Device<Byte>(a.w)};
    const int widths[] = {8192,4096,32,32};
    cudaEvent_t start,stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    auto run = [&](bool prompt, bool reverse) {
        CUDA(cudaMemset(output.data, prompt ? 0xa5 : 0x55, (size_t(rows)*stride+2)*2));
        CUDA(cudaDeviceSynchronize());
        const auto begin = std::chrono::steady_clock::now();
        CUDA(cudaEventRecord(start));
        for (int first = 0; first < rows; first += prompt ? rows : 16) {
            const int count = prompt ? rows : std::min(16,rows-first);
            int col = 0;
            for (int i = 0; i < 4; ++i) {
                auto p = params(widths[i]);
                p.rows = count;
                auto* y = output.data+1+size_t(first)*stride+col;
                const auto* weight = w[reverse && i >= 2 ? 5-i : i].data;
                if (prompt) {
                    tf_q4wide_dense<<<dim3((p.n+31)/32,(count+127)/128),256>>>(
                        x.data,weight,nullptr,nullptr,y,p,stride);
                    CUDA(cudaGetLastError());
                } else {
                    tf_qwen4_projection<<<dim3((p.n+3)/4,count),128>>>(
                        x.data+size_t(first)*p.k,weight,nullptr,nullptr,count == 1 ? y : tmp.data,p,0);
                    CUDA(cudaGetLastError());
                    if (count > 1) for (int r = 0; r < count; ++r)
                        CUDA(cudaMemcpyAsync(y+size_t(r)*stride,tmp.data+size_t(r)*p.n,p.n*2,cudaMemcpyDeviceToDevice));
                }
                col += p.n;
            }
        }
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms,start,stop));
        const double wall = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        std::printf("packed M=%d arm=%s event_ms=%.4f wall_ms=%.4f copies=%d\n",rows,
                    reverse ? "swapped" : prompt ? "wide" : "main16",ms,wall,prompt ? 0 : 4*(rows-(rows%16 == 1)));
        auto actual = output.read(size_t(rows)*stride+2);
        Word sentinel = prompt ? 0xa5a5 : 0x5555;
        if (actual.front() != sentinel || actual.back() != sentinel) std::abort();
        actual.front() = actual.back() = 0;
        return actual;
    };
    const auto expected = run(false,false);
    if (run(true,false) != expected) std::abort();
    const auto wrong = run(true,true);
    for (int i = 0; i < rows; ++i) {
        const size_t j = 1 + size_t(i+1)*stride - 64;
        if (std::equal(wrong.begin()+j,wrong.begin()+j+64,expected.begin()+j)) std::abort();
    }
    std::printf("packed M=%d exact, swapped B/A RED\n",rows);
    if (rows >= 512) for (int rep = 0; rep < rounds; ++rep)
        for (int arm = 0; arm < 2; ++arm) if (run((rep+arm)%2,false) != expected) std::abort();
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaEventDestroy(start));
}
