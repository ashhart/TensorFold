// Exercise the real workspace allocator, stream ownership and independent rolling positions without a checkpoint.
int workspace() {
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        DS base;
        base.init(stream);
        static_assert(sizeof(Work) + (32ull << 20) == 56305280);
        expect(ds16_fork(nullptr) == nullptr, "fork needs owner");
        size_t before, after, total;
        ck(cudaMemGetInfo(&before, &total));
        std::unique_ptr<void, decltype(&ds16_close)> child(ds16_fork(&base), &ds16_close);
        ok(!child);
        ck(cudaMemGetInfo(&after, &total));
        DS& b = *static_cast<DS*>(child.get());
        expect(&base.w == &b.w && base.stream == b.stream, "lane ownership");
        expect(base.d != b.d && base.lt.ws != b.lt.ws, "workspace alias");
        ok(ds16_reset(&base, 42));
        ok(ds16_reset(&b, 4096));
        expect(base.end == 42 && b.end == 4096 && b.lo == 4096, "lane position alias");
        expect(ds16_reset(&base, -1) < 0 && ds16_reset(&b, 1048577) < 0, "position bounds");
        expect(ds16_absorb(&base, 0, 769, nullptr, nullptr) < 0, "absorb bounds");
        printf("additional lane explicit=%zu bytes, observed free-memory delta=%lld bytes\n",
               sizeof(Work) + base.lt.ws_bytes, (long long)before - (long long)after);
    }
    ck(cudaStreamDestroy(stream));
    puts("PASS DSpark-16 independent lane workspace");
    return 0;
}
