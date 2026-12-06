[[kernel, max_total_threads_per_threadgroup(32)]] void q4_exlr8_jobs(
    device const Q4Exlr8Descriptor* descriptors [[buffer(0)]],device const int* picks [[buffer(1)]],
    device Q4Exlr8Job* gu [[buffer(2)]],device Q4Exlr8Job* down [[buffer(3)]],device uint* members [[buffer(4)]],
    device uint* suh [[buffer(5)]],device uint* sv [[buffer(6)]],constant uint& slots [[buffer(7)]],uint i [[thread_position_in_grid]]) {
    q4_exlr8_select(descriptors,picks,gu,down,members,suh,sv,i,slots);
}
