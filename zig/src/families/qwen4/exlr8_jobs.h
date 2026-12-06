// Integer-only template selection. Layout matches exlr8_pack.Descriptor and core.exlr8.job.Job.
struct Q4Exlr8Job { unsigned k,blocks,base,in_scale,out_scale,out_sign,out_block,x_col,y_col,raw,members,count; };
struct Q4Exlr8Descriptor { Q4Exlr8Job gu[8],down[16]; unsigned suh,sv; };
#ifndef Q4_EXLR8_COPY
#define Q4_EXLR8_COPY
#endif
Q4_EXLR8_COPY void q4_exlr8_select(Q4_EXLR8_CONST Q4Exlr8Descriptor* descriptors,Q4_EXLR8_CONST int* picks,
    Q4_EXLR8_WRITE Q4Exlr8Job* gu,Q4_EXLR8_WRITE Q4Exlr8Job* down,Q4_EXLR8_WRITE unsigned* members,
    Q4_EXLR8_WRITE unsigned* suh,Q4_EXLR8_WRITE unsigned* sv,unsigned slot,unsigned slots) {
    if(slot>=slots)return;
    const int expert=picks[slot];
    // q4_route admits exactly 256 experts and always emits a valid id.
    if(expert<0 || expert>=256)return;
    members[slot]=((slot/8)<<16)|slot;members[slots+slot]=(slot<<16)|slot;
    suh[slot]=descriptors[expert].suh;sv[slot]=descriptors[expert].sv;
    for(unsigned j=0;j<8;++j) {
        Q4Exlr8Job v=descriptors[expert].gu[j];v.members=slot;v.count=1;
        if(j>=4)v.y_col+=slots*512;
        gu[slot*8+j]=v;
    }
    for(unsigned j=0;j<16;++j) {
        Q4Exlr8Job v=descriptors[expert].down[j];v.members=slots+slot;v.count=1;down[slot*16+j]=v;
    }
}
