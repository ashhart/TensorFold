extern "C" int tf_gather_host_contract() {
    int cases=0;
    const int widths[]={8,64,2048,4096,6152}, counts[]={1,3,16}, starts[]={0,6,14,999};
    for(int width: widths) for(int rows: counts) for(int start: starts) {
        constexpr int R=17;
        auto* ring=(uint16_t*)malloc((size_t)R*width*2);
        auto* old=(uint16_t*)malloc((size_t)rows*width*2+32);
        auto* now=(uint16_t*)malloc((size_t)rows*width*2+32);
        auto* saved=(uint16_t*)malloc((size_t)R*width*2);
        for(int i=0;i<R*width;++i)ring[i]=(uint16_t)(i*73+19);
        memcpy(saved,ring,(size_t)R*width*2);
        TapRows selected{};for(int i=0;i<rows;++i)selected.rows[i]=(i*3)%17;
        for(int indexed=0;indexed<2;++indexed) {
            memset(old,0x5a,(size_t)rows*width*2+32);memset(now,0x5a,(size_t)rows*width*2+32);
            blockDim={256,1,1};
            for(int row=0;row<rows;++row)for(int t=0;t<256;++t){blockIdx={row,0,0};threadIdx={t,0,0};
                if(indexed)tf_q35d_gather_rows(ring,R,start,selected,width,old+8);else tf_q35d_gather_taps(ring,R,start,width,old+8);
            }
            for(int row=0;row<rows;++row)for(int y=0;y<(width/8+255)/256;++y)for(int t=0;t<256;++t){blockIdx={row,y,0};threadIdx={t,0,0};
                if(indexed)tf_q35d_gather_rows_vec(ring,R,start,selected,width,now+8);else tf_q35d_gather_taps_vec(ring,R,start,width,now+8);
            }
            if(memcmp(old,now,(size_t)rows*width*2+32)||memcmp(ring,saved,(size_t)R*width*2))return -1;
            for(int i=0;i<8;++i)if(now[i]!=0x5a5a||now[rows*width+8+i]!=0x5a5a)return -2;
            const int last=rows*width-1;now[8+last]^=1;
            if(!memcmp(old,now,(size_t)rows*width*2+32))return -3;
            ++cases;
        }
        free(ring);free(old);free(now);free(saved);
    }
    return cases;
}
