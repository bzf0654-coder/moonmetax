template<int m,int n,int k>
static void emulate(const BF *a,const BF *b,BF *out,uint8_t *write_counts){
    constexpr int ny=(m+Rows-1)/Rows, nx=n/Cols;
    #pragma omp parallel for schedule(dynamic,1)
    for(int tile=0;tile<nx*ny;tile++){
        region={a,b,out,size_t(m)*k,size_t(k)*n,size_t(m)*n,write_counts};
        Panel shared[2];
        std::memset(&shared,0xff,sizeof(shared));
        std::array<Lane::Handle,512> lanes;
        std::array<Event,512> ops;
        for(int i=0;i<512;i++)
            lanes[i]=panel_mm<m,n,k>(a,b,out,{tile%nx,tile/nx},{i,0},shared).state;
        unsigned barriers=0, mma=0;
        for(;;){
            int done=0;
            for(int i=0;i<512;i++){
                auto state=lanes[i];state.resume();
                if(state.done()){done++;continue;}
                ops[i]=state.promise().op;
                if(ops[i].site!=ops[0].site)fail("divergent rendezvous");
            }
            if(done){
                if(done!=512)fail("early lane exit");
                break;
            }
            if(ops[0].dst){
                for(int t=0;t<512;t+=64)apply_mma(ops,t);
                mma++;
            }else barriers++;
        }
        if(barriers!=k/64 || mma!=k/16*20)fail("incomplete reduction");
        for(auto h:lanes)h.destroy();
    }
}

template<int m,int n,int k>
static int execute(){
    constexpr size_t na=size_t(m)*k,nb=size_t(k)*n,nc=size_t(m)*n;
    std::vector<BF> a(na+8),b(nb+8),c(nc+32,0x7fc1);
    std::vector<uint8_t> writes(nc/2);
    auto read_input=[](BF *p,size_t len){
        if(uint32_t(uintptr_t(p))+(uint64_t)len*2>(1ull<<32))fail("host segment boundary");
        if(std::fread(p,sizeof(BF),len,stdin)!=len)fail("short input");
    };
    read_input(a.data(),na);read_input(b.data(),nb);
    emulate<m,n,k>(a.data(),b.data(),c.data()+16,writes.data());
    for(auto v:writes) if(v!=1)fail("missing output");
    for(int j=0;j<16;j++)if(c[j]!=0x7fc1||c[nc+16+j]!=0x7fc1)fail("output guard");
    if(std::fwrite(c.data()+16,sizeof(BF),nc,stdout)!=nc)fail("incomplete output");
    return 0;
}
