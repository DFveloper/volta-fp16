template<class I,bool A>
struct Full : I {
    using Map=typename I::ThreadMap;
    using E=typename I::Element;
    const E *ptr;
    bool live=true;
    CUTLASS_DEVICE Full(typename I::Params const &p,E *x,MatrixCoord extent,int tid,MatrixCoord off,int const *indices)
        : I(p,x,extent,tid,off,indices) {
        auto t=Map::initial_offset(tid);
        ptr=x+((A?off.row():off.column())+t.strided())*4096+t.contiguous()+(VAR==43?(A?off.column():off.row()):0);
    }
    CUTLASS_DEVICE void clear_mask(bool z=true){ live &= !z; }
    CUTLASS_DEVICE void operator++(){ptr+=32;}
    CUTLASS_DEVICE void load(typename I::Fragment &f){
        static_assert(Map::kElementsPerAccess==8);
        #pragma unroll
        for(int s=0;s<Map::Iterations::kStrided;s++){
            #pragma unroll
            for(int c=0;c<Map::Iterations::kContiguous;c++){
                auto q=ptr+s*Map::Delta::kStrided*4096+c*Map::Delta::kContiguous;
                auto &v=reinterpret_cast<uint4*>(&f)[s*Map::Iterations::kContiguous+c];
#if VAR >= 11 && VAR != 12
                if(live && (VAR==33 || VAR==34 || VAR==36 || VAR==38 || VAR==39 || VAR==41 || VAR==42 || VAR==43) && Map::Shape::kStrided<=128 && Map::kThreads==128) asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(q));
                else if(live) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(q));
#else
                cutlass::arch::global_load<uint4,16>(v,q,live);
#endif
            }
        }
    }
};
