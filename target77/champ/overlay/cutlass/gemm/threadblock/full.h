template<class I,bool A>
struct Full : I {
    using Map=typename I::ThreadMap;
    using E=typename I::Element;
    const E *ptr;
    bool live=true;
    CUTLASS_DEVICE Full(typename I::Params const &p,E *x,MatrixCoord extent,int tid,MatrixCoord off,int const *indices)
        : I(p,x,extent,tid,off,indices) {
        auto t=Map::initial_offset(tid);
        ptr=x+((A?off.row():off.column())+t.strided())*4096+t.contiguous();
    }
    CUTLASS_DEVICE void clear_mask(bool z=true){ if (VAR==22 || VAR==23) live=!z; else live &= !z; }
    CUTLASS_DEVICE void operator++(){ptr+=Map::Shape::kContiguous;}
    CUTLASS_DEVICE void load(typename I::Fragment &f){
        static_assert(Map::kElementsPerAccess==8);
        #pragma unroll
        for(int s=0;s<Map::Iterations::kStrided;s++){
            #pragma unroll
            for(int c=0;c<Map::Iterations::kContiguous;c++){
                auto q=ptr+s*Map::Delta::kStrided*4096+c*Map::Delta::kContiguous;
                auto &v=reinterpret_cast<uint4*>(&f)[s*Map::Iterations::kContiguous+c];
#if VAR >= 11 && VAR != 12
                if(live) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(q));
#else
                cutlass::arch::global_load<uint4,16>(v,q,live);
#endif
            }
        }
    }
};
