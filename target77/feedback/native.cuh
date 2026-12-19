#ifndef PIPE
#define PIPE 0
#endif
__device__ __forceinline__
void mma884(
    float (&c)[8],
    uint32_t a0, uint32_t a1,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]),
          "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}
__global__ void pack(const uint4 *x,uint4 *y,int rows,int layout){
    int i=blockIdx.x*256+threadIdx.x;
    int r=i/512,k=i%512;
    y[layout==1?k*rows+r:(k/4*rows+r)*4+k%4]=x[i];
}

__device__ __forceinline__ int shared_slot(int r,int j){
    return 4*r+(j^(r%4)^(PIPE>=4?(r/8%2):0));
}
template<int Layout>
__device__ void stage(const uint4 *x,uint4 *sm,int rows,int row,int k){
    #pragma unroll
    for(int i=0;i<4;i++){
        int r=Layout==1?threadIdx.x:threadIdx.x/4+i*32;
        int j=Layout==1?i:threadIdx.x%4;
        int idx=Layout==0?(row+r)*512+k*4+j:Layout==1?(k*4+j)*rows+row+r:(k*rows+row+r)*4+j;
        sm[shared_slot(r,j)]=x[idx];
    }
}
template<int Layout>
__device__ void transfer(const uint4 *x,uint4 *out,uint4 (&reg)[4],int rows,int row,int k,bool store){
    #pragma unroll
    for(int i=0;i<4;i++){
        int r=Layout==1?threadIdx.x:threadIdx.x/4+i*32;
        int j=Layout==1?i:threadIdx.x%4;
        if(store){
#if PIPE>=8
            unsigned dest=__cvta_generic_to_shared(out+shared_slot(r%32,j)+(r/32)*128);
#else
            unsigned dest=__cvta_generic_to_shared(out+shared_slot(r,j));
#endif
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dest),"r"(reg[i].x),"r"(reg[i].y),"r"(reg[i].z),"r"(reg[i].w):"memory");
        }else{
            int idx=Layout==0?(row+r)*512+k*4+j:Layout==1?(k*4+j)*rows+row+r:(k*rows+row+r)*4+j;
#if PIPE>=5
            asm volatile("{ .reg .pred ok; setp.lt.u32 ok,%5,128; @ok ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4]; }" : "=r"(reg[i].x),"=r"(reg[i].y),"=r"(reg[i].z),"=r"(reg[i].w) : "l"(reinterpret_cast<uintptr_t>(x)+sizeof(uint4)*idx),"r"(k):"memory");
#else
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(reg[i].x),"=r"(reg[i].y),"=r"(reg[i].z),"=r"(reg[i].w) : "l"(x+idx));
#endif
        }
    }
}
template<int Layout>
__global__ void native(const uint4 *a,const uint4 *b,float *c,int m){
#if PIPE
    __shared__ uint4 aa[1024],bb[1024];
#else
    __shared__ uint4 sa[512],sb[512];
#endif
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int group=lane/4%4,idx=lane%4+lane/16*4;
    int wm=warp%2*64,wn=warp/2*64;
#if PIPE==9
    int linear=blockIdx.x+blockIdx.y*gridDim.x;
    int m0=(linear/8%gridDim.x)*128;
    int n0=(linear/(8*gridDim.x)*8+linear%8)*128;
#else
    int m0=blockIdx.x*128,n0=blockIdx.y*128;
#endif
    constexpr int U=PIPE>=3?4:8,V=16/U;
    int ra=PIPE>=3?group%2:0, rb=PIPE>=3?group/2:group;
    float acc[U][V][8]={};
#if PIPE
    stage<Layout>(a,aa,m,m0,0);
    stage<Layout>(b,bb,4096,n0,0);
#endif
    for(int k=0;k<128;k++){
#if PIPE
        uint4 *sa=aa+(k&1)*512,*sb=bb+(k&1)*512;
        __syncthreads();
#if PIPE>=2
        uint4 ar[4],br[4];
        int next=PIPE>=5?k+1:(k<127?k+1:k);
        transfer<Layout>(a,aa,ar,m,m0,next,false);
        transfer<Layout>(b,bb,br,4096,n0,next,false);
#else
        if(k<127){
            stage<Layout>(a,aa+((k+1)&1)*512,m,m0,k+1);
            stage<Layout>(b,bb+((k+1)&1)*512,4096,n0,k+1);
        }
#endif
#else
        stage<Layout>(a,sa,m,m0,k);
        stage<Layout>(b,sb,4096,n0,k);
        __syncthreads();
#endif
        #pragma unroll
        for(int j=0;j<4;j++){
#if PIPE>=6
            if(j==2) transfer<Layout>(a,aa+((k+1)&1)*512,ar,m,m0,next,true);
            if(j==3) transfer<Layout>(b,bb+((k+1)&1)*512,br,4096,n0,next,true);
#endif
            uint4 bv[V];
            #pragma unroll
            for(int v=0;v<V;v++)
#if PIPE>=8
                bv[v]=sb[shared_slot(wn+rb*8+idx,j)+64*v];
#else
                bv[v]=sb[shared_slot(wn+rb*8+idx+64/V*v,j)];
#endif
#if PIPE>=7
            uint4 av[U];
            #pragma unroll
            for(int u=0;u<U;u++)
#if PIPE>=8
                av[u]=sa[shared_slot(wm+ra*8+idx,j)+64*u];
#else
                av[u]=sa[shared_slot(wm+ra*8+64/U*u+idx,j)];
#endif
            #pragma unroll
            for(int h=0;h<2;h++){
                #pragma unroll
                for(int u=0;u<U;u++){
                    #pragma unroll
                    for(int l=0;l<V;l++){
                        int v=(u&1)?V-1-l:l;
                        if(h==0) mma884(acc[u][v],av[u].x,av[u].y,bv[v].x,bv[v].y);
                        else mma884(acc[u][v],av[u].z,av[u].w,bv[v].z,bv[v].w);
                    }
                }
            }
#else
            #pragma unroll
            for(int u=0;u<U;u++){
                uint4 av=sa[shared_slot(wm+ra*8+64/U*u+idx,j)];
                #pragma unroll
                for(int v=0;v<V;v++){
                    mma884(acc[u][v],av.x,av.y,bv[v].x,bv[v].y);
                    mma884(acc[u][v],av.z,av.w,bv[v].z,bv[v].w);
                }
            }
#endif
        }
#if PIPE>=2 && PIPE<6
        transfer<Layout>(a,aa+((k+1)&1)*512,ar,m,m0,next,true);
        transfer<Layout>(b,bb+((k+1)&1)*512,br,4096,n0,next,true);
#endif
#if !PIPE
        __syncthreads();
#endif
    }
    #pragma unroll
    for(int u=0;u<U;u++){
        #pragma unroll
        for(int v=0;v<V;v++){
            #pragma unroll
            for(int j=0;j<8;j+=2){
                int r=m0+wm+ra*8+64/U*u+(lane&1)+(j&2)+lane/16*4;
                int s=n0+wn+64/V*v+8*rb+(lane&2)+(j&4);
                *reinterpret_cast<float2*>(c+r*4096+s)=make_float2(acc[u][v][j],acc[u][v][j+1]);
            }
        }
    }
}
