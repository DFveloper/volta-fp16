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

template<int Layout>
__device__ void stage(const uint4 *x,uint4 *sm,int rows,int row,int k){
    #pragma unroll
    for(int i=0;i<4;i++){
        int r=Layout==1?threadIdx.x:threadIdx.x/4+i*32;
        int j=Layout==1?i:threadIdx.x%4;
        int idx=Layout==0?(row+r)*512+k*4+j:Layout==1?(k*4+j)*rows+row+r:(k*rows+row+r)*4+j;
        sm[4*r+(j^(r%4))]=x[idx];
    }
}
template<int Layout>
__global__ void native(const uint4 *a,const uint4 *b,float *c,int m){
    __shared__ uint4 sa[512],sb[512];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int group=lane/4%4,idx=lane%4+lane/16*4;
    int wm=warp%2*64,wn=warp/2*64;
    int m0=blockIdx.x*128,n0=blockIdx.y*128;
    float acc[8][2][8]={};
    for(int k=0;k<128;k++){
        stage<Layout>(a,sa,m,m0,k);
        stage<Layout>(b,sb,4096,n0,k);
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j++){
            uint4 bv[2];
            #pragma unroll
            for(int v=0;v<2;v++)
                bv[v]=sb[4*(wn+group*8+idx+32*v)+(j^(idx%4))];
            #pragma unroll
            for(int u=0;u<8;u++){
                uint4 av=sa[4*(wm+8*u+idx)+(j^(idx%4))];
                #pragma unroll
                for(int v=0;v<2;v++){
                    mma884(acc[u][v],av.x,av.y,bv[v].x,bv[v].y);
                    mma884(acc[u][v],av.z,av.w,bv[v].z,bv[v].w);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int u=0;u<8;u++){
        #pragma unroll
        for(int v=0;v<2;v++){
            #pragma unroll
            for(int j=0;j<8;j+=2){
                int r=m0+wm+8*u+(lane&1)+(j&2)+lane/16*4;
                int s=n0+wn+32*v+8*group+(lane&2)+(j&4);
                *reinterpret_cast<float2*>(c+r*4096+s)=make_float2(acc[u][v][j],acc[u][v][j+1]);
            }
        }
    }
}
