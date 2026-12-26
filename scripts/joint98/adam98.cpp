// Mirror clip_by_global_norm(1), scale_by_adam(), scale_by_learning_rate(), layer multipliers.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstddef>
template<bool B>
static inline float read_gradient(const void* ptr, size_t i) {
    if (!B) return static_cast<const float*>(ptr)[i];
    uint32_t bits = uint32_t(static_cast<const uint16_t*>(ptr)[i]) << 16;
    float f;
    std::memcpy(&f,&bits,sizeof(f));
    return f;
}
template<bool B>
static void apply(size_t n, float* __restrict p, float* __restrict m, float* __restrict v,
                  const void* __restrict g, float divisor, float corr1, float corr2, float lr, float rate) {
    #pragma omp parallel for simd if(n>=131072) num_threads(12) schedule(static)
    for(size_t i=0;i<n;++i){
        float grad = read_gradient<B>(g,i)/divisor;
        float mu = 0.1f*grad + 0.9f*m[i];
        float nu = 0.001f*(grad*grad) + 0.999f*v[i];
        m[i]=mu;
        v[i]=nu;
        float d=(mu/corr1)/(std::sqrt(nu/corr2)+1.0e-8f);
        p[i]+=(-lr*d)*rate;
    }
}
extern "C" void adam(size_t n, float *p, float *m, float *v, const void* g, int bf,
                       float divisor, float corr1, float corr2, float lr, float rate){
    if (bf) apply<true>(n,p,m,v,g,divisor,corr1,corr2,lr,rate);
    else apply<false>(n,p,m,v,g,divisor,corr1,corr2,lr,rate);
}
extern "C" void castbf(size_t n, const float* __restrict src, uint16_t* __restrict dst){
    #pragma omp parallel for simd if(n>=131072) num_threads(12) schedule(static)
    for(size_t i=0;i<n;++i){
        uint32_t bits;
        std::memcpy(&bits,src+i,4);
        dst[i] = uint16_t((bits+0x7fff+((bits>>16)&1u))>>16);
    }
}
