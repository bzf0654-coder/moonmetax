// CPU semantics only. Each logical lane is a coroutine. The scheduler runs
// one CTA, advancing its 64-lane waves to each collective in lock step.
// This model does not simulate GPU clocks, cache traffic or instruction issue.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <vector>
using BF = uint16_t;
using std::min;
struct alignas(8) Pair {
    unsigned x, y;
    unsigned& operator[](int i) { return i ? y : x; }
};
struct alignas(16) Quad { Pair xy, zw; };
struct alignas(16) Frag {
    float data[4];
    float& operator[](int i) { return data[i]; }
};
struct Dim { int x, y; };
static_assert(sizeof(Quad)==16 && sizeof(Frag)==16 && sizeof(Pair)==8);
static_assert(std::endian::native == std::endian::little);

[[noreturn]] inline void fail(const char* reason) {
    std::fprintf(stderr, "model invariant failed: %s\n", reason);
    std::abort();
}

struct Limits {
    const BF *a,*b;
    BF *out;
    size_t na,nb,nc;
    uint8_t *writes;
    bool holds(const BF *base, size_t count, const void* ptr, size_t bytes) const {
        const uintptr_t p=uintptr_t(ptr), lo=uintptr_t(base), high=lo+count*2;
        return p>=lo && p<high && bytes<=high-p;
    }
    void store(BF* ptr, unsigned word) const {
        if (!holds(out,nc,ptr,4) || (uintptr_t(ptr)&3)) fail("output bounds");
        auto &slot=writes[(ptr-out)/2];
        if (__atomic_fetch_add(&slot,1,__ATOMIC_RELAXED)!=0) fail("duplicate store");
        std::memcpy(ptr,&word,4);
    }
};
inline thread_local Limits region;

template<class T>
T read_a(const BF *ptr) {
    if (!region.holds(region.a,region.na,ptr,sizeof(T)) ||
        uintptr_t(ptr)%alignof(T)) fail("A vector access");
    T r; std::memcpy(&r,ptr,sizeof(T)); return r;
}
inline Pair load_pair(const BF *ptr) { return read_a<Pair>(ptr); }
inline Quad load_quad(const BF *ptr) { return read_a<Quad>(ptr); }
template<int bytes>
unsigned load_at(const BF *ptr) {
    static_assert(bytes>=-4096 && bytes<=4095 && bytes%4==0);
    const BF *where=ptr+bytes/2;
    if (!region.holds(region.b,region.nb,where,4) || uintptr_t(where)%4) fail("B pair access");
    unsigned r; std::memcpy(&r,where,4); return r;
}
inline unsigned __builtin_mxc_byte_perm(unsigned x,unsigned y,unsigned mask) {
    if (mask==0x01000504u) return (x&0xffffu)|(y<<16);
    if (mask==0x03020706u) return (x>>16)|(y&0xffff0000u);
    fail("unknown byte permutation");
}
inline unsigned __builtin_mxc_cvt_f32tobf16(float x) {
    unsigned u=std::bit_cast<unsigned>(x);
    if ((u&0x7fffffffu)>0x7f800000u) return 0x7fffu;
    return (u+32767u+((u>>16)&1u))>>16;
}
template<int bytes>
void store_if(BF* ptr, unsigned word, bool valid) {
    static_assert(bytes>=-4096 && bytes<=4095 && bytes%4==0);
    if(valid) region.store(ptr+bytes/2,word);
}
struct Event {
    Pair a,b;
    Frag *dst;
    int site;
};
struct Lane {
    struct promise_type;
    using Handle=std::coroutine_handle<promise_type>;
    struct promise_type {
        Event op{};
        Lane get_return_object(){return {Handle::from_promise(*this)};}
        std::suspend_always initial_suspend() noexcept {return {};}
        std::suspend_always final_suspend() noexcept {return {};}
        void return_void() {}
        void unhandled_exception(){std::terminate();}
        std::suspend_always yield_value(Event next) noexcept {op=next;return {};}
    };
    Handle state;
};
inline float unpack(const Pair &x,int j) {
    unsigned u=j<2?x.x:x.y;
    return std::bit_cast<float>(j%2?(u&0xffff0000u):(u<<16));
}
// K is partitioned into four groups, each lane contributes four BF16 values.
// A lane in each group supplies a row, B supplies a column. Accumulators
// receive the group's four output rows and the lane's column.
inline void apply_mma(const std::array<Event,512>& ops, int base){
    alignas(32) float a[16][16],b[16][16];
    for(int i=0;i<64;i++){
        auto &e=ops[base+i];
        for(int j=0;j<4;j++){
            int k=(i/16)*4+j;
            a[i%16][k]=unpack(e.a,j);
            b[k][i%16]=unpack(e.b,j);
        }
    }
    for(int r=0;r<16;r++){
        alignas(32) float row[16];
        int lane=base+(r/4)*16;
        for(int c=0;c<16;c++)row[c]=(*ops[lane+c].dst)[r%4];
        for(int k=0;k<16;k++){
            #pragma omp simd
            for(int c=0;c<16;c++)row[c]+=a[r][k]*b[k][c];
        }
        for(int c=0;c<16;c++)(*ops[lane+c].dst)[r%4]=row[c];
    }
}
