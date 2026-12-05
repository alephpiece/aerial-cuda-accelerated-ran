#include "runtime.hpp"
#include "tensor_desc.hpp"
#include "tensor_fill.hpp"
#include "tensor_tile.hpp"
#include "tensor_elementwise.hpp"
#include "tensor_reduction.hpp"
#include "convert_tensor.cuh"
#include "modulation_mapper.hpp"
#include "ldpc.hpp"
#include "rng.hpp"
#include "ldpc_reference.hpp"
#include "cufftdx.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static void check(hipError_t e) {
    if(e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
static void phy(cuphyStatus_t s) {
    if(s != CUPHY_STATUS_SUCCESS) throw std::runtime_error("cuPHY status " + std::to_string(s));
}
static void require(bool ok, const std::string& message) {
    if(!ok) throw std::runtime_error(message);
}
template<class T> struct Buffer {
    T* p{}; size_t count;
    explicit Buffer(size_t n): count(n) { check(hipMalloc(&p, n*sizeof(T))); }
    ~Buffer() { if(p) hipFree(p); }
    Buffer(const Buffer&) = delete;
    std::vector<T> read() const {
        std::vector<T> v(count); check(hipMemcpy(v.data(),p,count*sizeof(T),hipMemcpyDeviceToHost)); return v;
    }
    void write(const std::vector<T>& v) {
        require(v.size()==count,"buffer size"); check(hipMemcpy(p,v.data(),count*sizeof(T),hipMemcpyHostToDevice));
    }
};
static tensor_desc descriptor(cuphyDataType_t type, std::initializer_list<int> dims) {
    tensor_desc d; require(d.set(type, dims.size(), dims.begin(), nullptr),"invalid descriptor"); return d;
}

__global__ void warp_test(uint32_t* out) {
    unsigned rank=threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z);
    unsigned lane=rank%32;
    out[rank*6] = cuphyHipBallot32(0xffffffffu, (lane%3)==(rank/32)%3);
    out[rank*6+1] = cuphyHipShuffle32(0xffffffffu, rank, 0);
    out[rank*6+2] = cuphyHipShuffleXor32(0xffffffffu, rank, 7, 8);
    out[rank*6+3] = cuphyHipShuffleDown32(0xffffffffu, rank, 1);
    out[rank*6+4] = cuphyHipActiveMask32();
    out[rank*6+5] = 0;
    if(lane<8) out[rank*6+5] = cuphyHipBallot32(0xff, lane%2);
}
__global__ void match_test(uint32_t* out) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = threadIdx.x >> 5;
    const uint32_t value = group == 3 ? 7u : (lane + group) % 5u;
    out[threadIdx.x * 2] = cuphyHipMatchAny32(0xffffffffu, value);
    int all_equal = 0;
    out[threadIdx.x * 2 + 1] = cuphyHipMatchAll32(0xffffffffu, value, &all_equal);
}
static void validate_warps() {
    Buffer<uint32_t> out(128*6);
    for(dim3 block: {dim3(128),dim3(8,16),dim3(8,4,4)}) {
        warp_test<<<1,block>>>(out.p); check(hipGetLastError());
        auto v=out.read();
        for(unsigned t=0;t<128;++t) {
            uint32_t mask=0; for(unsigned l=0;l<32;++l) if(l%3==(t/32)%3) mask|=1u<<l;
            require(v[t*6]==mask,"Wave64 ballot half isolation");
            require(v[t*6+1]==t/32*32,"Wave64 shuffle half isolation");
            require(v[t*6+2]==(t^7),"8-lane shuffle");
            require(v[t*6+3]==(t%32==31?t:t+1),"shuffle boundary");
            require(v[t*6+4]==0xffffffffu,"active mask");
            require(v[t*6+5]==(t%32<8?0xaau:0u),"partial ballot");
        }
    }
    Buffer<uint32_t> matches(128 * 2);
    match_test<<<1, 128>>>(matches.p); check(hipGetLastError());
    const auto m = matches.read();
    for(unsigned t = 0; t < 128; ++t) {
        uint32_t expected = 0;
        for(unsigned lane = 0; lane < 32; ++lane)
            if(t / 32 == 3 || (lane + t / 32) % 5 == (t % 32 + t / 32) % 5)
                expected |= 1u << lane;
        require(m[t * 2] == expected, "Wave64 match_any equivalence class");
        require(m[t * 2 + 1] == (t / 32 == 3 ? 0xffffffffu : 0u),
                "Wave64 match_all predicate");
    }
    std::puts("PASS Wave64 logical groups: CTAs, masks, shuffles, ballot and match");
}

__global__ void atomic16_test(uint32_t* packed, uint32_t* result) {
    auto* halves = reinterpret_cast<uint16_t*>(packed);
    if(threadIdx.x == 0) {
        result[0] = cuphyHipAtomicCAS16(halves, 7, 11);
        result[1] = cuphyHipAtomicCAS16(halves + 1, 9, 13);
    }
}
static void validate_atomic16() {
    Buffer<uint32_t> packed(1), result(2);
    packed.write({uint32_t(9u << 16) | 7u});
    atomic16_test<<<1, 1>>>(packed.p, result.p); check(hipGetLastError());
    const auto old = result.read();
    require(old[0] == 7 && old[1] == 9, "16-bit CAS return values");
    require(packed.read()[0] == (uint32_t(13u << 16) | 11u), "16-bit CAS packed update");
    std::puts("PASS gfx936 16-bit atomicCAS compatibility");
}

template<unsigned N, unsigned EPT>
using TestFFT = decltype(cufftdx::Size<N>() + cufftdx::Precision<float>() +
    cufftdx::Type<cufftdx::fft_type::c2c>() +
    cufftdx::Direction<cufftdx::fft_direction::inverse>() +
    cufftdx::FFTsPerBlock<1>() + cufftdx::ElementsPerThread<EPT>() +
    cufftdx::SM<936>() + cufftdx::Block());

template<unsigned N, unsigned EPT>
__global__ void fft_test(const cufftdx::complex<float>* input,
                         cufftdx::complex<float>* output) {
    using FFT = TestFFT<N, EPT>;
    extern __shared__ unsigned char shared[];
    typename FFT::value_type values[FFT::storage_size];
    #pragma unroll
    for(unsigned i = 0; i < FFT::storage_size; ++i)
        values[i] = input[N * blockIdx.x + threadIdx.x +
                          i * FFT::max_threads_per_block];
    FFT().execute(values, shared);
    #pragma unroll
    for(unsigned i = 0; i < FFT::storage_size; ++i)
        output[N * blockIdx.x + threadIdx.x +
               i * FFT::max_threads_per_block] = values[i];
}

template<unsigned N, unsigned EPT>
static void validate_fft_size() {
    using value = cufftdx::complex<float>;
    using FFT = TestFFT<N, EPT>;
    std::vector<value> input(N), expected(N);
    for(unsigned i = 0; i < N; ++i) {
        input[i].x = std::sin(float(i) * .071f) + float(int(i % 11) - 5) * .03f;
        input[i].y = std::cos(float(i) * .037f) - float(int(i % 7) - 3) * .02f;
    }
    for(unsigned k = 0; k < N; ++k) {
        double real = 0, imag = 0;
        for(unsigned n = 0; n < N; ++n) {
            const double angle = 6.2831853071795864769 * double(k) * double(n) / N;
            real += input[n].x * std::cos(angle) - input[n].y * std::sin(angle);
            imag += input[n].x * std::sin(angle) + input[n].y * std::cos(angle);
        }
        expected[k] = {float(real), float(imag)};
    }
    Buffer<value> in(N), out(N); in.write(input);
    fft_test<N, EPT><<<1, FFT::block_dim, FFT::shared_memory_size>>>(in.p, out.p);
    check(hipGetLastError()); const auto actual = out.read();
    float max_error = 0;
    for(unsigned i = 0; i < N; ++i) {
        max_error = std::max(max_error, std::abs(actual[i].x - expected[i].x));
        max_error = std::max(max_error, std::abs(actual[i].y - expected[i].y));
    }
    require(max_error < 2e-4f * N, "block inverse FFT N=" + std::to_string(N) +
            " max error=" + std::to_string(max_error));
}
static void validate_fft() {
    validate_fft_size<256, 4>();
    validate_fft_size<1024, 16>();
    std::puts("PASS gfx936 block FFT: N=256/1024 against CPU DFT");
}
static void benchmark_fft() {
    constexpr unsigned N = 1024, EPT = 16, BLOCKS = 128, ITERATIONS = 200;
    using FFT = TestFFT<N, EPT>;
    using value = typename FFT::value_type;
    Buffer<value> in(N * BLOCKS), out(N * BLOCKS);
    std::vector<value> data(N * BLOCKS);
    for(unsigned i = 0; i < data.size(); ++i)
        data[i] = {float(int(i % 19) - 9) * .03f,
                   float(int(i % 13) - 6) * .02f};
    in.write(data);
    for(int i = 0; i < 20; ++i)
        fft_test<N, EPT><<<BLOCKS, FFT::block_dim, FFT::shared_memory_size>>>(in.p, out.p);
    hipEvent_t start, stop; check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    check(hipEventRecord(start));
    for(unsigned i = 0; i < ITERATIONS; ++i)
        fft_test<N, EPT><<<BLOCKS, FFT::block_dim, FFT::shared_memory_size>>>(in.p, out.p);
    check(hipEventRecord(stop)); check(hipEventSynchronize(stop));
    float ms; check(hipEventElapsedTime(&ms, start, stop));
    std::printf("BENCH FFT N=%u blocks=%u us_per_batch=%.3f transforms_per_second=%.0f\n",
                N, BLOCKS, ms * 1000 / ITERATIONS,
                double(BLOCKS * ITERATIONS) / (ms / 1000));
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
}

static void validate_tensors() {
    for(int n: {1,31,32,33,63,64,65,1023,4097}) {
        auto d=descriptor(CUPHY_R_32F,{n,3});
        Buffer<float> a(n*3),b(n*3),out(n*3);
        std::vector<float> x(n*3); for(int i=0;i<n*3;++i) x[i]=(i%17)-8;
        a.write(x);
        cuphyVariant_t val{}; val.type=CUPHY_R_32F; val.value.r32f=2;
        phy(cuphy_i::tensor_fill(d,b.p,val,0));
        for(float v:b.read()) require(v==2,"tensor_fill");
        phy(cuphy_i::tensor_elementwise(d,out.p,d,a.p,nullptr,&d,b.p,nullptr,CUPHY_ELEMWISE_ADD,0));
        auto y=out.read(); for(int i=0;i<n*3;++i) require(y[i]==x[i]+2,"tensor add");
        auto dh=descriptor(CUPHY_R_16F,{n,3}); Buffer<__half> h(n*3);
        phy(convert_tensor_layout(dh,h.p,d,a.p,0));
        phy(convert_tensor_layout(d,out.p,dh,h.p,0));
        y=out.read(); require(y==x,"float/half roundtrip");
        auto dr=descriptor(CUPHY_R_32F,{1,3}); Buffer<float> sums(3);
        phy(cuphy_i::tensor_reduction(dr,sums.p,d,a.p,CUPHY_REDUCTION_SUM,0,0,nullptr,0));
        auto r=sums.read(); for(int col=0;col<3;++col) {
            float expected=0; for(int row=0;row<n;++row) expected+=x[row+col*n];
            require(r[col]==expected,"tensor reduction");
        }
    }
    auto src=descriptor(CUPHY_R_32F,{3,2}); auto dst=descriptor(CUPHY_R_32F,{6,6});
    Buffer<float> a(6),b(36); a.write({1,2,3,4,5,6}); int extents[]={2,3};
    phy(cuphy_i::tensor_tile(dst,b.p,src,a.p,2,extents,0)); auto v=b.read();
    for(int j=0;j<6;++j) for(int i=0;i<6;++i) require(v[i+j*6]==1+i%3+3*(j%2),"tensor tile");
    std::puts("PASS fill, add, FP32/FP16 conversion, reduction, tile: CPU references");
}

static unsigned bit(const uint32_t* p,int i) { return (p[i/32]>>(i%32))&1; }
static void validate_modulation() {
    for(int q:{1,2,4,6,8}) for(int n:{257,4097}) {
        int words=(n*q+31)/32;
        auto db=descriptor(CUPHY_BIT,{words*32,3}); auto ds=descriptor(CUPHY_C_32F,{n,3});
        Buffer<uint32_t> bits(words*3);Buffer<float2> symbols(n*3);
        std::vector<uint32_t> input(words*3,0);
        for(int c=0;c<3;++c) for(int i=0;i<n;++i) {
            unsigned code=(i+c*17)% (1<<q);
            for(int j=0;j<q;++j) input[c*words+(i*q+j)/32]|=((code>>j)&1)<<((i*q+j)%32);
        }
        bits.write(input);phy(cuphy_i::symbol_modulate(ds,symbols.p,db,bits.p,q,0));
        auto out=symbols.read();
        for(int c=0;c<3;++c) for(int i=0;i<n;++i) for(int axis=0;axis<2;++axis) {
            auto sign=[&](int j) {return 1-2*int(bit(input.data()+c*words,i*q+j));};
            float expected;
            if(q==1) expected=sign(0)/std::sqrt(2.f);
            else {
                int amp=1;
                for(int j=q/2-1;j>=1;--j) amp=(1<<(q/2-j))-sign(2*j+axis)*amp;
                expected=sign(axis)*amp/std::sqrt(2.f*((1<<q)-1)/3.f);
            }
            float actual=axis?out[c*n+i].y:out[c*n+i].x;
            require(std::abs(actual-expected)<2e-6f,"modulation Q="+std::to_string(q)+" i="+std::to_string(i));
        }
    }
    std::puts("PASS BPSK/QPSK/16/64/256-QAM: every constellation point, partial words and multiple batches");
}

static void validate_rng() {
    constexpr int n=65536; auto d=descriptor(CUPHY_R_32F,{n});Buffer<float> a(n),b(n);
    cuphy_i::rng r1(12345,0),r2(12345,0);
    cuphyVariant_t zero{},one{};zero.type=one.type=CUPHY_R_32F;one.value.r32f=1;
    phy(r1.uniform(d,a.p,zero,one,0));phy(r2.uniform(d,b.p,zero,one,0));
    auto x=a.read();require(x==b.read(),"RNG reproducibility");
    double mean=0;for(float v:x) {require(v>=0 && v<=1,"RNG uniform bounds");mean+=v/n;}
    require(std::abs(mean-.5)<.01,"RNG uniform mean");
    phy(r1.normal(d,a.p,zero,one,0));x=a.read();mean=0;double var=0;
    for(float v:x) {require(std::isfinite(v),"RNG finite normal");mean+=v/n;var+=double(v)*v/n;}
    require(std::abs(mean)<.03 && std::abs(var-1)<.04,"RNG normal moments");
    std::puts("PASS HIP RNG: fixed-seed reproducibility, uniform range and Gaussian moments");
}

static void launch(const cuphyHipKernelNodeParams& c) {
    check(hipModuleLaunchKernel(c.func,c.gridDimX,c.gridDimY,c.gridDimZ,
          c.blockDimX,c.blockDimY,c.blockDimZ,c.sharedMemBytes,0,c.kernelParams,c.extra));
}

static double validate_ldpc(int bg,int z,int cb,bool puncture,int iterations=0,int block_override=0) {
    const int kb=bg==1?22:10, rows=bg==1?46:42, k=kb*z, offset=puncture?2*z:0;
    const int n=(kb+rows)*z-offset, kw=(k+31)/32,nw=(n+31)/32;
    auto di=descriptor(CUPHY_BIT,{kw*32,cb}),dout=descriptor(CUPHY_BIT,{nw*32,cb});
    Buffer<uint32_t> in(kw*cb),out(nw*cb);
    std::vector<uint32_t> x(kw*cb,0); uint32_t random=0x12345678;
    for(int c=0;c<cb;++c) for(int i=0;i<k;++i) {
        random^=random<<13;random^=random>>17;random^=random<<5;
        x[c*kw+i/32]|=(random&1)<<(i%32);
    }
    in.write(x); check(hipMemset(out.p,0xa5,nw*cb*sizeof(uint32_t)));
    Buffer<ldpcEncodeDescr_t> device_desc(PDSCH_MAX_HET_LDPC_CONFIGS_SUPPORTED);
    Buffer<LDPC_output_t> device_ws(2);
    std::vector<ldpcEncodeDescr_t> host_desc(PDSCH_MAX_HET_LDPC_CONFIGS_SUPPORTED);
    alignas(LDPC_output_t) unsigned char host_ws[2*sizeof(LDPC_output_t)]{};
    cuphyLDPCEncodeLaunchConfig cfg{};
    phy(cuphySetupLDPCEncode(&cfg,&di,in.p,&dout,out.p,bg,z,puncture,0,0,0,1,nullptr,nullptr,
                            host_ws,device_ws.p,host_desc.data(),device_desc.p,1,0));
    if(!block_override)
        require(cfg.m_kernelNodeParams.blockDimX ==
                (cb >= 256 ? (z == 2 ? 256u : 512u) : (z >= 288 ? 1024u : 512u)),
                "BW100 LDPC adaptive CTA selection");
    if(block_override) cfg.m_kernelNodeParams.blockDimX=block_override;
    launch(cfg.m_kernelNodeParams); check(hipDeviceSynchronize()); auto y=out.read();
    auto codebit=[&](int c,int i) { return i<offset?bit(x.data()+c*kw,i):bit(y.data()+c*nw,i-offset); };
    using namespace ldpc_reference;
    int zi=bg1_Z_shift_index[z];
    const int* rp=bg==1?bg1_csr_row_array:bg2_csr_row_array;
    const int* ci=bg==1?bg1_csr_col_array:bg2_csr_col_array;
    const int* shift=bg==1?bg1_shift_Z[zi]:bg2_shift_Z[zi];
    std::string label=" BG="+std::to_string(bg)+" Z="+std::to_string(z)+" CB="+std::to_string(cb)+" puncture="+std::to_string(puncture);
    for(int c=0;c<cb;++c) {
        for(int i=offset;i<k;++i) require(codebit(c,i)==bit(x.data()+c*kw,i),"LDPC systematic"+label);
        for(int row=0;row<rows;++row) for(int i=0;i<z;++i) {
            unsigned syndrome=0;
            for(int edge=rp[row];edge<rp[row+1];++edge)
                syndrome^=codebit(c,ci[edge]*z+(i+shift[edge])%z);
            require(syndrome==0,"LDPC nonzero parity syndrome"+label+" row="+std::to_string(row));
        }
    }
    double us=0;
    if(iterations) {
        for(int i=0;i<20;++i) launch(cfg.m_kernelNodeParams);
        hipEvent_t start,stop; check(hipEventCreate(&start));check(hipEventCreate(&stop));
        check(hipEventRecord(start)); for(int i=0;i<iterations;++i) launch(cfg.m_kernelNodeParams);
        check(hipEventRecord(stop));check(hipEventSynchronize(stop));
        float ms;check(hipEventElapsedTime(&ms,start,stop)); us=ms*1000/iterations;
        check(hipEventDestroy(start));check(hipEventDestroy(stop));
        std::printf("BENCH LDPC BG=%d Z=%d CB=%d block=%u us=%.3f info_Gbps=%.3f\n",bg,z,cb,cfg.m_kernelNodeParams.blockDimX,us,k*cb/us/1000);
    }
    return us;
}

int main(int argc,char** argv) {
    try {
        int device=0; bool quick=false,bench=false,bench_boundary=false;
        for(int i=1;i<argc;++i) {
            std::string a=argv[i];
            if(a=="--device" && i+1<argc) device=std::stoi(argv[++i]);
            else if(a=="--quick") quick=true;
            else if(a=="--bench") bench=true;
            else if(a=="--bench-boundary") bench_boundary=true;
            else throw std::runtime_error("Usage: cuphy_hip_validation [--device N] [--quick] [--bench] [--bench-boundary]");
        }
        check(hipSetDevice(device)); hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,device));
        std::printf("Device %d: %s arch=%s wave=%d CUs=%d VRAM=%zu MiB\n",device,p.name,p.gcnArchName,p.warpSize,p.multiProcessorCount,p.totalGlobalMem/(1024*1024));
        require(std::string(p.gcnArchName).find("gfx936")==0 && p.warpSize==64,"BW100 gfx936 Wave64 required");
        validate_warps();validate_atomic16();validate_fft();validate_tensors();validate_modulation();validate_rng();
        int cases=0;
        for(int bg:{1,2}) for(int z=2;z<=384;++z) {
            if(ldpc_reference::bg1_Z_shift_index[z]<0) continue;
            if(quick && z!=2 && z!=52 && z!=384) continue;
            for(bool puncture:{false,true}) for(int cb:{1,3}) {validate_ldpc(bg,z,cb,puncture);++cases;}
        }
        std::printf("PASS LDPC: %d cases, systematic bits and every parity-check equation\n",cases);
        for(int bg:{1,2}) {
            validate_ldpc(bg,2,256,false);
            validate_ldpc(bg,288,128,false);
            validate_ldpc(bg,384,256,false);
        }
        std::puts("PASS LDPC BW100 adaptive 256/512/1024-thread launches: BG1/BG2");
        if(bench) benchmark_fft();
        if(bench) for(int bg:{1,2}) for(int z:{2,4,8,52,128,256,352,384})
            for(int cb:{1,4,64,128,256}) for(int block:{128,256,512,1024})
                validate_ldpc(bg,z,cb,false,1000,block);
        if(bench_boundary) for(int bg:{1,2}) for(int z:{224,240,288,320})
            for(int cb:{1,64,128,256}) for(int block:{512,1024})
                validate_ldpc(bg,z,cb,false,1000,block);
        std::puts("ALL SELECTED TESTS PASSED");return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1;}
}
