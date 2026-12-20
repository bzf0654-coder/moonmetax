///|
/// Each of eight 64-lane waves owns its B and FP32 accumulators.
/// Two 20 KiB A panels use 32 KiB page spacing to toggle one address bit.
fn panel_schedule() -> Schedule {
  {
    block_m: 160,
    block_n: 256,
    block_k: 64,
    warps: 8,
    stages: 2,
    shared_estimate: 65536,
    mode: "maca_mma",
    reason: "shared A, wave-private B, interleaved 16x16x16 BF16 matrix instructions",
  }
}

///|
/// The signed byte displacement for adjacent B rows and C stores is ±n.
/// The two input spans must also fit their own 4 GiB segments at launch.
fn panel_eligible(op : Operator, device : Device) -> Bool {
  let s = panel_schedule()
  device.name == "metax-c500" &&
  device.warp_size == 64 &&
  device.matrix_bf16 &&
  device.shared_bytes >= s.shared_estimate &&
  device.max_block_elements >= s.block_m * s.block_n &&
  op.kind is Matmul &&
  op.dtype == BF16 &&
  op.m > 0 &&
  op.n % s.block_n == 0 &&
  op.n <= 4095 &&
  op.k % s.block_k == 0
}

///|
fn panel_manifest(op : Operator, enabled : Bool, layout : String) -> Json {
  let s = panel_schedule()
  {
    "enabled": enabled,
    "arch": "xcore1000",
    "schedule": schedule_json(s),
    "grid": if enabled {
      [op.n / s.block_n, ceil_div(op.m, s.block_m)]
    } else {
      [0, 0]
    },
    "layout": "row_major",
    "panel_layout": layout,
    "alignment_bytes": 16,
    "input_segment_bits": 32,
    "min_active_blocks_per_mp": 1,
    "workspace_bytes": 0,
    "route": if enabled {
      "require nonzero measured occupancy, dense strides, pointer alignment and both input spans"
    } else {
      "use fallback: requires m>0, n divisible by 256 and <=4095, k divisible by 64, 40960 tile elements and 65536 shared bytes"
    },
  }
}

///|
/// Two 8-byte halves move together on the LDS path. Use the typed shared
/// object here. A byte pointer can lower to sixteen byte loads on MACA.
fn panel_read(
  page : String,
  h : Int32,
  p : Int32,
  bank : Int32,
  tmp : String,
  use_xor : Bool,
) -> String {
  let slot = if use_xor {
    "[rg][rx^\{4*h}]"
  } else {
    "[group][(group+lane+\{4*h})&15]"
  }
  let addr = "&panels[\{page}].v[\{h}][\{p}]\{slot}"
  let dst = "frag[\{bank}]"
  let (lo, hi) = panel_halves(use_xor, h)
  "{ Quad \{tmp}; __builtin_memcpy(&\{tmp},\{addr},sizeof(Quad)); \{dst}[\{2*p}]=\{tmp}.\{lo}; \{dst}[\{2*p+1}]=\{tmp}.\{hi}; }"
}

///|
/// The upper two K16 groups have the two halves reversed in the XOR layout.
/// Select components here so no lane-dependent exchange is needed in the loop.
fn panel_halves(use_xor : Bool, h : Int32) -> (String, String) {
  if use_xor && h >= 2 {
    ("zw", "xy")
  } else {
    ("xy", "zw")
  }
}

///|
fn panel_write(page : String, j : Int32, use_xor : Bool) -> String {
  if j == 4 {
    if use_xor {
      return "panels[\{page}].v[lane/4][4][tg][tx].data[(t/256)^(lane/8)]=tail;"
    }
    return "panels[\{page}].v[lane/4][4][lane%4][((lane+t/16)&15)].data[t/256]=tail;"
  }
  let part = j % 2
  let half = if part == 0 { "xy" } else { "zw" }
  if use_xor {
    return "panels[\{page}].v[kk/4][\{2*(j/2)}+wr/32][wg^\{part}][wx^\{part}].data[((wr/16)&1)^(kk/8)]=cache[\{j/2}].\{half};"
  }
  "panels[\{page}].v[kk/4][\{2*(j/2)}+wr/32][kk%4+\{part}][((kk+\{part}+wr)&15)].data[(wr/16)&1]=cache[\{j/2}].\{half};"
}

///|
fn panel_perm(dst : String, h : Int32, j : Int32) -> String {
  let mask = if j % 2 == 0 { "0x01000504u" } else { "0x03020706u" }
  let lo = j / 2 * 2
  let input = "words[\{h}]"
  "\{dst}[\{j%2}][\{j/2}]=__builtin_mxc_byte_perm(\{input}[\{lo}],\{input}[\{lo+1}],\{mask});"
}

///|
fn panel_mma(row : Int32, column : Int32, bank : Int32, rhs : String) -> String {
  let sum = "sum[\{row}][\{column}]"
  "\{sum}=__builtin_mxc_mma_16x16x16bf16(frag[\{bank}][\{row}],\{rhs}[\{column}],\{sum});"
}

///|
fn panel_fetch(lines : Array[String], walk : Int32, initial : Bool) -> Unit {
  let prefix = if initial { "    " } else { "        " }
  let addr = if initial {
    "bp+(0+\{16*(walk/2)+2*(walk%2)})*n+n/2"
  } else {
    "reinterpret_cast<const BF*>(__builtin_bit_cast(uintptr_t,walk\{walk}))"
  }
  for j in 0..<2 {
    let delta = if j == 0 { "-n" } else { "n" }
    lines.push(
      "\{prefix}words[\{walk/2}][\{2*(walk%2)+j}]=load_at<\{delta}>(\{addr});",
    )
  }
}

///|
fn panel_reload(h : Int32, p : Int32, use_xor : Bool) -> String {
  let dst = "frag[\{h%2}]"
  let addr = "mem+rb\{h}+\{1024*p}"
  let (lo, hi) = panel_halves(use_xor, h)
  "        { Quad both=*reinterpret_cast<const Quad*>(\{addr}); \{dst}[\{2*p}]=both.\{lo}; \{dst}[\{2*p+1}]=both.\{hi}; }"
}

///|
fn panel_stage(j : Int32) -> String {
  let (addr, src) = if j == 4 {
    ("mem+wb2+0", "tail")
  } else {
    let half = if j % 2 == 0 { "xy" } else { "zw" }
    ("mem+wb\{j%2}+\{2048*(j/2)}", "cache[\{j/2}].\{half}")
  }
  "        *reinterpret_cast<Pair*>(\{addr})=\{src};"
}

///|
/// Interleave the next panel with eighty MMAs. Flip each shared pointer
/// after its last use. All waves rendezvous before reading the new page.
fn panel_body(lines : Array[String], use_xor : Bool) -> Unit {
  let fence = "        asm volatile(\";\");"
  let load_b = [18, 25, 31, 39, 48, 56, 65, 74]
  let load_a = ["cache[0]=load_quad", "cache[1]=load_quad", "tail=load_pair"]
  for i in 0..<80 {
    let h = i / 20
    let slot = i % 20
    let next = (h + 1) % 4
    if slot == 0 {
      lines.push("        // K fragment \{h}")
    }
    for j in 0..<8 {
      if i == load_b[j] - 9 {
        lines.push("        walk\{j}.x+=2u*Step*n;")
        lines.push("        asm volatile(\";\" : \"+r\"(walk\{j}));")
      }
    }
    if i == 64 {
      lines.push("        __syncthreadshared();")
    }
    if i % 5 == 1 && i <= 11 {
      let j = i / 5
      lines.push(fence)
      lines.push("        aw\{j}.x+=2u*Step;")
      lines.push("        asm volatile(\";\" : \"+r\"(aw\{j}));")
      lines.push(
        "        \{load_a[j]}(reinterpret_cast<const BF*>(__builtin_bit_cast(uintptr_t,aw\{j})));",
      )
      lines.push(fence)
    }
    if i == 16 || i == 25 {
      lines.push(fence)
      lines.push("")
      lines.push(fence)
    }
    if slot % 4 == 1 && i != 61 {
      lines.push(fence)
      lines.push(panel_reload(next, slot / 4, use_xor))
      lines.push(fence)
    }
    if slot % 5 == 2 {
      lines.push("        " + panel_perm("col[\{next%2}]", next, slot / 5))
    }
    for j in 0..<8 {
      if i == load_b[j] {
        lines.push(fence)
        panel_fetch(lines, j, false)
        lines.push(fence)
      }
    }
    if i >= 36 && i <= 56 && i % 5 == 1 {
      lines.push(fence)
      lines.push(panel_stage((i - 36) / 5))
      lines.push(fence)
    }
    if i == 65 {
      lines.push(fence)
      lines.push(panel_reload(0, 0, use_xor))
      lines.push(fence)
    }
    let flip = if slot == 18 {
      "rb\{next}"
    } else if i >= 47 && i <= 57 && i % 5 == 2 {
      "wb\{(i-47)/5}"
    } else {
      ""
    }
    if flip != "" {
      lines.push(
        "        \{flip}^=32768u; asm volatile(\";\" : \"+r\"(\{flip}));",
      )
    }
    lines.push("        " + panel_mma(slot / 2, slot % 2, h % 2, "col[\{h%2}]"))
  }
}

///|
/// Drain one pair of row fragments at a time to overlap final MMAs with
/// rounding and stores. For m not divisible by four, guard individual rows.
fn panel_drain(lines : Array[String], use_xor : Bool) -> Unit {
  let last_page =
    #|    }
    #|    constexpr int prev=(k/Step-1)&1;
    #|    Pair bfinal[4][2];
    #|    bfinal[0][0]=col[0][0]; bfinal[0][1]=col[0][1];
  lines.push(last_page)
  for h in 1..<4 {
    for j in 0..<4 {
      lines.push("    " + panel_perm("bfinal[\{h}]", h, j))
    }
  }
  for p in 0..<5 {
    for h in 0..<4 {
      let bank = if h == 0 { 0 } else { 1 }
      if h > 0 {
        lines.push("    " + panel_read("prev", h, p, bank, "q", use_xor))
      }
      for r in 0..<2 {
        for col in 0..<2 {
          lines.push("    " + panel_mma(2 * p + r, col, bank, "bfinal[\{h}]"))
        }
      }
    }
    for row in (2 * p)..<(2 * p + 2) {
      let store =
        $|    asm volatile(";");
        $|    {
        $|        constexpr int i=\{row};
        $|        const int row=row0+16*i+4*group;
        $|        if constexpr ((m%4)==0) {
        $|            constexpr bool complete=m%Rows==0 || (i+1)*16<=m%Rows;
        $|            BF* base=c+(complete?row:min(row,m-4))*n+col0;
        $|            store_if<-n>(base+0*n+n/2,quantize(sum[i][0][0],sum[i][1][0]),complete || row<m);
        $|            store_if<n>(base+0*n+n/2,quantize(sum[i][0][1],sum[i][1][1]),complete || row<m);
        $|            store_if<-n>(base+2*n+n/2,quantize(sum[i][0][2],sum[i][1][2]),complete || row<m);
        $|            store_if<n>(base+2*n+n/2,quantize(sum[i][0][3],sum[i][1][3]),complete || row<m);
        $|        } else if(row<m) {
        $|            #pragma unroll
        $|            for(int j=0;j<4;j++) if ((m%4)==0 || row+j<m)
        $|                *reinterpret_cast<unsigned*>(c+(row+j)*n+col0)=quantize(sum[i][0][j],sum[i][1][j]);
        $|        }
        $|    }
      lines.push(store)
    }
  }
}

///|
/// Lower a validated dense product. Emit fixed constants from integer
/// extents only, keeping user-provided names out of executable source.
fn emit_panel(op : Operator, use_xor : Bool) -> String {
  let lines : Array[String] = []
  let preamble =
    #|#include <mcr/mc_runtime.h>
    #|#include <common/maca_bfloat16.h>
    #|#include <stdint.h>
    #|
    #|using BF = __maca_bfloat16;
    #|using Pair = unsigned __attribute__((ext_vector_type(2)));
    #|using Frag = float __attribute__((ext_vector_type(4)));
    #|
    #|// All 64 lanes take part in each row-panel multiply. B fragments are
    #|// private to a wave, while all waves read the same A panel.
    #|constexpr int Rows = 160, Cols = 256, Step = 64;
    #|constexpr int Waves = Cols / 32;
    #|constexpr int Lines = Rows / 16;
    #|constexpr int Pulls = Lines * 4 / Waves;
    #|static_assert(Pulls * Waves == 4 * Lines, "integral A ownership");
    #|using Quad = unsigned __attribute__((ext_vector_type(4),may_alias));
    #|struct alignas(16) Cell {Pair data[2];};
    #|struct Panel { Cell v[4][Lines/2][4][16]; unsigned char gap[12288]; };
    #|
    #|__device__ __forceinline__ Pair load_pair(const BF* ptr) {
    #|    return __builtin_mxc_ldg_b64(const_cast<BF*>(ptr),0,-1,true,true,false,false);
    #|}
    #|
    #|__device__ __forceinline__ Quad load_quad(const BF* ptr) {
    #|    return __builtin_mxc_ldg_b128(const_cast<BF*>(ptr),0,-1,true,true,false,false);
    #|}
    #|
    #|template<int delta>
    #|__device__ __forceinline__ unsigned load_at(const BF* ptr) {
    #|    static_assert(delta>=-4096 && delta<=4095 && (delta%4)==0,"global byte displacement");
    #|    return __builtin_mxc_ldg_b32(const_cast<BF*>(ptr),delta,-1,true,true,false,false)[0];
    #|}
    #|
    #|__device__ __forceinline__ unsigned quantize(float x, float y) {
    #|    unsigned low=__builtin_mxc_cvt_f32tobf16(x);
    #|    unsigned high=__builtin_mxc_cvt_f32tobf16(y);
    #|    return (low&65535u)|(high<<16);
    #|}
    #|
    #|template<int delta>
    #|__device__ __forceinline__ void store_if(BF* out,unsigned value,bool valid) {
    #|    static_assert(delta>=-4096 && delta<=4095 && (delta%4)==0,"store byte displacement");
    #|    __builtin_mxc_stg_b32_predicator(reinterpret_cast<int*>(out),delta,
    #|                                    __builtin_bit_cast(int,value),true,false,false,
    #|                                    valid,1,MACA_ICMP_EQ);
    #|}
    #|
    #|template<int m, int n, int k>
    #|__global__ void panel_mm(const BF* __restrict__ a, const BF* __restrict__ b,
    #|                         BF* __restrict__ c) {
    #|    __shared__ Panel panels[2];
    #|    const int t = threadIdx.x, wave = t/64, lane = t%16, group = (t%64)/16;
    #|    constexpr int gy=(m+Rows-1)/Rows, gx=n/Cols, span=4;
    #|    const int tile=blockIdx.y*gx+blockIdx.x;
    #|    constexpr int full=gy-gy%span, rem=(gy%span==0 ? span : gy%span);
    #|    const int band=tile/(gx*span)*span;
    #|    const int inband=tile%(gx*span);
    #|    const int row0=(band+(band<full?inband%span:inband%rem))*Rows;
    #|    const int col0=(band<full?inband/span:inband/rem)*Cols+wave*32+lane*2;
    #|    const int wr=t/8, kk=2*(t%8);
  lines.push(preamble)
  if use_xor {
    let address_map =
      #|    const int tr=t/16;
      #|    const int wx=(wr^(wr<<3)^((wr>>1)&1)^kk)&15, wg=(kk%4)^((wr>>2)&1);
      #|    const int tx=(tr^(tr<<3)^((tr>>1)&1)^lane)&15, tg=(lane%4)^((tr>>2)&1);
      #|    const int rx=(lane^(lane<<3)^((lane>>1)&1)^group)&15, rg=group^((lane>>2)&1);
    lines.push(address_map)
  }
  let loads =
    #|    const BF* ap[2];
    #|    Quad cache[2];
    #|    unsigned words[4][4];
    #|    Frag sum[Lines][2] = {};
    #|    #pragma unroll
    #|    for (int p=0;p<2;p++){
    #|        ap[p]=a+min(m-1,row0+wr+64*p)*k+4*kk;
    #|        cache[p]=load_quad(ap[p]);
    #|    }
    #|    const BF* rest=a+min(m-1,row0+t/16+128)*k+4*lane;
    #|    Pair tail=load_pair(rest);
    #|    const BF* bp = b + col0 + 4*group*n;
  lines.push(loads)
  for i in 0..<8 {
    let delta = 16 * (i / 2) + 2 * (i % 2)
    lines.push(
      "    Pair walk\{i}=__builtin_bit_cast(Pair,reinterpret_cast<uintptr_t>(bp+\{delta}*n+n/2));",
    )
  }
  // Let the first eight B words overlap A staging. Defer the remaining
  // words until after the first shared reads, before any MMA uses them.
  for i in 0..<4 {
    panel_fetch(lines, i, true)
  }
  for j in 0..<5 {
    lines.push("    " + panel_write("0", j, use_xor))
  }
  lines.push("    __syncthreadshared();")
  lines.push("    Pair frag[2][Lines], col[2][2];")
  for p in 0..<5 {
    lines.push("    " + panel_read("0", 0, p, 0, "both", use_xor))
  }
  for i in 4..<8 {
    panel_fetch(lines, i, true)
  }
  for j in 0..<4 {
    lines.push("    " + panel_perm("col[0]", 0, j))
  }
  let loop_header =
    #|    Pair aw0=__builtin_bit_cast(Pair,reinterpret_cast<uintptr_t>(ap[0]));
    #|    Pair aw1=__builtin_bit_cast(Pair,reinterpret_cast<uintptr_t>(ap[1]));
    #|    Pair aw2=__builtin_bit_cast(Pair,reinterpret_cast<uintptr_t>(rest));
    #|    static_assert(sizeof(Panel)==32768,"page stride");
    #|    unsigned char* mem=reinterpret_cast<unsigned char*>(&panels);
  lines.push(loop_header)
  for h in 0..<4 {
    let index = if use_xor {
      "256*rg+16*(rx^\{4*h})"
    } else {
      "256*group+16*((group+lane+\{4*h})&15)"
    }
    let bias = if h == 0 { "+32768" } else { "" }
    lines.push("    unsigned rb\{h}=\{5120*h}+\{index}\{bias};")
    lines.push("    asm volatile(\";\" : \"+r\"(rb\{h}));")
  }
  for j in 0..<2 {
    let index = if use_xor {
      "256*(wg^\{j})+16*(wx^\{j})+8*(((wr/16)&1)^(kk/8))"
    } else {
      "256*(kk%4+\{j})+16*((kk+\{j}+wr)&15)+8*((wr/16)&1)"
    }
    lines.push("    unsigned wb\{j}=5120*(kk/4)+1024*(wr/32)+\{index}+32768;")
    lines.push("    asm volatile(\";\" : \"+r\"(wb\{j}));")
  }
  let last = if use_xor {
    "256*tg+16*tx+8*((t/256)^(lane/8))"
  } else {
    "256*(lane%4)+16*((lane+t/16)&15)+8*(t/256)"
  }
  lines.push("    unsigned wb2=5120*(lane/4)+4096+\{last}+32768;")
  let loop_start =
    #|    asm volatile(";" : "+r"(wb2));
    #|    #pragma unroll 1
    #|    for(int next=Step;next<k;next+=Step) {
    #|        const int to=(next/Step)&1, from=1-to;
  lines.push(loop_start)
  panel_body(lines, use_xor)
  panel_drain(lines, use_xor)
  let launcher =
    $|}
    $|
    $|extern "C" int launch(const BF* a,const BF* b,BF* out,int m,int n,int k,mcStream_t stream) {
    $|    if (m<=0 || n<=0 || k<=0 || n%Cols || k%Step) return -1;
    $|    if ((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b)|reinterpret_cast<uintptr_t>(out))%16) return -2;
    $|    // Manifest parameters are fixed when compiling this artifact.
    $|    constexpr int M=\{op.m}, N=\{op.n}, K=\{op.k};
    $|    if (m!=M || n!=N || k!=K) return -3;
    $|    if (2ull*M*K > (1ull<<32)-uint32_t(reinterpret_cast<uintptr_t>(a))) return -4;
    $|    if (2ull*K*N > (1ull<<32)-uint32_t(reinterpret_cast<uintptr_t>(b))) return -4;
    $|    panel_mm<M,N,K><<<dim3(n/Cols,1+(m-1)/Rows),64*Waves,0,stream>>>(a,b,out);
    $|    return mcGetLastError();
    $|}
    $|
    $|extern "C" int resident_blocks() {
    $|    int active=0;
    $|    const auto status=mcOccupancyMaxActiveBlocksPerMultiprocessor(
    $|        &active,panel_mm<\{op.m},\{op.n},\{op.k}>,64*Waves,0);
    $|    return status==mcSuccess ? active : -1;
    $|}
  lines.push(launcher)
  lines.join("\n") + "\n"
}
