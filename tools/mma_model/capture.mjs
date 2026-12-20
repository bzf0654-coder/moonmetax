// Extract the actual A global reads, shared writes and shared reads of the first
// two panels at the first and last CTA. Retain all correctness assertions.
import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const [input,output]=process.argv.slice(2);
if (process.argv.length !== 4) throw Error('Usage: node tools/mma_model/capture.mjs CHECKED.cpp CAPTURE.cpp');
let src=readFileSync(input,'utf8').replaceAll('\r\n','\n');
function sub(a,b){
  assert.ok(src.includes(a)&&src.indexOf(a)===src.lastIndexOf(a),a);
  src=src.replace(a,b);
}
sub('struct PublicationAudit {',String.raw`struct AddressCapture {
    // Arrays are indexed by the vector operation number, then by thread id.
    // A contributes three reads, five stores and twenty loads per 64-wide panel.
    uint32_t g[6][512], w[10][512], r[40][512];
    unsigned ng[512]={},nw[512]={},nr[512]={};
    void take_a(unsigned lane,uintptr_t delta,unsigned bytes) {
        unsigned n=ng[lane]++;
        if(bytes!=(n%3==2?8:16))fail("unexpected A vector width");
        if (n<6)g[n][lane]=delta;
    }
    void take_shared(unsigned lane,uintptr_t delta,unsigned bytes) {
        if (bytes==8) {
            unsigned n=nw[lane]++;
            if (n<10)w[n][lane]=delta;
        } else if (bytes==16) {
            unsigned n=nr[lane]++;
            if (n<40)r[n][lane]=delta;
        } else fail("unexpected shared width");
    }
    void dump(std::FILE* f) const {
        for (int i=0;i<512;i++)
            if (ng[i]!=96 || nw[i]!=160 || nr[i]!=640) fail("capture size");
        if(std::fwrite(g,sizeof(g),1,f)!=1||std::fwrite(w,sizeof(w),1,f)!=1||
           std::fwrite(r,sizeof(r),1,f)!=1)fail("capture output");
    }
};
static AddressCapture maps[2];
inline thread_local AddressCapture* dst=nullptr;
struct PublicationAudit {`);
sub('const auto delta = uintptr_t(address) - base;', '$&\n        if(dst)dst->take_shared(lane,delta,bytes);');
sub('T r; std::memcpy(&r,ptr,sizeof(T)); return r;',
   'if(dst)dst->take_a(audit->lane,uintptr_t(ptr)-uintptr_t(region.a),sizeof(T));\n    $&');
sub('Panel shared[2];', 'dst=tile==0?&maps[0]:(tile==nx*ny-1?&maps[1]:nullptr);\n        $&');
assert.match(src,/return execute<2048,2048,2048>\(\);/);
const stop=src.indexOf('int main(int argc,char** argv)');
assert.ok(stop>0);
src=src.slice(0,stop)+`int main(int argc,char** argv){
    if(argc!=1)return 81;
    auto code=execute<2048,2048,2048>();
    if(code)return code;
    for(auto &m:maps)m.dump(stdout);
    return std::fflush(stdout)!=0;
}
`;
writeFileSync(output,src,{flag:'wx'});
