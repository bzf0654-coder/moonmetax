#!/usr/bin/env node
// Translate only trusted MoonMetaX sources. This is a structural test of the
// generated panel, not an emulator for arbitrary MACA C++ or a timing model.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = dirname(fileURLToPath(import.meta.url));
const [input, output, fault] = process.argv.slice(2);
if (!input || !output || process.argv.length > 5 ||
    (fault && !['wrong_byte', 'missing_store', 'wrong_page'].includes(fault))) {
  throw Error('Usage: node tools/mma_model/emit.mjs SUITE MODEL.cpp [wrong_byte|missing_store|wrong_page]');
}
const suite = resolve(input);
const text = path => readFileSync(path, 'utf8').replaceAll('\r\n', '\n');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const cases = JSON.parse(text(join(suite, 'suite.json')));
const source = [];
const targets = [];
const seen = new Set();
for (const [index, [name, m, n, k, enabled]] of cases.entries()) {
  assert.match(name, /^[a-z][a-z0-9_]*$/);
  assert.ok(!seen.has(name), 'duplicate case: ' + name);
  seen.add(name);
  const path = join(suite, name);
  const manifest = JSON.parse(text(join(path, 'manifest.json')));
  const shape = manifest.shape;
  assert.deepEqual([shape.m, shape.n, shape.k], [m, n, k]);
  assert.equal(manifest.native.enabled, enabled);
  if (!enabled) continue;
  assert.ok([m, n, k].every(d => Number.isSafeInteger(d) && d > 0));
  const bytes = readFileSync(join(path, 'kernel.cpp'));
  assert.equal(sha(bytes), manifest.native.source_sha256, 'stale native source for ' + name);
  const src = bytes.toString('utf8');
  const pipeline = manifest.native.panel_pipeline ?? 'double';
  assert.ok(['double','triple','triple_prefetch'].includes(pipeline));
  const pages = pipeline === 'double' ? 2 : 3;
  assert.ok(src.includes('    __shared__ Panel panels[' + pages + '];'));
  assert.equal(manifest.native.schedule.num_stages, pages);
  assert.equal(manifest.native.schedule.shared_estimate_bytes, pages === 2 ? 65536 : 61440);
  const end = src.indexOf('extern "C" int launch(');
  assert.ok(end > 0 && src.slice(end).includes('constexpr int M=' + m + ', N=' + n + ', K=' + k + ';'));
  if (source.length) assert.ok(src.slice(0, end) === source[0], 'inconsistent device body: ' + name);
  else source.push(src.slice(0, end));
  targets.push('case ' + index + ': return execute<' + [m, n, k].join(',') + '>();');
}
if (!targets.length) throw Error('no enabled cases');
const body = source[0];
function cut(start, end) {
  const left = body.indexOf(start);
  const right = end ? body.indexOf(end, left + 1) : body.length;
  assert.ok(left >= 0 && right > left, 'missing template section ' + start);
  return body.slice(left, right).trimEnd();
}
const types = cut('// All 64 lanes', '__device__ __forceinline__ Pair load_pair')
  .replace(/^using Quad = .*\n/m, '');
const round = cut('__device__ __forceinline__ unsigned quantize', 'template<int delta>')
  .replace('__device__ __forceinline__', 'inline');
const translated = cut('template<int m, int n, int k>')
  .replace('__global__ void panel_mm', 'Lane panel_mm')
  .replace('BF* __restrict__ c) {', 'BF* __restrict__ c,Dim blockIdx,Dim threadIdx,Panel *panels) {')
  .replace(/    __shared__ Panel panels\[[23]\];/, '')
  .replace('reinterpret_cast<unsigned char*>(&panels)', 'reinterpret_cast<unsigned char*>(panels)')
  .replace(/^ *#pragma unroll.*\n/gm, '')
  .replace(/asm volatile\(";"[^;]*\);/g, '')
  .replace(/__syncthreadshared\(\);/g, 'co_yield Event{{},{},nullptr,__LINE__};')
  .replace(/(sum\[\d\]\[\d\])=__builtin_mxc_mma_16x16x16bf16\(([^,]+),([^,]+),\1\);/g,
    'co_yield Event{$2,$3,&$1,__LINE__};')
  .replace(/\*reinterpret_cast<unsigned\*>\(c\+\(row\+j\)\*n\+col0\)=(quantize\(.*?\));/g,
    'region.store(c+(row+j)*n+col0,$1);');
if (/__shared__|__global__|__builtin_mxc_mma|__syncthread|asm volatile|reinterpret_cast<unsigned\*>/.test(translated)) {
  throw Error('unsupported device instruction');
}
let code = translated;
if (fault === 'wrong_byte') code = code.replace('0x01000504u', '0x03020706u');
if (fault === 'missing_store') code = code.replace(/store_if<-n>\(base\+0\*n.*$/m, ';');
if (fault === 'wrong_page') code = code.replace('mem+rb1+0', 'mem+rb1+1024');
if (fault && code === translated) throw Error('could not inject ' + fault);
let runner = text(join(dir, 'runner.hpp')).trimEnd();
if (body.includes('__shared__ Panel panels[3];')) {
  runner = runner.replace('Panel shared[2];', 'static_assert(sizeof(Panel)==20480); Panel shared[3];')
    .replace('barriers!=k/64', 'barriers!=(2*(k/64)+1)/3');
  assert.ok(runner.includes('Panel shared[3];') && runner.includes('barriers!=(2*(k/64)+1)/3'));
}
const model = [
  text(join(dir, 'lane.hpp')).trimEnd(), '', types, round, code, '',
  runner, '', 'int main(int argc,char** argv){',
  'if(argc!=2)return 81;', 'switch(std::atoi(argv[1])) {', ...targets, 'default:return 82;}}', '',
].join('\n');
writeFileSync(output, model, {flag:'wx'});
console.log(JSON.stringify({source:sha(body), model:sha(model), enabled:targets.length, fault:fault ?? null}));
