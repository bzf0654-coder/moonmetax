#!/usr/bin/env node
// Record only relative address offsets. The two matrices and the CPU result
// are not written to the archive. The input is two contiguous BF16 matrices.
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import assert from 'node:assert/strict';

const [binary, output, layout] = process.argv.slice(2);
if (!binary || !output || process.argv.length > 5 ||
    (layout !== undefined && !['paired','xor'].includes(layout))) {
  throw Error('Usage: node tools/mma_model/record.mjs CAPTURE_BINARY TRACE.gz [paired|xor] < inputs.bf16');
}
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const size = 2048 * 2048 * 2;
const input = readFileSync(0);
assert.equal(input.length, 2 * size, 'Expected two contiguous 2048 x 2048 BF16 matrices');
const inputs = [sha(input.subarray(0,size)),sha(input.subarray(size))];
const archive = layout && JSON.parse(readFileSync(
  new URL('../../validation/c500_panel_layout.json', import.meta.url), 'utf8'
)).captures[layout];
if (archive) assert.deepEqual(inputs, archive.inputs, 'the inputs differ from the archived pair');
const result = spawnSync(resolve(binary), [], {
  input, windowsHide:true, timeout:150000, maxBuffer:2 * size,
});
if (result.error) throw result.error;
assert.equal(result.status, 0, result.stderr.toString());
assert.equal(result.stdout.length, size + 2 * 56 * 512 * 4);
const trace = result.stdout.subarray(size);
const model = sha(result.stdout.subarray(0,size));
const offsets = sha(trace);
if (archive) {
  assert.equal(model, archive.model, 'the CPU result differs from the archived result');
  assert.equal(offsets, archive.offsets, 'the address sequence differs from the archived layout');
}
writeFileSync(output, gzipSync(trace, {level:9}), {flag:'wx'});
console.log(JSON.stringify({
  inputs, executable:sha(readFileSync(binary)), model, offsets, count:trace.length / 4,
  verified_layout:layout ?? null,
}));
