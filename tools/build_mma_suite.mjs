#!/usr/bin/env node
// The fixed shape set exercises geometry gates. Only large_matmul is timed.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const xor = process.argv[3] === '--xor';
if (process.argv.length !== (xor ? 4 : 3)) {
  throw Error('Usage: node tools/build_mma_suite.mjs OUTPUT_DIRECTORY [--xor]');
}
const out = resolve(process.argv[2]);
const base = JSON.parse(readFileSync(join(root, xor ? 'benchmarks/c500_mma_xor.json' : 'benchmarks/c500_mma.json'), 'utf8'));
const cases = [
  ['large_matmul', 2048, 2048, 2048, true],
  ['one_row', 1, 256, 64, true],
  ['odd_rows', 159, 512, 128, true],
  ['one_panel', 160, 768, 192, true],
  ['one_extra_row', 161, 256, 256, true],
  ['partial_band', 817, 1024, 320, true],
  ['last_offset', 164, 3840, 64, true],
  ['unaligned_n', 193, 513, 128, false],
  ['wide_offset', 17, 4096, 128, false],
  ['partial_k', 129, 512, 127, false],
  ['empty', 0, 256, 64, false],
];
mkdirSync(join(out, 'specs'), { recursive: true });
for (const [name, m, n, k, enabled] of cases) {
  const input = join(out, 'specs', name + '.json');
  writeFileSync(input, JSON.stringify({...base, name, m, n, k}) + '\n', {flag:'wx'});
  const result = spawnSync(process.execPath, [join(root, 'bin/moonmetax.mjs'), 'compile',
    input, '--out', join(out, name)], {encoding:'utf8'});
  if (result.status !== 0) throw Error(result.stderr || result.error);
  if (JSON.parse(result.stdout).native.enabled !== enabled) throw Error('unexpected route: ' + name);
}
writeFileSync(join(out, 'suite.json'), JSON.stringify(cases, null, 2) + '\n', {flag:'wx'});
console.log('Compiled ' + cases.length + ' C500 dispatch cases');
