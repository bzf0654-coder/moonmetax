import { readdirSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { spawnSync } from 'node:child_process';
const output = resolve(process.argv[2] || 'generated');
const input = resolve(process.argv[3] || 'examples');
mkdirSync(output, { recursive: true });
for (const file of readdirSync(input).filter(f => f.endsWith('.json')).sort()) {
  const p = spawnSync(process.execPath, ['bin/moonmetax.mjs', 'compile', join(input,file),'--out',join(output,file.slice(0,-5))], {encoding:'utf8'});
  if(p.status !== 0) throw new Error(p.stderr);
  console.log(p.stdout.trim());
}
