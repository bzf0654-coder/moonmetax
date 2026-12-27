// Check Markdown paths and heading links in a checkout or a source archive.
// External sites are not required to run the CPU suite.
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../',import.meta.url));
const read = path => readFileSync(path,'utf8').replaceAll('\r\n','\n');
const version = read(join(root,'moon.mod')).match(/^version\s*=\s*"([^"]+)"/m)[1];
const release = 'bzf0654-coder/moonmetax@' + version;
for (const name of ['README.md','README.mbt.md']) {
  assert.ok(read(join(root,name)).includes('moon add ' + release),name + ': stale install command');
}
const docs = ['.','docs','benchmarks','runtime','.github','.githooks'].filter(folder => existsSync(join(root,folder))).flatMap(folder =>
  readdirSync(join(root,folder)).filter(name => name.endsWith('.md')).map(name => join(root,folder,name)));
let links = 0, anchors = 0;
function checkCase(path) {
  let cursor = root;
  const rel = relative(root,path);
  assert.ok(!rel.startsWith('..') && !rel.includes(':'),path);
  for (const part of rel.split(sep).filter(Boolean)) {
    assert.ok(readdirSync(cursor).includes(part),'Missing file or wrong case: ' + rel);
    cursor = join(cursor,part);
  }
}
for (const file of docs) {
  const body = read(file).replace(/^```[^\n]*\n[\s\S]*?^```\s*$/gm,'');
  for (const [,link] of body.matchAll(/\]\(([^)\n]+)\)/g)) {
    if (/^https?:\/\//.test(link)) continue;
    const [href,anchor] = link.split('#');
    const target = href ? resolve(dirname(file),decodeURIComponent(href)) : file;
    checkCase(target);
    links++;
    if (anchor) {
      assert.ok(statSync(target).isFile(),link);
      const headings = [...read(target).matchAll(/^#{1,6}\s+(.+)$/gm)]
        .map(m => m[1].trim().toLowerCase().replace(/[^\p{L}\p{N}_ -]/gu,'').replaceAll(' ','-'));
      assert.ok(headings.includes(decodeURIComponent(anchor)),relative(root,file) + ': ' + link);
      anchors++;
    }
  }
}
console.log(JSON.stringify({documents:docs.length,links,anchors,release}));
