#!/usr/bin/env node
// Add shared-memory ownership checks without changing the translated arithmetic.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const [input, output, fault] = process.argv.slice(2);
const faults = ['duplicate', 'unpublished', 'padding'];
if (!input || !output || process.argv.length > 5 || (fault && !faults.includes(fault))) {
  throw Error('Usage: node tools/mma_model/audit.mjs MODEL.cpp CHECKED.cpp [duplicate|unpublished|padding]');
}
let program = readFileSync(input, 'utf8').replaceAll('\r\n','\n');
const triple = program.includes('Panel shared[3];');
const path = join(dirname(fileURLToPath(import.meta.url)),
  triple ? 'publication_triple.hpp' : 'publication.hpp');
const header = readFileSync(path, 'utf8').replaceAll('\r\n','\n');
function edit(from, to) {
  const before = program;
  program = program.replace(from, to);
  assert.ok(program !== before, 'unrecognized model fragment ' + from);
}

edit('inline thread_local Limits region;', '$&\n' + header);
if (triple) edit('Panel shared[3];', '$&\n        PublicationAudit tracker(shared,k/64); audit=&tracker;');
else edit('Panel shared[2];', '$&\n        PublicationAudit tracker(shared); audit=&tracker;');
edit('state.resume();', 'tracker.lane=i;state.resume();');
edit('}else barriers++;', '}else { tracker.publish(); barriers++; }');
edit('for(auto h:lanes)h.destroy();', 'tracker.finish(); audit=nullptr;\n        $&');
edit(/(panels\[[^\]\n]+\]\.v\[[^\n;]+?\.data\[[^\n;]+?\])=([^;\n]+);/g, 'audit->put(&$1,$2);');
edit(/\*reinterpret_cast<Pair\*>\((mem\+wb[^;\n]+?)\)=([^;\n]+);/g, 'audit->put($1,$2);');
edit(/__builtin_memcpy\(&(\w+),(&panels\[[^;\n]+?),sizeof\(Quad\)\);/g, '$1=audit->get($2);');
edit(/\*reinterpret_cast<const Quad\*>\((mem\+rb[^;\n]+?)\);/g, 'audit->get($1);');
const panel = program.slice(program.indexOf('Lane panel_mm'),program.indexOf('static void emulate'));
for (const line of panel.split('\n')) {
  if (/panels\[|mem\+/.test(line) && !/audit->(?:get|put)\(/.test(line)) {
    throw Error('untracked shared access: ' + line.trim());
  }
}
if (fault === 'duplicate') edit(/audit->put\(&panels[^;\n]+;/, '$& $&');
if (fault === 'unpublished') edit('co_yield Event{{},{},nullptr,__LINE__};', '');
if (fault === 'padding') edit(/audit->get\(&panels[^;\n]+;/,
  'audit->get(reinterpret_cast<const char*>(panels)+' + (triple ? 61440 : 20480) + ');');
writeFileSync(output, program, {flag:'wx'});
console.log(JSON.stringify({reads:panel.split('audit->get(').length-1,
  writes:panel.split('audit->put(').length-1, fault:fault ?? null}));
