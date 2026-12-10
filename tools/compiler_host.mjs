import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
globalThis.__moonmetaxInput = readFileSync(0, 'utf8');
await import(pathToFileURL(process.argv[2]).href);
