import { cp, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const local = path => fileURLToPath(new URL(path, import.meta.url));
const publicDir = local('../public');
await mkdir(publicDir, {recursive: true});
await Promise.all([
  cp(local('../../anatomy_frontend/public/models'), publicDir + '/models', {recursive: true}),
  cp(local('../../academic/results'), publicDir + '/research/results', {recursive: true}),
  cp(local('../../academic/notebooks'), publicDir + '/research/notebooks', {recursive: true}),
  ...['README', 'DATA', 'REPORT'].map(name => cp(local(`../../academic/${name}.md`), publicDir + `/research/${name}.md`)),
  cp(local('../../CSC533_SYLLABUS_COVERAGE.md'), publicDir + '/research/coverage.md'),
]);
