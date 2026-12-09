import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const root = new URL('../assets/anatomy/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', root)));

test('all seven anatomical plates match their hashes and expose Meshopt-compressed structure', () => {
  assert.equal(Object.keys(manifest.plates).length, 7);
  for (const [plate, spec] of Object.entries(manifest.plates)) {
    const glb = readFileSync(new URL(plate + '.glb', root));
    const parsed = JSON.parse(glb.subarray(20, 20 + glb.readUInt32LE(12)).toString());
    assert.equal(glb.toString('ascii', 0, 4), 'glTF');
    assert.equal(glb.length, spec.bytes);
    assert.equal(createHash('sha256').update(glb).digest('hex'), spec.sha256);
    assert.ok(parsed.extensionsUsed.includes('EXT_meshopt_compression'));
    assert.deepEqual(parsed.nodes.filter(node => node.mesh !== undefined).map(node => node.name).sort(),
      Object.keys(spec.meshes).sort());
  }
});

test('close-up keeps distinct heart, coronary, aortic, lung envelope and bronchial geometry', () => {
  const {atlas, heart, lungs} = manifest.plates;
  assert.ok(heart.meshes.Chambers.triangles > atlas.meshes.Heart.triangles * 3);
  assert.ok(heart.meshes.Coronary.triangles > atlas.meshes.Coronary.triangles);
  assert.ok(heart.meshes.Aorta.triangles > 0);
  assert.equal(lungs.meshes.Lungs.watertight, true);
  assert.ok(lungs.meshes.Bronchi.triangles > atlas.meshes.Bronchi.triangles);
});
