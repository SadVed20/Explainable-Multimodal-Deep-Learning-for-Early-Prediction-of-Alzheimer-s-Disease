'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { parseHeader, readPair } = require('./volume');

function makeHeader(endian) {
  const buf = Buffer.alloc(348);
  const short = (value, pos) => buf['writeInt16' + endian](value, pos);
  const float = (value, pos) => buf['writeFloat' + endian](value, pos);
  buf['writeInt32' + endian](348, 0);
  [4, 3, 2, 2, 1].forEach((n, i) => short(n, 40 + 2 * i));
  short(16, 70);
  short(32, 72);
  [1, 1, 1.25].forEach((n, i) => float(n, 80 + 4 * i));
  float(16, 108);
  buf[123] = 10;
  buf.write('ni1\0', 344);
  return buf;
}

for (const endian of ['LE', 'BE']) {
  test('both files open the same ' + endian + ' volume and respect the offset', async (t) => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'oasis-mri-'));
    const hdr = path.join(dir, 'mpr-1.nifti.hdr');
    const img = path.join(dir, 'mpr-1.nifti.img');
    t.after(async () => {
      await fs.unlink(hdr);
      await fs.unlink(img);
      await fs.rmdir(dir);
    });

    const payload = Buffer.alloc(16 + 12 * 4);
    for (let i = 0; i < 12; i++) payload['writeFloat' + endian](i, 16 + 4 * i);
    await fs.writeFile(hdr, makeHeader(endian));
    await fs.writeFile(img, payload);
    const scan = await readPair(hdr);
    assert.deepEqual(scan, await readPair(img));
    assert.deepEqual(scan.dims, [3, 2, 2, 1]);
    assert.deepEqual(scan.spacing, [1, 1, 1.25]);
    assert.equal(scan.unit, 'mm');
    assert.equal(scan.min, 0);
    assert.equal(scan.max, 11);
    assert.deepEqual(
      [...new Uint8Array(scan.pixels)],
      Array.from({ length: 12 }, (_, i) => Math.round((i * 255) / 11)),
    );

    await fs.appendFile(img, Buffer.alloc(1));
    await assert.rejects(readPair(hdr), /more bytes/);
    await fs.truncate(img, 24);
    await assert.rejects(readPair(img), /incomplete/);
  });
}

test('rejects single-file magic and extra time points', () => {
  const header = makeHeader('BE');
  header.writeInt16BE(2, 48);
  assert.throws(() => parseHeader(header), /3D volume/);
  header.write('n+1\0', 344);
  assert.throws(() => parseHeader(header), /paired NIfTI/);
});
