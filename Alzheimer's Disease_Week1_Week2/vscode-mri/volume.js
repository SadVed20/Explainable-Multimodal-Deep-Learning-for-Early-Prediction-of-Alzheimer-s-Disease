'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { promisify } = require('node:util');
const gunzip = promisify(require('node:zlib').gunzip);

const MAX_BYTES = 256 * 1024 * 1024;

// Scalar NIfTI-1 types. The OASIS-2 RAW files use code 16 (big-endian float32).
const types = new Map([
  [2, Uint8Array],
  [4, Int16Array],
  [8, Int32Array],
  [16, Float32Array],
  [64, Float64Array],
  [256, Int8Array],
  [512, Uint16Array],
  [768, Uint32Array],
]);

function parseHeader(bytes, single = false) {
  if (bytes.length < 348) throw Error('The header is incomplete.');
  const h = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const le = h.getInt32(0, true) === 348;
  const magic = single ? 'n+1\0' : 'ni1\0';
  if (h.getInt32(0, le) !== 348 || bytes.toString('latin1', 344, 348) !== magic) {
    throw Error(single ? 'Expected a single-file NIfTI-1 image (n+1).' : 'Expected a paired NIfTI-1 header (ni1).');
  }
  const short = (pos) => h.getInt16(pos, le);
  const float = (pos) => h.getFloat32(pos, le);
  const rank = short(40);
  if (rank < 3 || rank > 7) throw Error('Invalid dimension count.');
  const dims = Array.from({ length: rank }, (_, i) => short(42 + i * 2));
  if (dims.slice(0, 3).some((n) => n < 2) || dims.slice(3).some((n) => n !== 1)) {
    throw Error('The viewer needs one 3D volume.');
  }
  const spacing = [float(80), float(84), float(88)];
  if (spacing.some((n) => !Number.isFinite(n) || n <= 0)) throw Error('Invalid voxel spacing.');
  const type = types.get(short(70));
  if (!type || short(72) !== type.BYTES_PER_ELEMENT * 8) {
    throw Error('Unsupported voxel type or bit depth.');
  }
  const offset = float(108);
  const count = dims[0] * dims[1] * dims[2];
  const size = count * type.BYTES_PER_ELEMENT;
  if (
    !Number.isSafeInteger(offset) ||
    offset < (single ? 352 : 0) ||
    (single && offset % 16 !== 0) ||
    offset + size > MAX_BYTES ||
    count > 64 * 1024 * 1024
  ) {
    throw Error('The image offset or volume size exceeds the viewer limits.');
  }
  // Only label anatomical views when all coded transforms agree with the
  // axis-aligned RAS+ grid. Other orientations retain array-axis labels.
  const qcode = short(252);
  const scode = short(254);
  const qRAS = float(76) === 1 && [256, 260, 264].every((pos) => float(pos) === 0);
  const sRAS = spacing.every((step, i) =>
    spacing.every((_, j) => Math.abs(float(280 + 16 * i + 4 * j) - (i === j ? step : 0)) < 1e-5 * step),
  );
  const slope = float(112);
  const scaled = single && slope !== 0 && !Number.isNaN(slope);
  if (scaled && (!Number.isFinite(slope) || !Number.isFinite(float(116)))) {
    throw Error('Invalid NIfTI intensity scaling.');
  }
  return {
    ras: single && (qcode > 0 || scode > 0) &&
      (!qcode || (qcode > 0 && qcode <= 5 && qRAS)) &&
      (!scode || (scode > 0 && scode <= 5 && sRAS)),
    slope: scaled ? slope : 1,
    intercept: scaled ? float(116) : 0,
    dims,
    spacing,
    unit: ['unknown', 'm', 'mm', 'µm'][bytes[123] & 7] || 'unknown',
    endian: le ? 'LE' : 'BE',
    type,
    count,
    size,
    offset,
  };
}

async function readExactly(file, length, offset = 0) {
  const handle = await fs.open(file, 'r');
  try {
    const stats = await handle.stat();
    if (!stats.isFile() || stats.size < length + offset) {
      throw Error(path.basename(file) + ' is incomplete.');
    }
    const bytes = Buffer.alloc(length);
    let n = 0;
    while (n < length) {
      const { bytesRead } = await handle.read(bytes, n, length - n, offset + n);
      if (!bytesRead) throw Error('Unexpected end of file.');
      n += bytesRead;
    }
    return { bytes, size: stats.size };
  } finally {
    await handle.close();
  }
}

async function readPair(file) {
  if (!/\.nifti\.(hdr|img)$/i.test(file)) throw Error('Select a .nifti.hdr or .nifti.img file.');
  const stem = file.slice(0, -3);
  const hdr = stem + 'hdr';
  const img = stem + 'img';
  const header = await readExactly(hdr, 348);
  const h = parseHeader(header.bytes);
  const image = await readExactly(img, h.size, h.offset);
  if (image.size !== h.offset + h.size) {
    throw Error('Image contains more bytes than specified in its header.');
  }
  return {
    ...displayVolume(h, image.bytes),
    session: file.split(path.sep).find((part) => /^OAS2_\d+_MR\d+$/i.test(part)) || '',
    hdr: path.basename(hdr),
    img: path.basename(img),
    hdrBytes: header.size,
    imgBytes: image.size,
  };
}

async function readVolume(file) {
  if (!/\.nii(\.gz)?$/i.test(file)) return readPair(file);
  const { size } = await fs.stat(file);
  if (size > MAX_BYTES) throw Error('The file exceeds the 256 MiB viewer limit.');
  const input = await readExactly(file, size);
  const bytes = /\.gz$/i.test(file)
    ? await gunzip(input.bytes, { maxOutputLength: MAX_BYTES })
    : input.bytes;
  const h = parseHeader(bytes, true);
  if (bytes.length < h.offset + h.size) throw Error('The NIfTI voxel data is incomplete.');
  return {
    ...displayVolume(h, bytes.subarray(h.offset, h.offset + h.size), true),
    file: path.basename(file),
    fileBytes: size,
  };
}

function displayVolume(h, bytes, single = false) {
  const width = h.type.BYTES_PER_ELEMENT;
  if (width > 1 && h.endian !== os.endianness()) bytes['swap' + 8 * width]();
  const values = new h.type(bytes.buffer, bytes.byteOffset, h.count);
  let min = Infinity,
    max = -Infinity;
  for (const raw of values) {
    const v = raw * h.slope + h.intercept;
    if (!Number.isFinite(v)) throw Error('The image contains nonfinite values.');
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  if (min === max) throw Error('All voxels have the same intensity.');
  // Week 03 zero padding would otherwise appear gray between negative and positive Z-scores.
  const pixels = new Uint8ClampedArray(h.count);
  const gain = 255 / (max - min);
  for (let i = 0; i < h.count; i++) {
    const v = values[i] * h.slope + h.intercept;
    pixels[i] = single && v === 0 ? 0 : (v - min) * gain;
  }
  return {
    ras: h.ras,
    dims: h.dims,
    spacing: h.spacing,
    unit: h.unit,
    offset: h.offset,
    dtype: h.type.name.replace('Array', '').toLowerCase(),
    byteOrder: h.endian === 'LE' ? 'Little-endian' : 'Big-endian',
    min,
    max,
    pixels: pixels.buffer,
  };
}
module.exports = { parseHeader, readPair, readVolume };
