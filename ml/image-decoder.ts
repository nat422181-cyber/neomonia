import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';

export interface DecodedImage {
  width: number;
  height: number;
  rgb: Uint8Array;
  format: 'jpeg' | 'png';
}

export class InvalidImageError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidImageError';
  }
}

function isJpegMagic(buf: Buffer): boolean {
  return buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
}

function isPngMagic(buf: Buffer): boolean {
  return (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf[4] === 0x0d &&
    buf[5] === 0x0a &&
    buf[6] === 0x1a &&
    buf[7] === 0x0a
  );
}

export function decodeImageBuffer(buffer: Buffer): DecodedImage {
  if (!buffer || buffer.length < 16) {
    throw new InvalidImageError('The uploaded file is empty or too small to be a valid image.');
  }

  if (isJpegMagic(buffer)) {
    try {
      const decoded = jpeg.decode(buffer, { useTArray: true, formatAsRGBA: true });
      if (!decoded || !decoded.width || !decoded.height || decoded.width < 16 || decoded.height < 16) {
        throw new InvalidImageError('The JPEG image dimensions are invalid or too small.');
      }
      const pixelCount = decoded.width * decoded.height;
      const rgb = new Uint8Array(pixelCount * 3);
      const rgba = decoded.data;
      for (let i = 0, j = 0; i < pixelCount; i++, j += 4) {
        rgb[i * 3] = rgba[j];
        rgb[i * 3 + 1] = rgba[j + 1];
        rgb[i * 3 + 2] = rgba[j + 2];
      }
      return {
        width: decoded.width,
        height: decoded.height,
        rgb,
        format: 'jpeg',
      };
    } catch (err) {
      if (err instanceof InvalidImageError) throw err;
      throw new InvalidImageError('The uploaded JPEG file appears to be corrupted or unreadable.');
    }
  }

  if (isPngMagic(buffer)) {
    try {
      const png = PNG.sync.read(buffer);
      if (!png || !png.width || !png.height || png.width < 16 || png.height < 16) {
        throw new InvalidImageError('The PNG image dimensions are invalid or too small.');
      }
      const pixelCount = png.width * png.height;
      const rgb = new Uint8Array(pixelCount * 3);
      const rgba = png.data;
      for (let i = 0, j = 0; i < pixelCount; i++, j += 4) {
        rgb[i * 3] = rgba[j];
        rgb[i * 3 + 1] = rgba[j + 1];
        rgb[i * 3 + 2] = rgba[j + 2];
      }
      return {
        width: png.width,
        height: png.height,
        rgb,
        format: 'png',
      };
    } catch (err) {
      if (err instanceof InvalidImageError) throw err;
      throw new InvalidImageError('The uploaded PNG file appears to be corrupted or unreadable.');
    }
  }

  throw new InvalidImageError('Unsupported file format. Please upload a valid JPG or PNG chest X-ray image.');
}
