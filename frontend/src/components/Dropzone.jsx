import { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';

/**
 * Drag-and-drop zone for uploading .npy / .npz / .json chip files.
 * Parses the uploaded file and calls onChipLoaded({ band_1, band_2, inc_angle, label?, name }).
 */
export default function Dropzone({ onChipLoaded, disabled, compact = false }) {
  const onDrop = useCallback(
    async (acceptedFiles) => {
      if (acceptedFiles.length === 0) return;
      const file = acceptedFiles[0];
      const name = file.name;

      try {
        if (name.endsWith('.json')) {
          const text = await file.text();
          const data = JSON.parse(text);
          if (!data.band_1 || !data.band_2) {
            throw new Error('JSON must contain band_1 and band_2');
          }
          const rawAngle = data.inc_angle;
          const parsedAngle =
            rawAngle != null && String(rawAngle).toLowerCase() !== 'na' && rawAngle !== '' && Number.isFinite(Number(rawAngle))
              ? Number(rawAngle)
              : null;
          onChipLoaded({ ...data, inc_angle: parsedAngle, name });
        } else if (name.endsWith('.npy')) {
          const buf = await file.arrayBuffer();
          const chip = parseNpy(buf);
          onChipLoaded({ ...chip, name });
        } else {
          throw new Error('Unsupported file type. Use .npy or .json');
        }
      } catch (err) {
        alert(`Failed to load ${name}: ${err.message}`);
      }
    },
    [onChipLoaded],
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    disabled,
    accept: { 'application/octet-stream': ['.npy'], 'application/json': ['.json'] },
    maxFiles: 1,
  });

  if (compact) {
    return (
      <div
        {...getRootProps()}
        className={`px-4 py-2 rounded-pill border border-dashed text-center cursor-pointer transition-colors duration-micro flex items-center justify-center gap-2.5 ${isDragActive
          ? 'border-cool bg-cool-soft text-ink'
          : 'border-rule-2 bg-paper-3 text-ink-2 hover:border-muted hover:bg-paper-2'
          } ${disabled ? 'opacity-55 cursor-not-allowed' : ''}`}
      >
        <input {...getInputProps()} aria-label="Upload SAR chip file" />
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="w-4 h-4 text-cool shrink-0"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
          strokeWidth={1.5}
          aria-hidden="true"
        >
          <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
        </svg>
        <span className="text-xs">
          {isDragActive ? 'Drop SAR chip here…' : 'Upload custom .json or .npy'}
        </span>
      </div>
    );
  }

  return (
    <div
      {...getRootProps()}
      className={`console-panel border-dashed p-8 text-center cursor-pointer transition-colors duration-short ${isDragActive ? 'border-cool bg-cool-soft' : 'border-rule-2 hover:border-muted'
        } ${disabled ? 'opacity-55 cursor-not-allowed' : ''}`}
    >
      <input {...getInputProps()} aria-label="Upload SAR chip file" />
      <div className="flex flex-col items-center gap-3">
        <div className="w-12 h-12 rounded-pill bg-paper-3 border border-rule flex items-center justify-center">
          <svg
            xmlns="http://www.w3.org/2000/svg"
            className="w-6 h-6 text-cool"
            fill="none"
            viewBox="0 0 24 24"
            stroke="currentColor"
            strokeWidth={1.5}
            aria-hidden="true"
          >
            <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
          </svg>
        </div>
        <div>
          <p className="text-ink font-medium text-sm">
            {isDragActive ? 'Drop the SAR chip here…' : 'Drop a .npy or .json chip file'}
          </p>
          <p className="text-muted text-xs mt-1">or click to browse local files</p>
        </div>
      </div>
    </div>
  );
}

// ── Minimal .npy parser ──────────────────────────────────────────────
function parseNpy(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.slice(1, 6)) !== 'NUMPY') {
    throw new Error('Not a valid .npy file');
  }

  const major = bytes[6];
  let headerLen;
  let headerStart;
  if (major === 1) {
    headerLen = bytes[8] | (bytes[9] << 8);
    headerStart = 10;
  } else {
    headerLen = bytes[8] | (bytes[9] << 8) | (bytes[10] << 16) | (bytes[11] << 24);
    headerStart = 12;
  }

  const headerStr = new TextDecoder().decode(bytes.slice(headerStart, headerStart + headerLen));

  if (headerStr.includes("'O'") || headerStr.includes('object')) {
    throw new Error(
      'This .npy file contains a pickled Python object. Convert it to JSON first.',
    );
  }

  const dataStart = headerStart + headerLen;
  const descr = headerStr.match(/'descr'\s*:\s*'([^']+)'/)?.[1] || '<f8';
  const isFloat32 = descr.includes('f4');
  const bytesPerElement = isFloat32 ? 4 : 8;
  const dataBytes = bytes.slice(dataStart);
  const arr = isFloat32
    ? new Float32Array(dataBytes.buffer, dataBytes.byteOffset, dataBytes.byteLength / bytesPerElement)
    : new Float64Array(dataBytes.buffer, dataBytes.byteOffset, dataBytes.byteLength / bytesPerElement);

  if (arr.length === 5625) {
    throw new Error('Single-band .npy detected. Provide a full chip (band_1 + band_2 + inc_angle) as JSON.');
  }

  throw new Error('Cannot parse this .npy format directly. Convert sample chips to JSON first.');
}
