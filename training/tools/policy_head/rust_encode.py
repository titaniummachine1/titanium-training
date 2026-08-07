"""Bridge: call the Rust engine's encode-features command for fast batch encoding.

Usage from Python:
    from rust_encode import encode_batch_rust
    features = encode_batch_rust(packed_states, turn_array, engine_path)

Pipes packed states via temp file input, reads float32 features from stdout.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_ENGINE_PATH = Path(__file__).resolve().parents[3] / "engine" / "target" / "release" / "titanium.exe"
FEATURE_SIZE = 1134
PACKED_STATE_LEN = 24


def encode_batch_rust(
    packed: np.ndarray,
    turn: np.ndarray,
    engine_path: Path | None = None,
) -> np.ndarray:
    """Encode packed states to float32 features using the Rust engine.

    Args:
        packed: [N, 24] uint8 array of packed states
        turn: [N] int array (0 or 1) — not used by Rust encoder (turn is in packed state)
        engine_path: path to titanium.exe

    Returns:
        [N, 1134] float32 feature array
    """
    if engine_path is None:
        engine_path = _ENGINE_PATH
    if not engine_path.exists():
        raise FileNotFoundError(f"engine not found at {engine_path}")

    n = len(packed)
    if n == 0:
        return np.zeros((0, FEATURE_SIZE), dtype=np.float32)

    # Build input file with numpy (vectorized, no Python loop)
    # Format: [u32 row_idx LE | 24-byte packed state] per record
    row_indices = np.arange(n, dtype=np.uint32)
    # Stack row_idx + packed into a single uint8 buffer
    record_dtype = np.dtype([
        ('row', np.uint32),
        ('packed', np.uint8, (PACKED_STATE_LEN,)),
    ])
    records = np.empty(n, dtype=record_dtype)
    records['row'] = row_indices
    records['packed'] = packed

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fin:
        records.tofile(fin)
        input_path = Path(fin.name)

    output_path = input_path.with_suffix(".f32")

    try:
        result = subprocess.run(
            [str(engine_path), "encode-features",
             "--input", str(input_path),
             "--output", str(output_path)],
            capture_output=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"engine encode-features failed: {result.stderr.decode('utf-8', errors='replace')}")

        features = np.fromfile(output_path, dtype=np.float32)
        if len(features) != n * FEATURE_SIZE:
            raise RuntimeError(
                f"output size mismatch: expected {n * FEATURE_SIZE} floats, got {len(features)}"
            )
        return features.reshape(n, FEATURE_SIZE)
    finally:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)


if __name__ == "__main__":
    # Quick test: encode 10 positions from a dataset
    import sys
    dataset_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if dataset_path is None:
        print("Usage: python rust_encode.py <dataset.npz>")
        sys.exit(1)

    data = np.load(dataset_path)
    packed = data["train_packed"][:10]
    turn = data["train_turn"][:10]
    features = encode_batch_rust(packed, turn)
    print(f"Encoded {len(packed)} positions -> {features.shape}")
    print(f"First feature vector non-zero count: {(features[0] != 0).sum()}")
