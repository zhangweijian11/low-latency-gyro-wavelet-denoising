"""56-byte STM32U575 binary acquisition wire protocol parser (.bin, .bin.gz, or .bin.gz.part*)."""
from __future__ import annotations

import binascii
import gzip
import io
from pathlib import Path
import struct
import numpy as np

FS = 400.0

FRAME_DTYPE = np.dtype(
    [
        ("sync", "<u2"),
        ("flags", "<u2"),
        ("seq", "<u4"),
        ("t_us", "<u4"),
        ("cycles", "<u4"),
        ("gyro", "<f4", (3,)),
        ("nbg", "<f4", (3,)),
        ("accel", "<f4", (3,)),
        ("mu", "<u2"),
        ("crc", "<u2"),
    ]
)


class FrameParser:
    """Streaming parser for 56-byte sync-framed acquisition packets with CRC-16/CCITT-FALSE."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.crc_errors = 0
        self.discarded_bytes = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        self.buffer.extend(chunk)
        out: list[bytes] = []
        start = 0
        while start + 56 <= len(self.buffer):
            at = self.buffer.find(b"\xaa\x55", start)
            if at < 0:
                at = len(self.buffer) - (1 if self.buffer[-1:] == b"\xaa" else 0)
                self.discarded_bytes += at - start
                start = at
                break
            self.discarded_bytes += at - start
            start = at
            if start + 56 > len(self.buffer):
                break
            packet = self.buffer[start : start + 56]
            if binascii.crc_hqx(packet[:54], 0xFFFF) != struct.unpack_from("<H", packet, 54)[0]:
                self.crc_errors += 1
                self.discarded_bytes += 1
                start += 1
                continue
            out.append(bytes(packet))
            start += 56
        del self.buffer[:start]
        return out


def _open_capture_stream(capture_dir_or_file: Path):
    """Open a raw.bin, raw.bin.gz, or split raw.bin.gz.part* stream for binary reading."""
    path = Path(capture_dir_or_file)
    if path.is_dir():
        if (path / "raw.bin").is_file():
            return path / "raw.bin", open(path / "raw.bin", "rb")
        if (path / "raw.bin.gz").is_file():
            return path / "raw.bin.gz", gzip.open(path / "raw.bin.gz", "rb")
        parts = sorted(path.glob("raw.bin.gz.part*"))
        if parts:
            buf = io.BytesIO(b"".join(p.read_bytes() for p in parts))
            return parts[0], gzip.GzipFile(fileobj=buf, mode="rb")
        raise FileNotFoundError(f"No raw.bin, raw.bin.gz, or raw.bin.gz.part* found in {path}")
    if path.suffix == ".gz":
        return path, gzip.open(path, "rb")
    if ".gz.part" in path.name:
        prefix = path.name.split(".part")[0]
        parts = sorted(path.parent.glob(f"{prefix}.part*"))
        buf = io.BytesIO(b"".join(p.read_bytes() for p in parts))
        return path, gzip.GzipFile(fileobj=buf, mode="rb")
    return path, open(path, "rb")


def load_capture(capture_dir_or_file: Path) -> tuple[np.ndarray, dict]:
    """Load an acquisition recording (`raw.bin`, `raw.bin.gz`, or split `.gz.part*`)."""
    path, stream = _open_capture_stream(Path(capture_dir_or_file))
    parser = FrameParser()
    packets = bytearray()
    header = ""
    boot_count = 0

    with stream as f:
        head = f.read(65536)
        boot_count += head.count(b"#ACQ,")
        at = head.find(b"#ACQ,")
        end = head.index(b"\n", at) + 1 if at >= 0 else 0
        if at >= 0:
            header = head[at:end].decode("ascii", errors="replace").strip()
        packets.extend(b"".join(parser.feed(head[end:])))
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            boot_count += chunk.count(b"#ACQ,")
            packets.extend(b"".join(parser.feed(chunk)))

    frames = np.frombuffer(packets, dtype=FRAME_DTYPE).copy()
    if len(frames) == 0:
        raise ValueError(f"No decodable frames in {path}")

    seq = frames["seq"].astype(np.int64)
    ds = np.diff(seq)
    dt = np.diff(frames["t_us"].astype(np.int64)) % (1 << 32)
    info = {
        "path": str(path),
        "frames": int(len(frames)),
        "duration_s": float(dt.sum() / 1.0e6),
        "measured_hz": float((len(frames) - 1) * 1.0e6 / dt.sum()),
        "lost_frames": int(np.maximum(ds - 1, 0).sum()),
        "crc_errors": int(parser.crc_errors),
        "overrun": int(np.count_nonzero(frames["flags"] & 2)),
        "spi_errors": int(np.count_nonzero(frames["flags"] & 4)),
        "resets": int(max(0, boot_count - 1) + np.count_nonzero(ds < 0)),
        "header": header,
        "link_ok": bool(
            parser.crc_errors == 0
            and parser.discarded_bytes == 0
            and np.all(ds == 1)
            and seq[0] == 0
            and np.all(dt == 2500)
            and not np.any(frames["flags"] & 6)
        ),
    }
    return frames, info
