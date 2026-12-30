"""Stream-download 150 verified 3D multi-modal BraTS patients from MSD Task01_BrainTumour.tar
without storing the 7.09 GB archive on disk.

Pass 1: Resumable HTTP Range streaming from byte 0 until dataset.json and N+buffer imagesTr/*.nii.gz are saved.
Pass 2: HTTP Range scan backwards from the end of the tar archive to extract matching labelsTr/*.nii.gz.
Pass 3: Verify NIfTI shape/spacing/non-empty tumor masks and write data/dataset_manifest.csv.
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


class ResumableHTTPStream(io.RawIOBase):
    """Read-only sequential stream over an HTTP Range-capable URL with automatic reconnects."""

    def __init__(self, url: str, total_size: int, start_pos: int = 0, max_retries: int = 20) -> None:
        super().__init__()
        self.url = url
        self.total_size = total_size
        self.pos = start_pos
        self.max_retries = max_retries
        self._resp = None
        self._open_from(self.pos)

    def _open_from(self, offset: int) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None
        headers = {"User-Agent": "Mozilla/5.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(self.url, headers=headers)
        self._resp = urllib.request.urlopen(req, timeout=60)

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.total_size:
            return b""
        for attempt in range(self.max_retries):
            try:
                if self._resp is None:
                    self._open_from(self.pos)
                data = self._resp.read(size) if size and size > 0 else self._resp.read(65536)
                if not data:
                    if self.pos < self.total_size:
                        raise EOFError(f"Premature EOF at byte {self.pos}")
                    return b""
                self.pos += len(data)
                return data
            except Exception as exc:
                print(f"  [Stream] Reconnect at {self.pos / 1e6:.1f} MB (attempt {attempt + 1}/{self.max_retries}): {exc}")
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                self._open_from(self.pos)
        raise IOError(f"Failed reading stream after {self.max_retries} retries at byte {self.pos}")

    def readinto(self, b) -> int:
        chunk = self.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n

    def close(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None
        super().close()


def is_valid_tar_header(hdr: bytes) -> bool:
    """Validate 512-byte POSIX/ustar tar header via magic and checksum."""
    if len(hdr) != 512 or hdr == b"\x00" * 512:
        return False
    magic = hdr[257:263]
    if not magic.startswith(b"ustar"):
        return False
    chk_field = hdr[148:156].split(b"\x00")[0].strip()
    if not chk_field:
        return False
    try:
        expected = int(chk_field, 8)
    except ValueError:
        return False
    unsigned_sum = sum(hdr[:148]) + 8 * 32 + sum(hdr[156:512])
    return unsigned_sum == expected


def parse_tar_header(hdr: bytes) -> Tuple[str, int, str]:
    """Return (filename, size_bytes, typeflag) from a validated 512-byte header."""
    name = hdr[0:100].split(b"\x00")[0].decode("utf-8", errors="ignore")
    prefix = hdr[345:500].split(b"\x00")[0].decode("utf-8", errors="ignore")
    if prefix:
        name = f"{prefix}/{name}"
    size_raw = hdr[124:136].split(b"\x00")[0].strip()
    size = int(size_raw, 8) if size_raw else 0
    typeflag = chr(hdr[156]) if hdr[156] else "0"
    return name, size, typeflag


def is_valid_gzip(path: Path) -> bool:
    """Quick sanity check that a .nii.gz file exists, is non-empty, and starts with gzip magic."""
    if not path.exists() or path.stat().st_size < 1024:
        return False
    with open(path, "rb") as f:
        magic = f.read(2)
    return magic == b"\x1f\x8b"


def stream_images_pass1(target_count: int = 154) -> List[str]:
    """Stream Task01_BrainTumour.tar from byte 0 using ResumableHTTPStream until target_count images are saved."""
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [p.stem.replace(".nii", "") for p in config.IMAGES_DIR.glob("BRATS_*.nii.gz") if is_valid_gzip(p)]
    )
    if config.DATASET_JSON_PATH.exists() and len(existing) >= target_count:
        print(f"[Pass 1] Already have dataset.json and {len(existing)} valid imagesTr files.")
        return existing

    print(f"[Pass 1] Resumable streaming from {config.MSD_TAR_URL} until {target_count} imagesTr files...")
    t0 = time.time()
    collected: List[str] = list(existing)
    collected_set: Set[str] = set(existing)

    raw_stream = ResumableHTTPStream(config.MSD_TAR_URL, config.MSD_TAR_TOTAL_BYTES)
    buf_stream = io.BufferedReader(raw_stream, buffer_size=1024 * 1024)
    try:
        with tarfile.open(fileobj=buf_stream, mode="r|", bufsize=1024 * 1024) as tf:
            for member in tf:
                name = member.name.lstrip("./")
                base = os.path.basename(name)
                if base.startswith("._"):
                    continue
                if name == "Task01_BrainTumour/dataset.json" and member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        data = fobj.read()
                        config.DATASET_JSON_PATH.write_bytes(data)
                        print(f"  Saved dataset.json ({len(data):,} bytes)")
                elif (
                    name.startswith("Task01_BrainTumour/imagesTr/")
                    and name.endswith(".nii.gz")
                    and member.isfile()
                ):
                    pid = base.replace(".nii.gz", "")
                    out_path = config.IMAGES_DIR / base
                    if pid in collected_set and is_valid_gzip(out_path):
                        if len(collected) >= target_count:
                            break
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    tmp_path = out_path.with_suffix(".tmp")
                    with open(tmp_path, "wb") as out_f:
                        while True:
                            chunk = fobj.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                    os.replace(tmp_path, out_path)
                    if pid not in collected_set:
                        collected.append(pid)
                        collected_set.add(pid)
                    if len(collected) % 15 == 0 or len(collected) == target_count:
                        elapsed = time.time() - t0
                        mb_read = raw_stream.pos / (1024 * 1024)
                        print(
                            f"  Extracted {len(collected)}/{target_count} images | "
                            f"{mb_read:.0f} MB streamed in {elapsed:.1f}s"
                        )
                    if len(collected) >= target_count:
                        break
    finally:
        raw_stream.close()

    print(f"[Pass 1] Done in {time.time() - t0:.1f}s. Total images: {len(collected)}")
    return collected


def fetch_range(url: str, start: int, end_inclusive: int, retries: int = 8) -> bytes:
    """Download an exact HTTP byte range [start, end_inclusive] with retries."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end_inclusive}", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if len(data) == (end_inclusive - start + 1):
                return data
            raise IOError(f"Short range read: got {len(data)}, expected {end_inclusive - start + 1}")
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"  Range retry {attempt + 1}/{retries} after error: {exc}")
            time.sleep(min(12.0, 2.0 * (attempt + 1)))
    return b""


def range_extract_labels_pass2(needed_pids: List[str]) -> Set[str]:
    """Scan backwards from the end of Task01_BrainTumour.tar using HTTP Range requests
    to extract labelsTr/*.nii.gz matching needed_pids.
    """
    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    needed_set = set(needed_pids)
    found: Set[str] = {
        p.stem.replace(".nii", "")
        for p in config.LABELS_DIR.glob("BRATS_*.nii.gz")
        if p.stem.replace(".nii", "") in needed_set and is_valid_gzip(p)
    }
    if len(found) == len(needed_set):
        print(f"[Pass 2] All {len(found)} matching labelsTr files already exist.")
        return found

    total = config.MSD_TAR_TOTAL_BYTES
    head_req = urllib.request.Request(config.MSD_TAR_URL, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(head_req, timeout=20) as hresp:
        srv_len = int(hresp.headers["Content-Length"])
        if srv_len > 0:
            total = srv_len

    chunk_size = 20 * 1024 * 1024
    assert chunk_size % 512 == 0
    cursor_end = total - 1
    carry_tail = b""
    scanned_mb = 0.0
    t0 = time.time()

    print(f"[Pass 2] Scanning tail of tar ({total / 1e9:.3f} GB) for {len(needed_set)} labels...")
    while cursor_end > 0 and len(found) < len(needed_set):
        win_start = max(0, (cursor_end + 1) - chunk_size)
        win_start = (win_start // 512) * 512
        win_bytes = fetch_range(config.MSD_TAR_URL, win_start, cursor_end)
        scanned_mb += len(win_bytes) / (1024 * 1024)

        buf = win_bytes + carry_tail
        buf_base_offset = win_start

        first_header_rel = None
        saw_non_label_dir = False
        limit = len(win_bytes) - (len(win_bytes) % 512)
        for rel in range(0, limit, 512):
            hdr = buf[rel : rel + 512]
            if not is_valid_tar_header(hdr):
                continue
            if first_header_rel is None:
                first_header_rel = rel
            name, size, typeflag = parse_tar_header(hdr)
            norm_name = name.lstrip("./")
            base = os.path.basename(norm_name)

            if base.startswith("._"):
                continue

            if norm_name.startswith("Task01_BrainTumour/imagesT"):
                saw_non_label_dir = True

            if (
                norm_name.startswith("Task01_BrainTumour/labelsTr/")
                and norm_name.endswith(".nii.gz")
                and typeflag in ("0", "\x00")
                and size > 0
            ):
                pid = base.replace(".nii.gz", "")
                if pid in needed_set and pid not in found:
                    data_start = rel + 512
                    data_end = data_start + size
                    if data_end <= len(buf):
                        payload = buf[data_start:data_end]
                    else:
                        abs_start = buf_base_offset + data_start
                        payload = fetch_range(config.MSD_TAR_URL, abs_start, abs_start + size - 1)
                    if payload[:2] == b"\x1f\x8b":
                        out_path = config.LABELS_DIR / base
                        tmp_path = out_path.with_suffix(".tmp")
                        tmp_path.write_bytes(payload)
                        os.replace(tmp_path, out_path)
                        found.add(pid)

        if first_header_rel is not None:
            carry_tail = buf[:first_header_rel]
        else:
            carry_tail = buf[: 30 * 1024 * 1024]

        print(
            f"  Scanned {scanned_mb:.0f} MB from tail | Found {len(found)}/{len(needed_set)} labels ({time.time() - t0:.1f}s)"
        )
        cursor_end = win_start - 1

        if saw_non_label_dir and len(found) == len(needed_set):
            break
        if scanned_mb > 600:
            print("  Warning: Reached 600 MB tail scan cap.")
            break

    print(f"[Pass 2] Extracted {len(found)}/{len(needed_set)} labels in {time.time() - t0:.1f}s.")
    return found


def verify_and_build_manifest(candidate_pids: List[str], target_n: int = config.N_PATIENTS) -> pd.DataFrame:
    """Pass 3: Verify NIfTI shape/zooms/non-empty tumor masks and save first target_n valid cases."""
    print(f"[Pass 3] Verifying NIfTI integrity and selecting {target_n} valid patients...")
    rows: List[Dict] = []
    kept_pids: Set[str] = set()

    for pid in sorted(candidate_pids):
        img_path = config.IMAGES_DIR / f"{pid}.nii.gz"
        lbl_path = config.LABELS_DIR / f"{pid}.nii.gz"
        if not (is_valid_gzip(img_path) and is_valid_gzip(lbl_path)):
            continue
        try:
            img_nii = nib.load(str(img_path))
            lbl_nii = nib.load(str(lbl_path))
            img_shape = img_nii.shape
            lbl_shape = lbl_nii.shape
            if len(img_shape) != 4 or img_shape[3] != 4 or img_shape[:3] != lbl_shape:
                print(f"  Skipping {pid}: mismatched shape img={img_shape} lbl={lbl_shape}")
                continue
            zooms = tuple(float(z) for z in lbl_nii.header.get_zooms()[:3])
            voxel_vol_cm3 = (zooms[0] * zooms[1] * zooms[2]) / 1000.0
            lbl_data = np.asarray(lbl_nii.dataobj, dtype=np.uint8)
            wt_vox = int((lbl_data > 0).sum())
            tc_vox = int(((lbl_data == 2) | (lbl_data == 3)).sum())
            et_vox = int((lbl_data == 3).sum())
            ed_vox = int((lbl_data == 1).sum())
            ncr_vox = int((lbl_data == 2).sum())

            if wt_vox < 10:
                print(f"  Skipping {pid}: near-empty tumor mask (wt_vox={wt_vox})")
                continue

            if len(rows) < target_n:
                kept_pids.add(pid)
                rows.append(
                    {
                        "patient_id": pid,
                        "image_path": str(img_path.relative_to(config.ROOT_DIR)),
                        "label_path": str(lbl_path.relative_to(config.ROOT_DIR)),
                        "dim_x": img_shape[0],
                        "dim_y": img_shape[1],
                        "dim_z": img_shape[2],
                        "num_modalities": img_shape[3],
                        "zoom_x_mm": zooms[0],
                        "zoom_y_mm": zooms[1],
                        "zoom_z_mm": zooms[2],
                        "wt_voxels": wt_vox,
                        "tc_voxels": tc_vox,
                        "et_voxels": et_vox,
                        "ed_voxels": ed_vox,
                        "ncr_voxels": ncr_vox,
                        "wt_vol_cm3": round(wt_vox * voxel_vol_cm3, 4),
                        "tc_vol_cm3": round(tc_vox * voxel_vol_cm3, 4),
                        "et_vol_cm3": round(et_vox * voxel_vol_cm3, 4),
                        "ed_vol_cm3": round(ed_vox * voxel_vol_cm3, 4),
                        "ncr_vol_cm3": round(ncr_vox * voxel_vol_cm3, 4),
                        "has_et": int(et_vox > 0),
                    }
                )
                if len(rows) % 25 == 0:
                    print(f"  Verified {len(rows)}/{target_n} patients...")
        except Exception as exc:
            print(f"  Error reading {pid}: {exc}")

    for folder in (config.IMAGES_DIR, config.LABELS_DIR):
        for p in folder.glob("BRATS_*.nii.gz"):
            pid = p.stem.replace(".nii", "")
            if pid not in kept_pids:
                p.unlink()

    df = pd.DataFrame(rows)
    if len(df) != target_n:
        raise RuntimeError(f"Expected {target_n} verified patients, got {len(df)}")

    df.to_csv(config.MANIFEST_PATH, index=False)
    print(f"[Pass 3] Saved verified manifest for {len(df)} patients -> {config.MANIFEST_PATH}")
    print(
        f"  WT vol cm3: mean={df['wt_vol_cm3'].mean():.2f}, median={df['wt_vol_cm3'].median():.2f}, "
        f"min={df['wt_vol_cm3'].min():.2f}, max={df['wt_vol_cm3'].max():.2f}"
    )
    print(f"  Patients with Enhancing Tumor (ET > 0): {df['has_et'].sum()}/{len(df)}")
    return df


def main() -> None:
    pids = stream_images_pass1(target_count=config.N_PATIENTS + 4)
    found_labels = range_extract_labels_pass2(pids)
    valid_candidates = [p for p in pids if p in found_labels]
    verify_and_build_manifest(valid_candidates, target_n=config.N_PATIENTS)


if __name__ == "__main__":
    main()
