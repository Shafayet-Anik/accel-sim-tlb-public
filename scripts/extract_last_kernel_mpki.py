#!/usr/bin/env python3
"""
Extract last-kernel L2 TLB MPKI from Accel-Sim logs and export to CSV/XLSX.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional


RE_PROCESSING_KERNEL = re.compile(r"Processing kernel .*kernel-(\d+)-ctx_")
RE_KERNEL_NAME = re.compile(r"^-kernel name\s*=\s*(.+?)\s*$")
RE_LAUNCH_UID = re.compile(r"launching kernel name:\s*(.+?)\s+uid:\s*(\d+)")
RE_L2_TLB_HEADER = re.compile(
    r"^=+\s+L2_TLB.*Statistics(?:\s+for\s+kernel-(\d+))?\s*=+\s*$"
)
RE_SECTION_HEADER = re.compile(r"^=+.*=+\s*$")
RE_MPKI = re.compile(r"^\s*MPKI:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")


@dataclass
class Row:
    file: str
    last_kernel_id: Optional[int]
    last_kernel_name: str
    l2_tlb_mpki: Optional[float]
    mpki_line_number: Optional[int]
    status: str


def parse_last_l2_tlb_mpki(log_path: str) -> Row:
    current_kernel_id: Optional[int] = None
    current_kernel_name: str = ""
    kernel_name_by_id: Dict[int, str] = {}

    in_l2_tlb_section = False
    l2_tlb_kernel_id: Optional[int] = None

    last_mpki: Optional[float] = None
    last_mpki_line: Optional[int] = None
    last_mpki_kernel_id: Optional[int] = None
    last_mpki_kernel_name: str = ""

    with open(log_path, "r", errors="replace") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\n")

            m_processing = RE_PROCESSING_KERNEL.search(line)
            if m_processing:
                current_kernel_id = int(m_processing.group(1))

            m_kernel_name = RE_KERNEL_NAME.search(line)
            if m_kernel_name:
                current_kernel_name = m_kernel_name.group(1).strip()
                if current_kernel_id is not None:
                    kernel_name_by_id[current_kernel_id] = current_kernel_name

            m_launch = RE_LAUNCH_UID.search(line)
            if m_launch:
                launch_name = m_launch.group(1).strip()
                launch_uid = int(m_launch.group(2))
                kernel_name_by_id[launch_uid] = launch_name
                current_kernel_id = launch_uid
                current_kernel_name = launch_name

            m_l2_header = RE_L2_TLB_HEADER.search(line)
            if m_l2_header:
                in_l2_tlb_section = True
                if m_l2_header.group(1) is not None:
                    l2_tlb_kernel_id = int(m_l2_header.group(1))
                else:
                    l2_tlb_kernel_id = current_kernel_id
                continue

            if in_l2_tlb_section and RE_SECTION_HEADER.match(line) and not RE_L2_TLB_HEADER.match(line):
                in_l2_tlb_section = False
                l2_tlb_kernel_id = None

            if in_l2_tlb_section:
                m_mpki = RE_MPKI.search(line)
                if m_mpki:
                    last_mpki = float(m_mpki.group(1))
                    last_mpki_line = lineno
                    last_mpki_kernel_id = l2_tlb_kernel_id
                    if last_mpki_kernel_id is not None:
                        last_mpki_kernel_name = kernel_name_by_id.get(
                            last_mpki_kernel_id, current_kernel_name
                        )
                    else:
                        last_mpki_kernel_name = current_kernel_name

    if last_mpki is None:
        return Row(
            file=log_path,
            last_kernel_id=None,
            last_kernel_name="",
            l2_tlb_mpki=None,
            mpki_line_number=None,
            status="no_l2_tlb_mpki_found",
        )

    return Row(
        file=log_path,
        last_kernel_id=last_mpki_kernel_id,
        last_kernel_name=last_mpki_kernel_name,
        l2_tlb_mpki=last_mpki,
        mpki_line_number=last_mpki_line,
        status="ok",
    )


def expand_inputs(inputs: List[str]) -> List[str]:
    files: List[str] = []
    for pattern in inputs:
        matches = glob.glob(pattern)
        if not matches and os.path.isfile(pattern):
            matches = [pattern]
        files.extend(matches)
    uniq = sorted({f for f in files if os.path.isfile(f)})
    return uniq


def write_csv(rows: List[Row], output_path: str) -> None:
    fieldnames = [
        "file",
        "last_kernel_id",
        "last_kernel_name",
        "l2_tlb_mpki",
        "mpki_line_number",
        "status",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "file": r.file,
                    "last_kernel_id": r.last_kernel_id,
                    "last_kernel_name": r.last_kernel_name,
                    "l2_tlb_mpki": r.l2_tlb_mpki,
                    "mpki_line_number": r.mpki_line_number,
                    "status": r.status,
                }
            )


def write_xlsx(rows: List[Row], output_path: str) -> None:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError(
            "XLSX output requires openpyxl. Install with: pip install openpyxl"
        ) from exc

    wb = Workbook()
    ws = wb.active
    ws.title = "l2_tlb_mpki"
    headers = [
        "file",
        "last_kernel_id",
        "last_kernel_name",
        "l2_tlb_mpki",
        "mpki_line_number",
        "status",
    ]
    ws.append(headers)
    for r in rows:
        ws.append(
            [
                r.file,
                r.last_kernel_id,
                r.last_kernel_name,
                r.l2_tlb_mpki,
                r.mpki_line_number,
                r.status,
            ]
        )
    wb.save(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract L2 TLB MPKI from the last kernel in each log file."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["/accel-sim/log_files/*.log"],
        help="Input files/globs. Default: /accel-sim/log_files/*.log",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="last_kernel_l2_tlb_mpki.csv",
        help="Output file (.csv or .xlsx). Default: last_kernel_l2_tlb_mpki.csv",
    )
    args = parser.parse_args()

    files = expand_inputs(args.inputs)
    if not files:
        print("No input files found.", file=sys.stderr)
        return 1

    rows = [parse_last_l2_tlb_mpki(path) for path in files]
    output = args.output
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    if output.lower().endswith(".xlsx"):
        write_xlsx(rows, output)
    else:
        write_csv(rows, output)

    ok_count = sum(1 for r in rows if r.status == "ok")
    miss_count = len(rows) - ok_count
    print(
        f"Wrote {len(rows)} rows to {output} (ok={ok_count}, missing={miss_count})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
