#!/usr/bin/env python3
"""
Count unique 4KB pages accessed in Accel-Sim trace files.
"""

import sys
import subprocess
import re
from pathlib import Path

def extract_pages_from_trace(trace_file, page_size=4096):
    """Extract unique page numbers from a compressed trace file."""
    pages = set()
    
    # Decompress and read trace
    try:
        result = subprocess.run(
            ['xzcat', str(trace_file)],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Parse each line looking for memory addresses
        # Format: PC mask dest_num [reg_dests] opcode src_num [reg_srcs] mem_width [addresscompress?] [mem_addresses] immediate
        for line in result.stdout.splitlines():
            # Look for load/store instructions
            if any(op in line for op in ['LDG', 'STG', 'LD.E', 'ST.E']):
                parts = line.split()
                
                # Find the warp mask (second field, hex with 'f's)
                if len(parts) < 2:
                    continue
                    
                try:
                    mask_str = parts[1]
                    mask = int(mask_str, 16)
                    active_threads = bin(mask).count('1')
                except (ValueError, IndexError):
                    continue
                
                # Find hex address in the line
                addr_idx = None
                for i, part in enumerate(parts):
                    if part.startswith('0x') and len(part) > 10:  # Memory address
                        addr_idx = i
                        break
                
                if addr_idx is None:
                    continue
                
                try:
                    # Get address, compression flag, and memory width
                    base_addr = int(parts[addr_idx], 16)
                    compress = int(parts[addr_idx - 1]) if addr_idx > 0 else 0
                    mem_width = int(parts[addr_idx - 2]) if addr_idx > 1 else 4
                    
                    if compress == 1:
                        # Compressed: expand for all active threads
                        for thread in range(active_threads):
                            addr = base_addr + (thread * mem_width)
                            page_num = addr // page_size
                            pages.add(page_num)
                    else:
                        # Uncompressed: single address
                        page_num = base_addr // page_size
                        pages.add(page_num)
                        
                except (ValueError, IndexError):
                    continue
                        
    except subprocess.CalledProcessError as e:
        print(f"Error reading {trace_file}: {e}", file=sys.stderr)
        return pages
    
    return pages

def count_unique_pages_in_kernelslist(kernelslist_path, page_size=4096):
    """Count unique pages across all kernels in a kernelslist."""
    kernelslist = Path(kernelslist_path)
    trace_dir = kernelslist.parent
    
    all_pages = set()
    kernel_count = 0
    
    print(f"Processing kernelslist: {kernelslist}")
    
    with open(kernelslist, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Memcpy'):
                continue
            
            # Kernel trace file
            trace_file = trace_dir / line
            if not trace_file.exists():
                print(f"Warning: {trace_file} not found", file=sys.stderr)
                continue
            
            kernel_count += 1
            print(f"  Kernel {kernel_count}: {line}...", end='', flush=True)
            
            pages = extract_pages_from_trace(trace_file, page_size)
            all_pages.update(pages)
            
            print(f" {len(pages)} unique pages")
    
    return all_pages, kernel_count

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 count_unique_pages.py <kernelslist.g>")
        sys.exit(1)
    
    kernelslist_path = sys.argv[1]
    page_size = 4096  # 4KB pages
    
    all_pages, kernel_count = count_unique_pages_in_kernelslist(kernelslist_path, page_size)
    
    print(f"\n{'='*60}")
    print(f"Total kernels processed: {kernel_count}")
    print(f"Unique 4KB pages accessed: {len(all_pages)}")
    print(f"Total memory footprint: {len(all_pages) * page_size / (1024*1024):.2f} MB")
    print(f"{'='*60}")
