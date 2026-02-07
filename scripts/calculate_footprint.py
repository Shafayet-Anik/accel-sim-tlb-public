#!/usr/bin/env python3
import sys
import subprocess
from pathlib import Path

def count_unique_pages(kernelslist_path):
    kernelslist = Path(kernelslist_path)
    trace_dir = kernelslist.parent
    
    unique_pages = set()
    page_size = 4096
    
    with open(kernelslist, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Memcpy') or line.startswith('#'):
                continue
            
            trace_file = trace_dir / line
            if not trace_file.exists():
                print(f"Warning: {trace_file} does not exist", file=sys.stderr)
                continue
                
            print(f"Processing {trace_file.name}...", file=sys.stderr)
            
            try:
                # Use gzcat if ends with .gz, xzcat if .xz, cat otherwise
                if str(trace_file).endswith('.xz'):
                    cat_cmd = ['xzcat', str(trace_file)]
                elif str(trace_file).endswith('.gz'):
                    cat_cmd = ['gzcat', str(trace_file)]
                else:
                    cat_cmd = ['cat', str(trace_file)]
                    
                proc = subprocess.Popen(cat_cmd, stdout=subprocess.PIPE, text=True)
                
                for line in proc.stdout:
                    parts = line.split()
                    if not parts or not parts[0][0].isdigit(): 
                        if not parts: continue
                        try:
                            int(parts[0], 16)
                        except ValueError:
                            continue
                    
                    try:
                        # 0: PC
                        # 1: mask
                        mask_hex = parts[1]
                        active_mask_int = int(mask_hex, 16)
                        # active_threads = bin(active_mask_int).count('1') # Just for reference

                        mask_bits = []
                        for i in range(32):
                            if (active_mask_int >> i) & 1:
                                mask_bits.append(True)
                            else:
                                mask_bits.append(False)
                        
                        # 2: dest_num
                        dest_num = int(parts[2])
                        
                        # opcode idx
                        opcode_idx = 3 + dest_num
                        opcode = parts[opcode_idx]
                        
                        # Check if memory instruction
                        is_mem = False
                        # List from simulator source or heuristics
                        mem_ops = ['LD', 'ST', 'ATOM', 'TEX', 'LDC']
                        for op in mem_ops:
                            if op in opcode:
                                is_mem = True
                                break
                        
                        if not is_mem:
                            continue
                            
                        # src_num idx
                        src_num_idx = opcode_idx + 1
                        src_num = int(parts[src_num_idx])
                        
                        # width idx
                        width_idx = src_num_idx + 1 + src_num
                        mem_width = int(parts[width_idx])
                        
                        if mem_width > 0:
                            # address_mode idx
                            mode_idx = width_idx + 1
                            if mode_idx >= len(parts):
                                continue # Should not happen for valid mem inst
                            address_mode = int(parts[mode_idx])
                            
                            addr_start_idx = mode_idx + 1
                            
                            if address_mode == 0: # list_all
                                # addresses are listed for active threads? 
                                # Simulator logic: "read addresses one by one from the file... if mask_bits.test(s) ss >> addr else addr=0"
                                # So there are 32 tokens?? No wait.
                                # "if (mask_bits.test(s)) ss >> std::hex >> memadd_info->addrs[s]; else memadd_info->addrs[s] = 0;"
                                # This implies it consumes tokens ONLY for active threads.
                                current_idx = addr_start_idx
                                for s in range(32):
                                    if mask_bits[s]:
                                        if current_idx < len(parts):
                                            addr = int(parts[current_idx], 16)
                                            unique_pages.add(addr // page_size)
                                            current_idx += 1
                                        else:
                                            break

                            elif address_mode == 1: # base_stride
                                # base_address (hex) stride (dec)
                                base_addr = int(parts[addr_start_idx], 16)
                                stride = int(parts[addr_start_idx+1])
                                
                                # Logic from inst_memadd_info_t::base_stride_decompress
                                first_bit1_found = False
                                addra = base_addr
                                
                                for s in range(32):
                                    if mask_bits[s] and not first_bit1_found:
                                        first_bit1_found = True
                                        # addrs[s] = base_addr
                                        unique_pages.add(base_addr // page_size)
                                    elif first_bit1_found:
                                        if mask_bits[s]:
                                            addra += stride
                                            unique_pages.add(addra // page_size)
                                
                            elif address_mode == 2: # base_delta
                                # base_address (hex)
                                base_addr = int(parts[addr_start_idx], 16)
                                current_idx = addr_start_idx + 1
                                
                                # Logic from inst_memadd_info_t::base_delta_decompress
                                first_bit1_found = False
                                last_address = 0
                                
                                for s in range(32):
                                    if mask_bits[s] and not first_bit1_found:
                                        unique_pages.add(base_addr // page_size)
                                        first_bit1_found = True
                                        last_address = base_addr
                                    elif mask_bits[s] and first_bit1_found:
                                        delta = int(parts[current_idx])
                                        current_idx += 1
                                        addr = last_address + delta
                                        unique_pages.add(addr // page_size)
                                        last_address = addr

                    except (ValueError, IndexError):
                        continue
                        
                proc.wait()
                
            except Exception as e:
                print(f"Error processing {trace_file}: {e}", file=sys.stderr)
                
    total_mb = len(unique_pages) * page_size / (1024 * 1024)
    print(f"Unique 4KB Pages: {len(unique_pages)}")
    print(f"Total Footprint: {total_mb:.4f} MB")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: calculate_sim_footprint.py <kernelslist>")
        sys.exit(1)
    count_unique_pages(sys.argv[1])
