import re
import sys
import argparse

def extract_stats(log_file, output_file=None):
    stats = {}
    with open(log_file, 'r') as f:
        in_section = False
        for line in f:
            if "Translations per Warp Instruction" in line:
                in_section = True
                continue
            if in_section and "----------------" in line:
                in_section = False
                continue
            
            if in_section:
                m = re.search(r"Translations\[(\d+)\]: (\d+)", line)
                if m:
                    pages = int(m.group(1))
                    count = int(m.group(2))
                    if pages in stats:
                         stats[pages] += count
                    else:
                         stats[pages] = count
    
    # Write output
    out_stream = sys.stdout
    if output_file:
        out_stream = open(output_file, 'w')

    out_stream.write("Unique_Pages,Count\n")
    for pages in sorted(stats.keys()):
        out_stream.write(f"{pages},{stats[pages]}\n")
    
    if output_file:
        out_stream.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract LatPC Figure 3 stats")
    parser.add_argument("log_file", help="Path to simulation log file")
    parser.add_argument("-o", "--output", help="Output CSV file", required=False)
    args = parser.parse_args()

    extract_stats(args.log_file, args.output)
