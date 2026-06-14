'''
Refactored from assemble_r2_single.py for library usage.
Original Author: Li Mingyang
'''
import xopen
from collections import defaultdict

def run_naming(input_file, output_file):
    """
    Emit read names that appear fewer or more than two times in the intersection.

    These names are used by the single-end rescue branch of the assemble
    pipeline to pull candidate reads back out of the original BAM.
    """
    reads = defaultdict(list)
    
    with xopen.xopen(input_file, 'r') as f:
        for line in f:
            try:
                fields = line.strip().split('\t')
                if len(fields) < 4: continue
                readname = fields[3]
                reads[readname].append(1) 
            except ValueError:
                continue
    
    with xopen.xopen(output_file, 'w') as fos:
        for readname, pair in reads.items():
            if len(pair) != 2:
                fos.write(f"{readname}\n")
