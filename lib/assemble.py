'''
Refactored from assemble_r2.py for library usage.
Original Author: Li Mingyang
'''
import pysam
from collections import defaultdict
import xopen
import sys

def get_reference_sequence(fasta, chrom, start, end):
    """Return the uppercase reference sequence for ``chrom:start-end``."""
    return fasta.fetch(chrom, start, end).upper()

def run_assembly(input_file, output_file, reference_fasta):
    """
    Merge paired reads when the gap can be resolved without inventing CG context.

    When the inter-read gap contains a potential CG motif, the mates are written
    separately to preserve the original methylation evidence.
    """
    fasta = pysam.FastaFile(reference_fasta)
    
    # Group all fragments by read name so paired records can be reconstructed together.
    reads = defaultdict(list)
    
    with xopen.xopen(input_file, 'r') as f:
        for line in f:
            try:
                fields = line.strip().split('\t')
                if len(fields) < 7:
                    continue
                chrom, start, end, readname, flag, cigar, sequence = fields[:7]
                start = int(start)
                end = int(end)
                reads[readname].append((chrom, start, end, flag, sequence))
            except ValueError:
                continue
    
    with xopen.xopen(output_file, 'w') as fo:
        for readname, pair in reads.items():
            if len(pair) != 2:
                continue
            
            (chrom1, start1, end1, flag1, seq1), (chrom2, start2, end2, flag2, seq2) = sorted(pair, key=lambda x: x[1])
            if chrom1 != chrom2:    
                fo.write(f"{chrom1}\t{start1}\t{end1}\t{readname}\t{flag1}\t.\t{seq1}\n")
                fo.write(f"{chrom2}\t{start2}\t{end2}\t{readname}\t{flag2}\t.\t{seq2}\n")
                continue
            if end1 >= start2:  # Overlapping reads
                merged_seq = seq1[:start2-start1] + seq2
                fo.write(f"{chrom1}\t{start1}\t{end2}\t{readname}\t{flag1}|{flag2}\t.\t{merged_seq}\n")
            else:  # Non-overlapping reads
                # Keep mates separate if the reference gap could introduce a CG boundary.
                ref_seq = get_reference_sequence(fasta, chrom1, end1, start2)
                if 'CG' in ref_seq or (ref_seq[-1] == 'C' and seq2[0] == 'G'):
                    fo.write(f"{chrom1}\t{start1}\t{end1}\t{readname}\t{flag1}\t.\t{seq1}\n")
                    fo.write(f"{chrom2}\t{start2}\t{end2}\t{readname}\t{flag2}\t.\t{seq2}\n")
                else:
                    merged_seq = seq1 + ref_seq + seq2
                    fo.write(f"{chrom1}\t{start1}\t{end2}\t{readname}\t{flag1}|{flag2}\t.\t{merged_seq}\n")
