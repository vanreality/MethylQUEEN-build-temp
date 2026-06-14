'''
Refactored from test_convert.py for library usage.
Original Author: Li Mingyang
'''
import pysam
from pysam import bcftools
from tqdm.auto import tqdm
import os

def remove_softclips(seq, qual, cigartuples):
    """
    Remove soft-clipped bases from the beginning and end of the read.
    Returns updated (seq, qual, cigartuples).
    """
    if cigartuples is None:
        return seq, qual, cigartuples

    cigars = list(cigartuples)
    # Remove leading softclip (CIGAR op code 4)
    if cigars and cigars[0][0] == 4:
        sc_len = cigars[0][1]
        seq = seq[sc_len:]
        if qual is not None:
            qual = qual[sc_len:]
        cigars = cigars[1:]

    # Remove trailing softclip (CIGAR op code 4)
    if cigars and cigars[-1][0] == 4:
        sc_len = cigars[-1][1]
        seq = seq[:-sc_len]
        if qual is not None:
            qual = qual[:-sc_len]
        cigars = cigars[:-1]

    return seq, qual, cigars

def run_conversion(input_bam, output_bam, reference):
    """
    Main logic to convert reads.
    """
    fasta = pysam.FastaFile(reference)
    
    with pysam.AlignmentFile(input_bam, 'rb') as in_bam:
        with pysam.AlignmentFile(output_bam, 'wb', template=in_bam) as out_bam:
            for read in tqdm(in_bam, desc="Converting reads", unit=" reads"):
                # Reads already matching the expected orientation can pass through untouched.
                if read.flag in {0, 99, 147}:
                    out_bam.write(read)
                    continue

                # Reverse-oriented reads need sequence normalization and CIGAR adjustment.
                if any(op in {1, 2} for op, _ in read.cigartuples):
                    continue

                trimmed_seq, trimmed_qual, trimmed_cigar = remove_softclips(
                    read.seq, read.qual, read.cigartuples
                )
                original_seq = trimmed_seq
                # Prepend a placeholder base so the rewritten sequence stays aligned.
                modified_seq = 'N' + original_seq
                modified_length = len(modified_seq)
                
                new_pos = max(read.pos - 1, 0)
                
                # Represent the synthetic leading base with an extra match in the CIGAR.
                new_cigar = []
                new_cigar.append((pysam.CMATCH, 1))
                if trimmed_cigar:
                    new_cigar.extend(trimmed_cigar)
                else:
                    new_cigar.append((pysam.CMATCH, modified_length - 1))
                
                # Fetch the prepended base plus one look-ahead base from the reference.
                ref_name = in_bam.get_reference_name(read.reference_id)
                ref_start = new_pos
                ref_end = new_pos + modified_length + 1
                try:
                    ref_seq = fasta.fetch(ref_name, ref_start, ref_end).upper()
                except:
                    ref_seq = 'N' * (modified_length + 1)
                
                if len(ref_seq) < modified_length + 1:
                    ref_seq += 'N' * (modified_length + 1 - len(ref_seq))
                
                modified_list = list(modified_seq)
                modified_list[0] = ref_seq[0]
                i = 0
                while i < modified_length:
                    read_base = modified_list[i]
                    ref_base = ref_seq[i] if i < len(ref_seq) else 'N'
                    
                    if read_base == 'A':
                        if ref_base == 'A':
                            modified_list[i] = 'A'
                        elif ref_base == 'G':
                            modified_list[i] = 'G'
                    elif read_base == 'C':
                        if i < len(ref_seq) - 1 and ref_seq[i] == 'C' and ref_seq[i+1] == 'G':
                            if i + 1 < modified_length:
                                next_read_base = modified_list[i+1]
                                if next_read_base == 'A':
                                    modified_list[i] = 'T'
                                    modified_list[i+1] = 'G'
                                    i += 1
                        else:
                            modified_list[i] = 'T'
                    elif read_base in {'G', 'T'}:
                        pass
                    i += 1
                
                modified_seq = ''.join(modified_list)
                
                # Trim the synthetic tail when it would create a terminal CG context.
                extra_ref_base = ref_seq[modified_length] if modified_length < len(ref_seq) else 'N'
                if extra_ref_base == 'G' and modified_seq and modified_seq[-1] == 'C':
                    modified_seq = modified_seq[:-1]
                    if new_cigar:
                        last_op, last_len = new_cigar[-1]
                        if last_len > 1:
                            new_cigar[-1] = (last_op, last_len - 1)
                        else:
                            new_cigar.pop()
                
                read.seq = modified_seq
                if read.qual is not None:
                    read.qual = 'I' + (trimmed_qual if trimmed_qual is not None else '')
                read.pos = new_pos
                read.cigar = new_cigar
                
                out_bam.write(read)
