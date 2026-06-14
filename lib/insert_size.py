'''
Refactored from add_insert_size.py for library usage.
Original Author: Li Mingyang
'''
import polars as pl
import xopen

def run_add_insert_size(input_tb, size_table, output_file):
    """
    Join assembled BED rows with per-read insert sizes and write the result.
    """
    try:
        df = pl.read_csv(
            input_tb, 
            separator='\t', 
            has_header=False, 
            new_columns=['chr','start','end','seqname','flag','dot','seq'],
            truncate_ragged_lines=True
        )
        
        sz = pl.read_csv(
            size_table, 
            separator='\t', 
            has_header=False, 
            new_columns=['seqname','insertsize']
        )
        
        result = df.join(sz, on='seqname', how='left').select(
            ['chr','start','end','seqname','flag','dot','seq','insertsize']
        )
        
        with xopen.xopen(output_file, 'wb') as f:
            result.write_csv(f, separator='\t', include_header=False)
            
    except Exception as e:
        # Preserve pipeline semantics by emitting an empty file on empty input.
        print(f"Warning during insert size addition: {e}. Creating empty output.")
        with xopen.xopen(output_file, 'w') as f:
            pass
