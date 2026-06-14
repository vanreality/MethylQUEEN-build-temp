use rust_htslib::bam::ext::BamRecordExtensions;
use bio::io::fasta;
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;
use rust_htslib::bam::{self, Read};
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};
use clap::Parser;
use regex::Regex;

#[derive(Debug, Clone)]
struct ReadData {
	read_name: String,
	flag: u16,
	query_sequence: String,
	cigar: String,
	ref_seq: String,
	thechr: String,
	start: i64,
	end: i64,
}

fn expand_sequences(query_sequence: &str, ref_seq: &str, cigar: &str) -> (String, String) {
	let mut expanded_read_seq = Vec::new();
	let mut expanded_ref_seq = Vec::new();
	let mut ref_pos = 0;
	let mut read_pos = 0;

	let re = Regex::new(r"(\d+)([MIDNSHP=X])").unwrap();
	for cap in re.captures_iter(cigar) {
		let length: usize = cap[1].parse().unwrap();
		let op = &cap[2];
		match &op[..] {
			"M" | "=" | "X" => {
				expanded_read_seq.extend(query_sequence[read_pos..read_pos + length].chars());
				expanded_ref_seq.extend(ref_seq[ref_pos..ref_pos + length].chars());
				ref_pos += length;
				read_pos += length;
			}
			"D" => {
				expanded_read_seq.extend(std::iter::repeat('-').take(length));
				expanded_ref_seq.extend(ref_seq[ref_pos..ref_pos + length].chars());
				ref_pos += length;
			}
			"I" => {
				expanded_read_seq.extend(query_sequence[read_pos..read_pos + length].chars());
				expanded_ref_seq.extend(std::iter::repeat('-').take(length));
				read_pos += length;
			}
			_ => {}
		}
	}

	(
		expanded_read_seq.into_iter().collect(),
		expanded_ref_seq.into_iter().collect(),
	)
}

fn process_read(data: ReadData) -> String {
	let ReadData {
		read_name,
		flag,
		query_sequence,
		cigar,
		ref_seq,
		thechr,
		start,
		end,
	} = data;

	let ref_seq_upper = ref_seq.to_uppercase();
	let (expanded_read_seq, expanded_ref_seq) =
		expand_sequences(&query_sequence, &ref_seq_upper, &cigar);
	let mut seq: Vec<char> = expanded_read_seq.chars().collect();

	for (i, ref_base) in expanded_ref_seq.chars().enumerate() {
		if ref_base == 'C' {
			if seq[i] == 'C' {
				seq[i] = 'M';
			} else if seq[i] == 'T' {
				seq[i] = 'C';
			}
		}
	}

	let modified_sequence: String = seq.into_iter().filter(|&c| c != '-').collect();
	format!(
		"{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
		thechr, start, end, read_name, flag, cigar, modified_sequence
	)
}

#[derive(Parser)]
#[command(name = "pentabase converter")]
#[command(author = "Li Mingyang <limingyang200101@gmail.com>")]
#[command(version = "1.0")]
#[command(about = "Processes BAM files and outputs modified sequences")]
struct Cli {
	#[arg(short, long, help = "BAM file")]
	bam_file: String,

	#[arg(short, long, help = "Reference file, fasta format")]
	ref_file: String,

	#[arg(short, long, help = "Output gzip compressed BED file, with .gz as end (!!Output is not coordinately sorted even if the input is sorted.)")]
	output_bed: String,

	#[arg(short, long, default_value_t = 20, help = "Number of threads")]
	threads: usize,

	#[arg(short, long, default_value_t = 60, help = "MAPQ threshold")]
	mapq: u8,
}

fn main() {
	let cli = Cli::parse();

	rayon::ThreadPoolBuilder::new()
		.num_threads(cli.threads)
		.build_global()
		.unwrap();

	let mut fasta_reader = fasta::IndexedReader::from_file(&cli.ref_file).expect("Error opening reference file");
	let mut bam_reader = bam::Reader::from_path(&cli.bam_file).expect("Error opening BAM file");
	bam_reader.set_threads(cli.threads).expect("Error setting BAM reader threads");

	let output = File::create(&cli.output_bed).expect("Error creating output file");
	let encoder = Arc::new(Mutex::new(GzEncoder::new(output, Compression::default())));

	let chunk_size = 1000;

	let mut all_data = Vec::new();
	let header = bam_reader.header().clone();

	for record in bam_reader.records() {
		let record = record.expect("Error reading BAM record");
		// Keep the SAM flag set aligned with the original Python implementation.
		if record.mapq() >= cli.mapq && !record.is_unmapped() && (record.flags() == 99 || record.flags() == 147 || record.flags() == 0 || record.flags() == 16 || record.flags() == 83 || record.flags() == 163){
			let tid = header.tid2name(record.tid() as u32).to_vec();
			let tid_str = std::str::from_utf8(&tid).expect("Error converting tid to string");

			// Skip reads whose reference window cannot be resolved from the FASTA.
			if let Ok(_) = fasta_reader.fetch(tid_str, record.reference_start() as u64, record.reference_end() as u64) {
				let mut ref_seq = Vec::new();
				fasta_reader.read(&mut ref_seq).expect("Error reading reference sequence");

				let ref_seq_str = String::from_utf8(ref_seq).expect("Error converting reference sequence to string");

				if !ref_seq_str.contains('N') && !record.cigar().to_string().contains('S') {
					let read_data = ReadData {
						read_name: String::from_utf8(record.qname().to_vec()).expect("Error converting read name to string"),
						flag: record.flags(),
						query_sequence: String::from_utf8(record.seq().as_bytes()).expect("Error converting query sequence to string"),
						cigar: record.cigar().to_string(),
						ref_seq: ref_seq_str,
						thechr: tid_str.to_string(),
						start: record.reference_start(),
						end: record.reference_end(),
					};

					all_data.push(read_data);
				}
			} else {
				eprintln!("Warning: Chromosome {} not found in the reference genome. Skipping read.", tid_str);
			}
		}
	}


	all_data.par_chunks(chunk_size).for_each(|chunk| {
		let processed: Vec<String> = chunk.into_par_iter().map(|data| process_read(data.clone())).collect();
		let mut encoder = encoder.lock().unwrap();
		encoder.write_all(processed.concat().as_bytes()).expect("Error writing to output file");
	});

	let encoder = Arc::try_unwrap(encoder).expect("Error unwrapping Arc").into_inner().expect("Error unwrapping Mutex");
	encoder.finish().expect("Error finishing output file");
}
