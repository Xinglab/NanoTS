import pysam
from collections import defaultdict
import argparse
import sys
import subprocess
import pickle
import argparse,sys
from contextlib import redirect_stdout

from nanoTS.bam2tpileup import (
    DEFAULT_MAX_PILEUP_DEPTH,
    PileupError,
    add_max_pileup_depth_argument,
    process_bam,
    validate_max_pileup_depth,
)
from nanoTS.snp_feature_extraction_multiple import extract_VCF_feature,filter_vcf
from nanoTS.predict_DNN import run_predict_dnn
from nanoTS.predict_DNN_phase import run_predict_dnn_phase
from nanoTS.whatshap import run_whatshap,run_command
from nanoTS.version import __version__  
from nanoTS.contigs import DEFAULT_CONTIGS, add_contigs_argument, contig_suffix, resolve_contigs, table_contigs

import os 

import glob
import logging
# Setup logging
logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for more verbosity
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),  # Print logs to console
        # logging.FileHandler("nanoTS.log")  # Uncomment to enable file logging
    ]
)

def run_suffix_qname_by_alignment(bam_in_path, bam_out_path, region=None):
    """
    Suffix each BAM alignment QNAME by a per-read counter, optionally restricting to a region.

    Args:
        bam_in_path (str): Path to input sorted & indexed BAM.
        bam_out_path (str): Path to write the new BAM.
        region (str, optional): Region string (e.g., "chr1" or "chr1:1000-2000").
    """
    logging.info(f"Processing BAM file: {bam_in_path}")
    if not os.path.exists(bam_in_path):
        logging.error(f"Error: Required BAM does not exist: {bam_in_path}")
        sys.exit(1)

    # Open input & output, writing the same header
    bam_in  = pysam.AlignmentFile(bam_in_path, "rb")
    bam_out = pysam.AlignmentFile(bam_out_path, "wb", template=bam_in)

    qname_counts = defaultdict(int)

    # Iterate through either the whole file or a specific region
    iterator = bam_in.fetch(region=region) if region else bam_in.fetch()

    for read in iterator:
        original_qname = read.query_name
        qname_counts[original_qname] += 1
        read.query_name = f"{original_qname}_{qname_counts[original_qname]}"
        bam_out.write(read)

    bam_in.close()
    bam_out.close()

    logging.info(f"Indexing output BAM: {bam_out_path}")
    pysam.index(bam_out_path)
    logging.info("Suffixing complete")


def delete_related_files(outdir):
    """
    Deletes all related files in the specified output directory.
    
    Parameters:
        outdir (str): Path to the output directory.
    """
    # Define file patterns to match
    file_patterns = [
        "H1_features.pkl*", "H2_features.pkl*", "unphased_alt.5.txt*",
        "unphased_alt.txt*", "unphased_features.pkl*", "haplotagged.*",
        "h1.bam*", "h2.bam*", "whatshap*", "unphased_predict.pass.vcf_filtered.vcf",
        "unphased_candidates.txt","unphased_predict.pass.vcf_filtered2.vcf","phased_predict.pass.vcf.tmp"
    ]

    # Loop through each pattern and delete matching files
    for pattern in file_patterns:
        files_to_delete = glob.glob(os.path.join(outdir, pattern))
        for file in files_to_delete:
            try:
                os.remove(file)
                logging.info(f"Deleted: {file}")
            except Exception as e:
                logging.error(f"Error deleting {file}: {e}")
    
def run_phased_call(bam, ref, threads, depth, model, outdir, contigs=None):
    ensure_directory_exists(outdir)
    unphased_dir=hap_dir=outdir
    unphased_step2_feature_alt_file=os.path.join(unphased_dir,'unphased_alt.txt')
    unphased_step2_feature_alt_file_5 = os.path.join(unphased_dir, 'unphased_alt.5.txt')
    unphased_step2_feature_pkl_file = os.path.join(unphased_dir, 'unphased_features.pkl') 
    H1_feature_pkl_file = os.path.join(outdir, 'H1_features.pkl')
    H2_feature_pkl_file = os.path.join(outdir, 'H2_features.pkl') 
    H1_bam=os.path.join(hap_dir, 'h1.bam')
    H2_bam=os.path.join(hap_dir, 'h2.bam')
    
    # List of required files to check
    required_files = [
        H1_bam,
        H2_bam,
        model,
        bam
    ]
    
    # Check if each required file exists
    for file_path in required_files:
        if not os.path.exists(file_path):
            logging.error(f"Error: Required file {file_path} does not exist.")
            sys.exit(1)
    selected_contigs = resolve_contigs(bam, ref, contigs)
    resolve_contigs(H1_bam, ref, selected_contigs)
    resolve_contigs(H2_bam, ref, selected_contigs)
    required_chr_files=[
        unphased_step2_feature_alt_file,
        unphased_step2_feature_alt_file_5,
        unphased_step2_feature_pkl_file
    ]
    # A reused output directory may contain features for other datasets or
    # selections. Only phase contigs present in the current prediction table.
    prediction_table = os.path.join(outdir, 'unphased_predict.txt')
    predicted_contigs = table_contigs(prediction_table) if os.path.exists(prediction_table) else None
    target_chr=[]
    for chrom in selected_contigs:
        if predicted_contigs is not None and chrom not in predicted_contigs:
            continue
        suffix = contig_suffix(chrom)
        missing_files = [path + suffix for path in required_chr_files if not os.path.exists(path + suffix)]
        if missing_files:
            if predicted_contigs is not None:
                raise ValueError(f"Missing unphased intermediate files for {chrom!r}: "
                                 + ', '.join(missing_files))
            continue
        target_chr.append(chrom)
    logging.info(f"Processing chromosomes: {target_chr}")
    if not target_chr:
        raise ValueError("No unphased intermediate files found for the selected contigs. "
                         "Use the same --contigs selection for unphased_call and phased_call.")
    
    phased_predict_detail_file = os.path.join(outdir, 'phased_predict.txt')
    
    for chrom in target_chr:
        suffix = contig_suffix(chrom)
        logging.info(f'Start processing chrom {chrom} H1...')
        H1_feature_for_train = extract_VCF_feature( 
            unphased_step2_feature_alt_file+suffix, H1_bam, ref, threads, depth, unphased_step2_feature_alt_file_5+suffix
        )
        with open(H1_feature_pkl_file+suffix, "wb") as file:
            pickle.dump(H1_feature_for_train, file)
        logging.info(f'Start processing chrom {chrom} H2...')    
        H2_feature_for_train = extract_VCF_feature(
            unphased_step2_feature_alt_file+suffix, H2_bam, ref, threads, depth, unphased_step2_feature_alt_file_5+suffix
        )
        with open(H2_feature_pkl_file+suffix, "wb") as file:
            pickle.dump(H2_feature_for_train, file)
    
    logging.info("Run DNN model")
    run_predict_dnn_phase(unphased_step2_feature_pkl_file,H1_feature_pkl_file,H2_feature_pkl_file,
    unphased_step2_feature_alt_file,model,phased_predict_detail_file,bam,target_chr)
    
    logging.info("Phasing variants")
    tmp_pass_vcf=os.path.join(outdir,'phased_predict.pass.vcf.tmp')
    final_pass_vcf=os.path.join(outdir,'phased_predict.pass.vcf')
    phase_cmd = (
        f"whatshap phase --ignore-read-groups --reference \"{ref}\" "
        f"-o \"{final_pass_vcf}\" "
        f"\"{tmp_pass_vcf}\" \"{bam}\""
    )
    run_command(phase_cmd)
    
    logging.info("Done")
    
def run_haplotype(vcf, ref, bam,outdir,QUAL, contigs=None):
    ensure_directory_exists(outdir)
    # List of required files to check
    required_files = [
        vcf,
        ref,
        bam
    ]
    
    # Check if each required file exists
    for file_path in required_files:
        if not os.path.exists(file_path):
            logging.error(f"Error: Required file {file_path} does not exist.")
            sys.exit(1)
    
    # Proceed with further processing if all files exist
    logging.info("All required files exist. Proceeding with haplotype processing...")
    
    selected_contigs = resolve_contigs(bam, ref, contigs)
    run_whatshap(vcf, ref, bam, outdir,QUAL, selected_contigs)
    logging.info("Done")

def loop_unphased_feature(step2_feature_alt_file,step2_feature_alt_file_5,step2_feature_pkl_file,filtered_variant,filtered_variant_5,bam, ref, threads,depth, contigs=None):
    target_chr=[]
    for chrom in DEFAULT_CONTIGS if contigs is None else contigs:
        suffix = contig_suffix(chrom)
        each_f_var_file=step2_feature_alt_file+suffix
        each_alt5_var=step2_feature_alt_file_5+suffix
        each_filtered_variant=filtered_variant.loc[filtered_variant.loc[:,'chrom']==chrom,:]
        if each_filtered_variant.shape[0]==0:
            continue
        logging.info(f"Start processing {chrom}")
        target_chr.append(chrom)
        each_filtered_variant.to_csv(each_f_var_file, sep='\t', index=False)       
        filtered_variant_5.loc[filtered_variant_5.loc[:,'chrom']==chrom,:].to_csv(each_alt5_var, sep='\t', index=False)
         
        feature_for_train = extract_VCF_feature(each_f_var_file, bam, ref, threads,depth,each_alt5_var)
        with open(step2_feature_pkl_file+suffix, "wb") as file:
            pickle.dump(feature_for_train, file)
    return(target_chr)

def run_unphased_call(bam, ref, region, ALT, total, ratio, threads, depth, model, outdir, contigs=None,
                      max_pileup_depth=DEFAULT_MAX_PILEUP_DEPTH):
    validate_max_pileup_depth(max_pileup_depth)
    ensure_directory_exists(outdir)
    required_files = [
        bam,
        ref,
        model
    ]
    
    # Check if each required file exists
    for file_path in required_files:
        if not os.path.exists(file_path):
            logging.error(f"Error: Required file {file_path} does not exist.")
            sys.exit(1)
    
    # Proceed with further processing if all files exist
    logging.info("All required files exist. Proceeding with unphased call processing...")
    selected_contigs = resolve_contigs(bam, ref, contigs, region)
    logging.info("SNP candidate extraction max_pileup_depth: %s",
                 "0 (unlimited)" if max_pileup_depth == 0 else max_pileup_depth)
    
    
    """
    Run the unphased_call subcommand, which processes the BAM file,
    extracts features, and runs the deep learning prediction.
    """
    step1_candidate_out_file = os.path.join(outdir, 'unphased_candidates.txt') # step1
    step2_feature_pkl_file = os.path.join(outdir, 'unphased_features.pkl') # step2
    step2_feature_alt_file = os.path.join(outdir, 'unphased_alt.txt') # step2
    step2_feature_alt_file_5 = os.path.join(outdir, 'unphased_alt.5.txt') # step2
    step3_predict_detail_file = os.path.join(outdir, 'unphased_predict.txt')

    epsilon = 0.05 / 5

    # Step 1: Process BAM to generate candidate variants
    
    with open(step1_candidate_out_file, "w") as f:
        with redirect_stdout(f):
            process_bam(
                bam,
                ref,
                region,
                min(ALT, 5),
                min(total, 5),
                ratio,
                threads,
                epsilon,
                selected_contigs,
                max_pileup_depth=max_pileup_depth
            )
    
    # Step 2: Filter VCF candidates
    filtered_variant = filter_vcf(
        step1_candidate_out_file,
        step2_feature_alt_file,
        ratio,
        0,
        0,
        ALT,
        total,
        selected_contigs
    )
    filtered_variant_5 = filter_vcf(
        step1_candidate_out_file,
        step2_feature_alt_file_5,
        ratio,
        0,
        0,
        5,
        5,
        selected_contigs
    )
    target_chr=loop_unphased_feature(step2_feature_alt_file,step2_feature_alt_file_5,step2_feature_pkl_file,filtered_variant,filtered_variant_5,bam, ref, threads,depth, selected_contigs)

    if not target_chr:
        logging.info("No SNP candidates found")
        sys.exit(1)
    else:
        # Run DNN prediction
        logging.info("Run DNN model")
        run_predict_dnn(step2_feature_pkl_file, step2_feature_alt_file, model, step3_predict_detail_file, bam,target_chr)
        logging.info("Done")

def ensure_directory_exists(directory):
    """
    Ensure that the specified directory and its parent directories exist.
    If the directory doesn't exist, it will be created, including all child directories.
    
    Args:
        directory (str): Path to the directory to check or create.
    """
    # Create the directory if it doesn't exist
    if not os.path.exists(directory):
        logging.info(f"Directory '{directory}' does not exist. Creating it...")
        os.makedirs(directory, exist_ok=True)
    else:
        logging.info(f"Directory '{directory}' already exists. Continuing...")
        
def run_full_pipeline(bam, ref, model_unphased, model_phased, outdir,
                      threads, ALT, total, ratio, depth, hap_qual,region, contigs=None,
                      max_pileup_depth=DEFAULT_MAX_PILEUP_DEPTH):
    """
    Full NanoTS pipeline from BAM to final phased VCF, then clean up.
    """
    validate_max_pileup_depth(max_pileup_depth)
    logging.info("=== Starting full_pipeline ===")
    selected_contigs = resolve_contigs(bam, ref, contigs, region)
    logging.info(f"Selected contigs: {selected_contigs}")
    ensure_directory_exists(outdir)
    
    # 1) Suffix QNAMEs
    suffixed_bam = os.path.join(outdir, "suffix_qname.bam")
    run_suffix_qname_by_alignment(bam, suffixed_bam,region)
    
    # 2) Unphased SNP calling
    run_unphased_call(
        bam=suffixed_bam,
        ref=ref,
        region=region,
        ALT=ALT,
        total=total,
        ratio=ratio,
        threads=threads,
        depth=depth,
        model=model_unphased,
        outdir=outdir,
        contigs=selected_contigs,
        max_pileup_depth=max_pileup_depth
    )
    
    # 3) Haplotype phasing
    unphased_vcf = os.path.join(outdir, "unphased_predict.pass.vcf")
    run_haplotype(
        vcf=unphased_vcf,
        ref=ref,
        bam=suffixed_bam,
        outdir=outdir,
        QUAL=hap_qual,
        contigs=selected_contigs
    )
    
    # 4) Phased SNP calling
    run_phased_call(
        bam=suffixed_bam,
        ref=ref,
        threads=threads,
        depth=depth,
        model=model_phased,
        outdir=outdir,
        contigs=selected_contigs
    )
    
    # 5) Clean up
    delete_related_files(outdir)
    logging.info("=== full_pipeline complete ===")

def parse_arguments():
    """
    Parse command-line arguments using argparse.
    """
    parser = argparse.ArgumentParser(description="nanoTS: A deep-learning SNP caller for long-read transcriptome sequencing.")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Sub-command to run")
    
    # Subcommand: bam
    parser_bam = subparsers.add_parser("bam", help="Suffix each BAM alignment QNAME by count per read (e.g., read_1, read_2 for split reads).")
    parser_bam.add_argument("-i", "--input", required=True, help="Input sorted BAM file")
    parser_bam.add_argument("-o", "--output", required=True, help="Output BAM file with suffixed QNAMEs")
    parser_bam.add_argument("--region", help="Region to process (e.g., chr1 or chr1:1000-2000).")
    
    # Subcommand: unphased_call
    parser_unphased = subparsers.add_parser("unphased_call", help="Run unphased variant calling")
    parser_unphased.add_argument("--bam", required=True, help="Path to input sorted and indexed BAM file.")
    parser_unphased.add_argument("--ref", required=True, help="Path to reference genome FASTA file.")
    parser_unphased.add_argument("--threads", type=int, default=24, help="Number of threads to use (default: 24).")
    parser_unphased.add_argument("--outdir", required=True, help="Path to output directory.")
    parser_unphased.add_argument("--region", help="Region to process (e.g., chr1 or chr1:1000-2000).")
    parser_unphased.add_argument("--ALT", type=int, default=2, help="Minimum ALT SNP coverage (default: 2).")
    parser_unphased.add_argument("--total", type=int, default=2, help="Minimum total base coverage (default: 2).")
    parser_unphased.add_argument("--ratio", type=float, default=0.05, help="Minimum ALT allele fraction (default: 0.05).")
    parser_unphased.add_argument("--depth", type=int, default=1000, help="Maximum reads to load for each variant. Set 0 to remove the limit (default: 1000).")
    parser_unphased.add_argument("--model", required=True, help="Path to the saved model .pth file.")

    # Subcommand: haplotype
    parser_haplotype = subparsers.add_parser("haplotype", help="Run haplotype phasing")
     
    parser_haplotype.add_argument("--vcf", required=True,
                        help="Path to the input VCF file.")
    parser_haplotype.add_argument("--ref", required=True,
                        help="Path to the reference genome.")
    parser_haplotype.add_argument("--bam", required=True,
                        help="Path to the input BAM file.")
    parser_haplotype.add_argument("--outdir", required=True,
                        help="Directory for haplotype output.")
    parser_haplotype.add_argument(
        "-q", "--QUAL",
        type=int,
        default=10,
        help="Minimum QUAL score to filter SNPs (default: 10)"
    )
                        

    # Subcommand: phased_call
    parser_phased = subparsers.add_parser("phased_call", help="Run phased variant calling")
    #parser_phased.add_argument("--unphased_dir", required=True, help="Path to unphased_call outdir.")
    #parser_phased.add_argument("--hap_dir", required=True, help="Path to haplotype outdir.")
    parser_phased.add_argument("--bam", required=True, help="Path to input sorted and indexed BAM file.")
    parser_phased.add_argument("--ref", required=True, help="Path to reference genome FASTA file.")
    parser_phased.add_argument("--threads", type=int, default=24, help="Number of threads to use (default: 24).")
    parser_phased.add_argument("--outdir", required=True, help="Path to output directory.")
    parser_phased.add_argument("--depth", type=int, default=1000, help="Maximum reads to load for each variant. Set 0 to remove the limit (default: 1000).")
    parser_phased.add_argument("--model", required=True, help="Path to the saved model .pth file.")

    # Subcommand: clean
    parser_clean = subparsers.add_parser("clean", help="Delete all temporary files")
    parser_clean.add_argument("--outdir", required=True, help="Path to result directory.")
    
    # Subcommand: full_pipeline
    parser_full = subparsers.add_parser(
        "full_pipeline",
        help="Run the entire NanoTS pipeline starting from a BAM file."
    )
    parser_full.add_argument("--bam", required=True,
                             help="Input sorted and indexed BAM file")
    parser_full.add_argument("--ref", required=True,
                             help="Reference genome FASTA file")
    parser_full.add_argument("--model_unphased", required=True,
                             help="Path to unphased model (.pth)")
    parser_full.add_argument("--model_phased", required=True,
                             help="Path to phased model (.pth)")
    parser_full.add_argument("--outdir", required=True,
                             help="Output directory for all steps")
    parser_full.add_argument("--threads", type=int, default=24,
                             help="Number of CPU threads (default: 24)")
    parser_full.add_argument("--ALT", type=int, default=2,
                             help="Minimum ALT coverage (default: 2)")
    parser_full.add_argument("--total", type=int, default=2,
                             help="Minimum total coverage (default: 2)")
    parser_full.add_argument("--ratio", type=float, default=0.05,
                             help="Minimum ALT allele fraction (default: 0.05)")
    parser_full.add_argument("--depth", type=int, default=1000,
                             help="Maximum reads per variant (0 = unlimited)")
    parser_full.add_argument("--hap_qual", type=int, default=10,
                             help="QUAL threshold for haplotype phasing (default: 10)")
    parser_full.add_argument("--region", help="Region (e.g., chr1 or chr1:1000-2000)")

    for subparser in (parser_unphased, parser_haplotype, parser_phased, parser_full):
        add_contigs_argument(subparser)

    for subparser in (parser_unphased, parser_full):
        add_max_pileup_depth_argument(subparser)

    return parser.parse_args()

def main():
    args = parse_arguments()
    try:
        if args.command == "bam":
            run_suffix_qname_by_alignment(args.input,args.output,args.region)
        elif args.command == "unphased_call":
            run_unphased_call(
                bam=args.bam,
                ref=args.ref,
                region=args.region,
                ALT=args.ALT,
                total=args.total,
                ratio=args.ratio,
                threads=args.threads,
                depth=args.depth,
                model=args.model,
                outdir=args.outdir,
                contigs=args.contigs,
                max_pileup_depth=args.max_pileup_depth
            )
        elif args.command == "haplotype":
            run_haplotype(
                args.vcf, args.ref,args.bam,args.outdir,args.QUAL,args.contigs
            )
        elif args.command == "phased_call":
            run_phased_call(
            args.bam, args.ref, args.threads, args.depth, args.model, args.outdir,args.contigs
            )
        elif args.command == "clean":
            delete_related_files(args.outdir)
        elif args.command == "full_pipeline":
            run_full_pipeline(
                bam=args.bam,
                ref=args.ref,
                model_unphased=args.model_unphased,
                model_phased=args.model_phased,
                outdir=args.outdir,
                threads=args.threads,
                ALT=args.ALT,
                total=args.total,
                ratio=args.ratio,
                depth=args.depth,
                hap_qual=args.hap_qual,
                region=args.region,
                contigs=args.contigs,
                max_pileup_depth=args.max_pileup_depth
            )
        else:
            print("Invalid command")
            sys.exit(1)

    except (ValueError, PileupError) as exc:
        logging.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

