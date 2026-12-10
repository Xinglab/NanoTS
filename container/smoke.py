"""Generate and verify a small synthetic, diploid NanoTS test case."""

import argparse
from importlib.metadata import version
from pathlib import Path
import os
import random
import shutil

import pysam
import torch


SITES = (418, 454, 487)
CHEMISTRIES = ("cDNA_nanopore_R104", "dRNA_nanopore_R104", "MASseq_PacBio_Revio")


def check_runtime(expected_version):
    from nanoTS.predict_DNN import DNASeqCoverageModel
    from nanoTS.predict_DNN_phase import DNASeqCoverageModel_phase
    from nanoTS.version import __version__

    assert __version__ == version("nanoTS") == expected_version
    assert os.getuid() != 0, "Test must run without root"
    assert torch.version.cuda is None, "This image expects the CPU PyTorch distribution"
    for executable in ("nanoTS", "minimap2", "samtools", "bgzip", "tabix", "whatshap"):
        assert shutil.which(executable), f"Missing executable: {executable}"
    models = Path(os.environ["NANOTS_MODEL_DIR"])
    for stage, model_class in (("unphased", DNASeqCoverageModel), ("phased", DNASeqCoverageModel_phase)):
        for chemistry in CHEMISTRIES:
            checkpoint = models / f"{stage}_{chemistry}_HG002.pth"
            model_class().load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    print(f"NanoTS {__version__}, PyTorch {torch.__version__}, and all six checkpoints verified")


def generate(directory):
    rng = random.Random(61873)
    reference = "".join(rng.choices("ACGT", k=1012))
    alt = {site: rng.choice([base for base in "ACGT" if base != reference[site - 1]]) for site in SITES}
    ref = directory / "reference.fa"
    ref.write_text(f">chr1\n{reference}\n")
    pysam.faidx(str(ref))

    bam = directory / "reads.bam"
    start, end = 370, 556
    ref_read = reference[start:end]
    changed = list(ref_read)
    for site in SITES:
        changed[site - 1 - start] = alt[site]
    alt_read = "".join(changed)
    quality = pysam.qualitystring_to_array("I" * len(ref_read))
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(reference)}]}
    with pysam.AlignmentFile(bam, "wb", header=header) as out:
        for index in range(1200):
            segment = pysam.AlignedSegment()
            segment.query_name = f"test_{index:04d}"
            segment.flag = 16 if index % 4 >= 2 else 0
            segment.reference_id = 0
            segment.reference_start = start
            segment.mapping_quality = 60
            segment.cigarstring = f"{len(ref_read)}M"
            segment.query_sequence = alt_read if index % 2 else ref_read
            segment.query_qualities = quality
            segment.set_tag("NM", len(SITES) if index % 2 else 0)
            out.write(segment)
    pysam.index(str(bam))
    expected = directory / "expected.tsv"
    expected.write_text("".join(f"{site}\t{reference[site - 1]}\t{alt[site]}\n" for site in SITES))


def verify(inputs, outputs):
    expected = {
        (int(site), ref, alt)
        for site, ref, alt in (line.split("\t") for line in (inputs / "expected.tsv").read_text().splitlines())
    }
    for stage in ("unphased", "phased"):
        observed = set()
        with pysam.VariantFile(outputs / f"{stage}_predict.pass.vcf") as vcf:
            for rec in vcf:
                sample = next(iter(rec.samples.values()))
                assert rec.chrom == "chr1" and set(sample["GT"]) == {0, 1}, rec
                assert sample["AD"] == (600, 600) and rec.info["DP"] == sample["DP"] == 1200, rec
                assert rec.info["AF"] == (0.5,) and sample["AF"] == (0.5,), rec
                if stage == "phased":
                    assert sample.phased and sample["PS"] is not None, rec
                key = (rec.pos, rec.ref, rec.alts[0])
                assert key not in observed, rec
                observed.add(key)
        assert observed == expected, (stage, observed, expected)
        print(f"{stage} VCF: {len(observed)} expected SNVs with correct genotypes and counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("runtime").add_argument("version")
    subparsers.add_parser("generate").add_argument("input", type=Path)
    verifier = subparsers.add_parser("verify")
    verifier.add_argument("input", type=Path)
    verifier.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "runtime":
        check_runtime(args.version)
    elif args.command == "generate":
        generate(args.input)
    else:
        verify(args.input, args.output)
