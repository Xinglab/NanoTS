#!/usr/bin/env bash
set -euo pipefail

image=${1:?Usage: bash container/smoke-test.sh IMAGE VERSION}
expected_version=${2:?Supply the NanoTS version without a leading v}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
test_dir=$(mktemp -d)
trap 'rm -rf -- "$test_dir"' EXIT
mkdir "$test_dir/input" "$test_dir/output"

common=(--rm --network none --read-only --tmpfs /tmp --cap-drop ALL
        --security-opt no-new-privileges
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1)
as_host=(--user "$(id -u):$(id -g)")
script=(--mount "type=bind,src=$here/smoke.py,dst=/smoke.py,readonly" --entrypoint python)
input=(--mount "type=bind,src=$test_dir/input,dst=/in,readonly")
output=(--mount "type=bind,src=$test_dir/output,dst=/out")

# Check the image's default user and packaged runtime before testing a caller's UID/GID.
docker run "${common[@]}" "$image" --help
docker run "${common[@]}" "${script[@]}" "$image" /smoke.py runtime "$expected_version"
docker run "${common[@]}" "${as_host[@]}" "${script[@]}" \
  --mount "type=bind,src=$test_dir/input,dst=/in" "$image" /smoke.py generate /in
docker run "${common[@]}" "${as_host[@]}" "${input[@]}" "${output[@]}" "$image" full_pipeline \
  --bam /in/reads.bam --ref /in/reference.fa --region chr1:371-556 --threads 2 \
  --model_unphased /opt/nanots/models/unphased_dRNA_nanopore_R104_HG002.pth \
  --model_phased /opt/nanots/models/phased_dRNA_nanopore_R104_HG002.pth \
  --outdir /out --hap_qual 10
docker run "${common[@]}" "${as_host[@]}" "${input[@]}" "${script[@]}" \
  --mount "type=bind,src=$test_dir/output,dst=/out,readonly" "$image" /smoke.py verify /in /out
test "$(stat -c %u "$test_dir/output/phased_predict.pass.vcf")" = "$(id -u)"
