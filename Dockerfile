FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NANOTS_MODEL_DIR=/opt/nanots/models

# Debian trixie provides SAMtools >= 1.20 and bgzip/tabix via the tabix package.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 minimap2 samtools tabix \
    && rm -rf /var/lib/apt/lists/*

COPY container/requirements.txt /tmp/nanots-requirements.txt
# NanoTS currently runs both inference stages on CPU. Use the CPU wheel to
# avoid including an unused CUDA stack.
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' \
    && python -m pip install -r /tmp/nanots-requirements.txt \
    && rm /tmp/nanots-requirements.txt

ARG NANOTS_VERSION
ARG NANOTS_REVISION
LABEL org.opencontainers.image.title="NanoTS" \
      org.opencontainers.image.source="https://github.com/Xinglab/NanoTS" \
      org.opencontainers.image.licenses="GPL-3.0-only" \
      org.opencontainers.image.version="${NANOTS_VERSION}" \
      org.opencontainers.image.revision="${NANOTS_REVISION}"

COPY pyproject.toml setup.py README.md LICENSE /tmp/nanots/
COPY source/ /tmp/nanots/source/
RUN python -m pip install --no-deps --no-build-isolation /tmp/nanots \
    && python -m pip check \
    && if [ -n "$NANOTS_VERSION" ]; then python -c 'import sys; from importlib.metadata import version; from nanoTS.version import __version__; assert version("nanoTS") == __version__ == sys.argv[1]' "$NANOTS_VERSION"; fi \
    && rm -rf /tmp/nanots \
    && install -d -o 10001 -g 10001 /work
COPY model/*.pth ${NANOTS_MODEL_DIR}/
COPY LICENSE /opt/nanots/LICENSE

WORKDIR /work
USER 10001:10001
ENTRYPOINT ["nanoTS"]
CMD ["--help"]
