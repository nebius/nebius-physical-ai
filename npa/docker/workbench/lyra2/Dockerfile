# Lyra 2 reconstruction bootstrap. CUDA compiler and NPA are baked; Lyra source,
# its Python/CUDA inference environment, and model weights are runtime fetches.
# Retain the scanned CUDA/Ubuntu closure from rtfetch1. Pin the repair packages
# separately so required startup tools do not depend on Ubuntu snapshots.
FROM ghcr.io/nebius/nebius-physical-ai/npa-lyra2:2.0-rtfetch1@sha256:cd76116ffac0f930bc8a4645ad92ea0848662426f3fe34c498050ae5bc5afc4d

ARG NPA_SOURCE_SHA

LABEL npa.tool="lyra2" \
      npa.version="2.0-rtfetch2" \
      npa.weights="operator-runtime-fetch" \
      org.opencontainers.image.revision="${NPA_SOURCE_SHA}" \
      org.nebius.npa.skypilot-bootstrap-contract="skypilot-0.12.2-v1"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NPA_SKIP_EAGER_IMPORTS=1 \
    NPA_IMAGE_SOURCE_SHA=${NPA_SOURCE_SHA} \
    NPA_BAKED_PYTHON=/opt/npa/.venv/bin/python \
    NPA_LYRA_BASE_PYTHON=/usr/bin/python3.12 \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    CUDA_HOME=/usr/local/cuda \
    PYTHONPATH=/opt/npa/src \
    PATH=/opt/npa/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

USER root
COPY docker/workbench/lyra2/bootstrap-packages.lock /tmp/bootstrap-packages.lock
RUN set -eu; mkdir /tmp/lyra2-debs; \
    while read -r checksum url; do \
      package="/tmp/lyra2-debs/${url##*/}"; \
      curl --fail --location --retry 3 "$url" --output "$package"; \
      printf '%s  %s\n' "$checksum" "$package" | sha256sum --check -; \
    done < /tmp/bootstrap-packages.lock; \
    dpkg -i /tmp/lyra2-debs/*.deb; \
    rm -rf /tmp/lyra2-debs /tmp/bootstrap-packages.lock /opt/npa/src/npa /opt/npa/workflows

COPY pyproject.toml README.md /opt/npa/
COPY src/npa /opt/npa/src/npa
COPY workflows /opt/npa/workflows
COPY --chmod=0755 docker/workbench/lyra2/entrypoint.sh /usr/local/bin/lyra2-entrypoint
COPY --chmod=0644 docker/workbench/lyra2/REDISTRIBUTION.md /usr/share/doc/npa-lyra2/REDISTRIBUTION.md

# Update the retained client's security dependencies without resolving or
# introducing the runtime-only Torch closure.
RUN test "$(printf %s "${NPA_SOURCE_SHA}" | wc -c)" -eq 40 \
    && grep -qx 'ubuntu ALL=(ALL) NOPASSWD:ALL' /etc/sudoers.d/npa-skypilot \
    && python3.12 -m pip install --no-cache-dir --no-deps --upgrade \
      "certifi @ https://files.pythonhosted.org/packages/32/d1/a3652fe2c19134d0d15922177821d863cbd7e842d53a21bbe7e8e3a1b5ac/certifi-2026.10.23-py3-none-any.whl#sha256=e9b54de76e530bb6cf0ccd036787103acb58fd42ba930ea8bf948ddbaa2f61d1" \
    && python3.12 -c "from importlib.metadata import version; assert version('certifi') == '2026.10.23'" \
    && /opt/npa/.venv/bin/python -m pip install --no-cache-dir --no-deps \
      "cryptography @ https://files.pythonhosted.org/packages/d3/69/2c833a049475e0a3444e94c7d0aca0aa51d166374a449b09e92ac98138de/cryptography-50.0.2-cp311-abi3-manylinux_2_34_x86_64.whl#sha256=9dab55f57c74c3cad24c323bacbbd04be4705ba6eb0d92e920b1fc4837ed5079" \
      "pillow @ https://files.pythonhosted.org/packages/a5/4e/bbdec693ca31f64615573dcaeec5d4a47826df7af4016d57f1e80c1edc42/pillow-13.1.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl#sha256=0bbe68f2344519f47dcadbe0e607936d6c0ff17296520e9538a0846bb61df7c2" \
      "pyarrow @ https://files.pythonhosted.org/packages/d3/79/e2fc9b1317b7a21e7bcd57eb035cac3fe72f47af3efe2ec3b4dea9a08a04/pyarrow-26.0.1-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=c718bf97a92a6dea97fd1062c3b9f9e2e83cb9cc926e752289fa4ffff41738f9" \
      "oauthlib @ https://files.pythonhosted.org/packages/df/ef/3b8adde1b32a6f540758bff734d3442c621734c83708e5f02b0ba2f43b84/oauthlib-4.0.1-py3-none-any.whl#sha256=498a298876e996301950a5b053d12c31628bb7b895db03666430c69ce182eb61" \
      "certifi @ https://files.pythonhosted.org/packages/32/d1/a3652fe2c19134d0d15922177821d863cbd7e842d53a21bbe7e8e3a1b5ac/certifi-2026.10.23-py3-none-any.whl#sha256=e9b54de76e530bb6cf0ccd036787103acb58fd42ba930ea8bf948ddbaa2f61d1" \
      "defusedxml @ https://files.pythonhosted.org/packages/07/6c/aa3f2f849e01cb6a001cd8554a88d4c77c5c1a31c95bdf1cf9301e6d9ef4/defusedxml-0.7.1-py2.py3-none-any.whl#sha256=a352e7e428770286cc899e2542b6cdaedb2b4953ff269a210103ec58f6198a61" \
      "PyJWT @ https://files.pythonhosted.org/packages/50/ca/44de4e75f8aadc457f0634be3b542815078ded46dca30efb960edeecad6e/pyjwt-2.15.1-py3-none-any.whl#sha256=42d59d631f7768a1028a64c7ff581a9bf7519804daf91fc5b6c56e30eec5e193" \
    && /opt/npa/.venv/bin/python -m pip install --no-cache-dir --no-deps /opt/npa \
    && /opt/npa/.venv/bin/python -m pip check \
    && /opt/npa/.venv/bin/python -c "from importlib.metadata import version; assert version('certifi') == '2026.10.23'" \
    && python3.12 -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'npa-source.pth').write_text('/opt/npa/src\\n')" \
    && env -u PYTHONPATH python3.12 -c 'import npa' \
    && /opt/npa/.venv/bin/python -m npa.workflows.lyra_stage --help \
    && /opt/npa/.venv/bin/python -c "import importlib.util; assert importlib.util.find_spec('torch') is None" \
    && install -d -o ubuntu -g ubuntu /workspace /home/ubuntu/.cache \
    && chmod -R a+rX /opt/npa \
    && rm -rf /root/.cache /tmp/pip-*

WORKDIR /workspace
USER ubuntu
ENV HOME=/home/ubuntu
# Exercise the contract as the final user before attesting to its behavior.
RUN /usr/local/bin/lyra2-entrypoint /bin/sh -c \
    'set -eu; test -w /tmp; test -w "$HOME"; command -v rsync; command -v service; command -v wget; command -v nc; command -v fusermount; command -v lspci; test -x /usr/sbin/sshd; sudo -n true; dpkg --audit' \
    && dpkg-query -W -f='${Status}\n' openssh-server rsync sudo wget netcat-openbsd fuse pciutils \
      | /opt/npa/.venv/bin/python -c 'import sys; assert sys.stdin.read().splitlines() == ["install ok installed"] * 7' \
    && test "$(/usr/local/bin/lyra2-entrypoint /usr/bin/printf '%s' 'argv with spaces')" = 'argv with spaces'
ENTRYPOINT ["/usr/local/bin/lyra2-entrypoint"]
