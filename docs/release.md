# Releasing Gateburner

Gateburner supports Linux with Python 3.12 or later.

- Install the CPU scheduler and profiler with `pip install gateburner`.
- Install NumPy and SciPy support with `pip install 'gateburner[dsp]'`.
- Install NVIDIA telemetry with `pip install 'gateburner[gpu]'`. For CUDA array execution install CuPy matching the deployment CUDA runtime separately.
- Install contributor dependencies with `pip install -e '.[dev]'`.

## Verification

Run `bash tools/distributions.sh` from the checkout. It builds the source archive,
rebuilds the wheel from the archive, checks metadata, and exercises the installed
CLI and process pool in a clean environment outside the import path of the source.
Inspect the artifacts under `build/package.*/dist/`.

## Publishing

1. Configure a [PyPI trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for project `gateburner`, owner `anarkiwi`, repository `gateburner`, workflow
   `publish.yml`, environment `pypi`. Configure the corresponding GitHub environment
   with release tag restrictions and reviewer approval.
2. Update the version in `pyproject.toml`, merge through CI and publish a GitHub
   release tagged `v<version>` on the verified commit.
3. The release workflow reruns CI and verifies the installed wheel version against
   the tag. The publish job uses OIDC to upload the verified distributions from
   the same run. Only this job receives permission to request an identity token.
4. Check the release files on PyPI. For corrections, issue a new version.
