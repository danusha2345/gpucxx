#!/usr/bin/env bash
set -euo pipefail

# Build and package a Linux x64 release archive for gpucxx:
#   dist/gpucxx-v<VER>-linux-x64.tar.gz
#   dist/SHA256SUMS.txt

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Resolve version from root Cargo.toml ([workspace.package] version = "x.y.z")
if [[ -n "${GPUCXX_VERSION:-}" ]]; then
    VERSION="${GPUCXX_VERSION}"
else
    VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
fi

if [[ -z "${VERSION}" ]]; then
    echo "error: could not determine version from Cargo.toml" >&2
    exit 1
fi

ARCHIVE_BASENAME="gpucxx-v${VERSION}-linux-x64"
DIST_DIR="${REPO_ROOT}/dist"
STAGE_DIR="${DIST_DIR}/${ARCHIVE_BASENAME}"
TARBALL="${DIST_DIR}/${ARCHIVE_BASENAME}.tar.gz"
FATBIN="${REPO_ROOT}/cuda/gpucxx_kernels.fatbin"

echo "==> gpucxx Linux x64 release build (v${VERSION})"

if [[ ! -f "${FATBIN}" ]]; then
    echo "error: missing ${FATBIN}; build the universal CUDA fatbin first." >&2
    exit 1
fi

echo "==> Running workspace tests (cargo test --workspace)"
cargo test --workspace

echo "==> Building release binary (cargo build --release --workspace)"
cargo build --release --workspace

BIN_PATH="${REPO_ROOT}/target/release/gpucxx"
if [[ ! -x "${BIN_PATH}" ]]; then
    echo "error: release binary not found at ${BIN_PATH}" >&2
    exit 1
fi

echo "==> Staging release payload into ${STAGE_DIR}"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"

cp "${BIN_PATH}" "${STAGE_DIR}/gpucxx"
chmod 0755 "${STAGE_DIR}/gpucxx"
cp "${FATBIN}" "${STAGE_DIR}/gpucxx_kernels.fatbin"
cp "${REPO_ROOT}/README.md" "${STAGE_DIR}/README.md"
cp -R "${REPO_ROOT}/docs" "${STAGE_DIR}/docs"
cp -R "${REPO_ROOT}/examples" "${STAGE_DIR}/examples"

echo "==> Verifying staged binary (gpucxx doctor)"
"${STAGE_DIR}/gpucxx" --version
"${STAGE_DIR}/gpucxx" doctor

echo "==> Packing ${TARBALL}"
rm -f "${TARBALL}"
tar -C "${DIST_DIR}" -czf "${TARBALL}" "${ARCHIVE_BASENAME}"

echo "==> Generating ${DIST_DIR}/SHA256SUMS.txt"
(
    cd "${DIST_DIR}"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${ARCHIVE_BASENAME}.tar.gz" > SHA256SUMS.txt
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${ARCHIVE_BASENAME}.tar.gz" > SHA256SUMS.txt
    else
        echo "error: neither sha256sum nor shasum found" >&2
        exit 1
    fi
)

echo "==> Release ready:"
ls -lh "${TARBALL}" "${DIST_DIR}/SHA256SUMS.txt"
cat "${DIST_DIR}/SHA256SUMS.txt"
