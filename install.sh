#!/usr/bin/env bash
# One-line installer for gpucxx (Linux x64) with SHA-256 verification.
# Usage: curl -fsSL https://raw.githubusercontent.com/danusha2345/gpucxx/main/install.sh | bash
set -euo pipefail

REPO="danusha2345/gpucxx"
VERSION="${GPUCXX_VERSION:-latest}"
INSTALL_DIR="${GPUCXX_INSTALL_DIR:-$HOME/.local/bin}"

echo "[gpucxx] Resolving release (${VERSION}) from github.com/${REPO}..."
if [[ "${VERSION}" == "latest" ]]; then
    TAG="$(curl -fsSL -H 'User-Agent: gpucxx-installer' "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
else
    TAG="${VERSION#v}"
    TAG="v${TAG}"
fi

if [[ -z "${TAG}" ]]; then
    echo "error: failed to resolve latest gpucxx release tag" >&2
    exit 1
fi

ASSET="gpucxx-${TAG}-linux-x64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[gpucxx] Downloading ${ASSET}..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED="$(awk -v f="${ASSET}" '$2 == f { print $1; exit }' "${TMP_DIR}/SHA256SUMS.txt")"
if [[ -n "${EXPECTED}" ]]; then
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print $1}')"
    else
        ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print $1}')"
    fi
    if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
        echo "error: SHA-256 mismatch for ${ASSET} (expected ${EXPECTED}, got ${ACTUAL})" >&2
        exit 1
    fi
    echo "[gpucxx] SHA-256 verified: ${ACTUAL}"
fi

tar -C "${TMP_DIR}" -xzf "${TMP_DIR}/${ASSET}"
INNER="${TMP_DIR}/gpucxx-${TAG}-linux-x64"
mkdir -p "${INSTALL_DIR}"
install -m 0755 "${INNER}/gpucxx" "${INSTALL_DIR}/gpucxx"
install -m 0644 "${INNER}/gpucxx_kernels.fatbin" "${INSTALL_DIR}/gpucxx_kernels.fatbin"

echo "[gpucxx] Installed ${TAG} to ${INSTALL_DIR}"
"${INSTALL_DIR}/gpucxx" --version
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) echo "[gpucxx] Add to your shell profile: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
esac
