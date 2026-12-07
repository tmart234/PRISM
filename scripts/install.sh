#!/usr/bin/env bash
# ==============================================================================
#  PRISM VJ — Universal Installer for Radxa Zero 3W & Raspberry Pi 5 (ARM64)
# ==============================================================================
#  Installs PRISM VJ, optional LedFx headless engine, ALSA/PortAudio support,
#  Avahi mDNS (prism-vj.local), and systemd services.
#
#  USAGE:
#    ./scripts/install.sh              # Install PRISM VJ v3 (lean native ELM + AI)
#    ./scripts/install.sh --with-ai    # Also install ONNX Runtime + discogs-effnet models
#    ./scripts/install.sh --with-ledfx # Also install optional LedFx 2.x daemon
# ==============================================================================
set -euo pipefail

if [ "${EUID}" -eq 0 ]; then
  echo "ERROR: Run this script as your normal user (not sudo): ./scripts/install.sh"
  exit 1
fi

INSTALL_LEDFX=false
INSTALL_AI=false
for arg in "$@"; do
  case "$arg" in
    --with-ledfx) INSTALL_LEDFX=true ;;
    --no-ledfx) INSTALL_LEDFX=false ;;
    --with-ai) INSTALL_AI=true ;;
    *) echo "Unknown flag: $arg (supported: --with-ai, --with-ledfx, --no-ledfx)"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BOARD_MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || uname -m)"

echo "=== PRISM VJ v3 (ELM + AI) Installer ==="
echo "Board:       ${BOARD_MODEL}"
echo "Install dir: ${REPO_DIR}"
echo "User:        ${USER}"
echo "LedFx:       ${INSTALL_LEDFX}"
echo "Audio AI:    ${INSTALL_AI}"
echo ""

echo "--> Installing system audio, networking, and build dependencies..."
sudo apt-get update
sudo apt-get install -y \
  python3 python3-venv python3-pip python3-dev \
  build-essential cmake pkg-config \
  portaudio19-dev libasound2-dev libopenblas-dev \
  libsamplerate0-dev libfftw3-dev libjpeg-dev zlib1g-dev \
  avahi-daemon avahi-utils iw wireless-tools
# libatlas-base-dev was removed in Debian Trixie; install if available on Bookworm
sudo apt-get install -y libatlas-base-dev 2>/dev/null || true

echo "--> Creating Python virtual environment at ${REPO_DIR}/.venv..."
python3 -m venv "${REPO_DIR}/.venv"
"${REPO_DIR}/.venv/bin/pip" install --upgrade pip wheel setuptools

echo "--> Installing PRISM VJ v3 (with audio, mDNS, OSC, and media extras)..."
"${REPO_DIR}/.venv/bin/pip" install -e "${REPO_DIR}[all]"

if [ "${INSTALL_AI}" = true ]; then
  echo "--> Installing ONNX Runtime & downloading Essentia discogs-effnet Audio AI models..."
  "${REPO_DIR}/.venv/bin/pip" install -e "${REPO_DIR}[ai]" || {
    echo "WARNING: onnxruntime install failed on this architecture; DSP MIR fallback remains active."
  }
  "${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/setup_audio_ai.py" || true
fi

if [ "${INSTALL_LEDFX}" = true ]; then
  echo "--> Installing LedFx 2.x into the same virtual environment..."
  "${REPO_DIR}/.venv/bin/pip" install ledfx || {
    echo "WARNING: LedFx pip install encountered an issue on this platform."
    echo "         PRISM VJ will still run in Native DDP mode; you can retry LedFx manually."
  }
fi

if [ ! -f "${REPO_DIR}/config/rig.yaml" ]; then
  echo "--> Initializing config/rig.yaml from config/rig.example.yaml..."
  cp "${REPO_DIR}/config/rig.example.yaml" "${REPO_DIR}/config/rig.yaml"
fi

echo "--> Enabling avahi-daemon for .local mDNS discovery..."
sudo systemctl enable --now avahi-daemon

echo "--> Installing systemd service(s)..."
install_unit() {
  local src="$1"
  local name="$2"
  local tmp
  tmp="$(mktemp)"
  sed \
    -e "s|__USER__|${USER}|g" \
    -e "s|__HOME__|${HOME}|g" \
    -e "s|__INSTALL_DIR__|${REPO_DIR}|g" \
    "${src}" > "${tmp}"
  sudo cp "${tmp}" "/etc/systemd/system/${name}"
  rm -f "${tmp}"
}

install_unit "${REPO_DIR}/systemd/prism-vj.service" "prism-vj.service"
if [ "${INSTALL_LEDFX}" = true ] && [ -x "${REPO_DIR}/.venv/bin/ledfx" ]; then
  install_unit "${REPO_DIR}/systemd/ledfx.service" "ledfx.service"
  sudo systemctl daemon-reload
  sudo systemctl enable --now ledfx.service
else
  sudo systemctl daemon-reload
fi

sudo systemctl enable --now prism-vj.service

echo ""
echo "=== PRISM VJ Installation Complete ==="
echo "  Phone Console:  http://$(hostname).local:8080"
echo "  LedFx Web UI:   http://$(hostname).local:8888"
echo "  TouchOSC Port:  UDP 8000"
echo ""
echo "Next steps:"
echo "  1. (Optional) Create standalone 2.4GHz mobile Wi-Fi AP for ESP32 WLED + phone:"
echo "       ./scripts/setup_hotspot.sh"
echo "  2. Auto-discover & optimize your Dig2Go / Dig-Next-2 WLED nodes:"
echo "       ${REPO_DIR}/.venv/bin/python ${REPO_DIR}/scripts/wled_provision.py --sync-ledfx"
echo "  3. Check logs: journalctl -u prism-vj -f"
