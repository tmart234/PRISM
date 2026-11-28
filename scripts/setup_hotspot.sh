#!/usr/bin/env bash
# ==============================================================================
#  PRISM VJ — Standalone 2.4 GHz Mobile Wi-Fi Hotspot (Radxa Zero 3W & Pi 5)
# ==============================================================================
#  Creates a dedicated low-latency 2.4 GHz Wi-Fi Access Point so your phone
#  AND all ESP32 WLED controllers (Dig2Go, Dig-Next-2, Dig-Quad, custom)
#  connect directly to the Radxa Zero 3W / Pi 5 anywhere — no venue Wi-Fi needed.
#
#  NOTE: ESP32 WLED boards require 2.4 GHz (band=bg). This script explicitly
#  locks 2.4 GHz WPA2-CCMP and disables Wi-Fi power-save to minimize DDP jitter.
#
#  USAGE:
#    ./scripts/setup_hotspot.sh [SSID] [PASSPHRASE] [WLAN_IFACE]
# ==============================================================================
set -euo pipefail

SSID="${1:-PRISM-VJ}"
PASS="${2:-prismLights2026}"
IFACE="${3:-wlan0}"
GATEWAY_IP="192.168.4.1"
CHANNEL="6"

if [ "${#PASS}" -lt 8 ]; then
  echo "ERROR: WPA2 passphrase must be at least 8 characters."
  exit 1
fi

echo "=== PRISM VJ 2.4 GHz Mobile AP Setup ==="
echo "  SSID:      ${SSID}"
echo "  Interface: ${IFACE}"
echo "  Gateway:   ${GATEWAY_IP}/24"
echo "  Channel:   ${CHANNEL} (2.4 GHz — ESP32 WLED compatible)"
echo ""

if command -v nmcli >/dev/null 2>&1 && systemctl is-active --quiet NetworkManager; then
  echo "--> Configuring Access Point via NetworkManager (recommended for Radxa OS / Armbian / Pi OS Bookworm)..."
  CON_NAME="prism-vj-ap"
  sudo nmcli connection delete "${CON_NAME}" 2>/dev/null || true

  sudo nmcli connection add \
    type wifi \
    ifname "${IFACE}" \
    con-name "${CON_NAME}" \
    autoconnect yes \
    autoconnect-priority 50 \
    ssid "${SSID}"

  sudo nmcli connection modify "${CON_NAME}" \
    802-11-wireless.mode ap \
    802-11-wireless.band bg \
    802-11-wireless.channel "${CHANNEL}" \
    802-11-wireless.powersave 2 \
    wifi-sec.key-mgmt wpa-psk \
    wifi-sec.proto rsn \
    wifi-sec.pairwise ccmp \
    wifi-sec.group ccmp \
    wifi-sec.psk "${PASS}" \
    ipv4.method shared \
    ipv4.addresses "${GATEWAY_IP}/24" \
    ipv6.method ignore

  echo "--> Bringing up AP connection '${CON_NAME}'..."
  sudo nmcli connection up "${CON_NAME}"
else
  echo "--> NetworkManager not active; falling back to hostapd + dnsmasq..."
  sudo apt-get update
  sudo apt-get install -y hostapd dnsmasq

  sudo tee /etc/hostapd/hostapd.conf >/dev/null <<EOF
interface=${IFACE}
driver=nl80211
ssid=${SSID}
hw_mode=g
channel=${CHANNEL}
ieee80211n=1
wmm_enabled=1
auth_algs=1
wpa=2
wpa_passphrase=${PASS}
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
EOF

  sudo tee /etc/dnsmasq.d/prism-vj.conf >/dev/null <<EOF
interface=${IFACE}
bind-interfaces
dhcp-range=192.168.4.20,192.168.4.120,255.255.255.0,24h
address=/prism.vj/${GATEWAY_IP}
EOF

  sudo sed -i 's|^#*DAEMON_CONF=.*|DAEMON_CONF="/etc/hostapd/hostapd.conf"|' /etc/default/hostapd || true
  sudo ip addr flush dev "${IFACE}" || true
  sudo ip addr add "${GATEWAY_IP}/24" dev "${IFACE}"
  sudo ip link set "${IFACE}" up
  sudo systemctl unmask hostapd dnsmasq
  sudo systemctl enable --now hostapd dnsmasq
fi

# Disable Wi-Fi power management so UDP 4048 DDP packets never stall
if command -v iw >/dev/null 2>&1; then
  sudo iw dev "${IFACE}" set power_save off 2>/dev/null || true
fi

echo ""
echo "=== Hotspot Ready ==="
echo "  1. Join Wi-Fi '${SSID}' (password: '${PASS}') on your phone AND configure your Dig2Go / Dig-Next-2 WLED nodes to join it."
echo "  2. Open on your phone: http://${GATEWAY_IP}:8080"
echo "  3. TouchOSC target:    ${GATEWAY_IP} port 8000"
