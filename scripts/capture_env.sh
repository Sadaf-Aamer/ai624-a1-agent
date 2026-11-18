#!/usr/bin/env bash
# capture_env.sh - save a snapshot of the Pi's hardware/software config for the report.
# Usage: capture_env.sh [label]     e.g. capture_env.sh after-setup
set -u
OUT_DIR="$HOME/a1-agent/logs/env"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
mkdir -p "$OUT_DIR"
LABEL="${1:-snapshot}"
OUT="$OUT_DIR/env_$(date +%Y%m%d_%H%M%S)_${LABEL}.md"

# run <title> <command...>: print a section; never abort if a command is missing
run() { local t="$1"; shift; echo "### $t"; echo '```'; "$@" 2>&1 || echo "(unavailable)"; echo '```'; echo; }

{
  echo "# Environment snapshot: $LABEL"
  echo "Captured: $(date -Iseconds)"; echo
  run "Board"          bash -c 'tr -d "\0" < /proc/device-tree/model; echo'
  run "OS"             bash -c 'grep -E "PRETTY_NAME|VERSION_CODENAME" /etc/os-release'
  run "Kernel"         uname -a
  run "CPU"            bash -c 'lscpu | grep -E "Model name|^CPU\(s\)|max MHz|min MHz|Flags"'
  run "CPU governor"   bash -c 'cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c'
  run "Memory"         free -h
  run "Disk"           df -h /
  run "SD card"        bash -c 'for f in name manfid oemid date; do printf "%s: " $f; cat /sys/block/mmcblk0/device/$f 2>/dev/null || echo n/a; done'
  run "Firmware"       vcgencmd version
  run "Bootloader"     bash -c 'rpi-eeprom-update 2>/dev/null | head -5'
  run "Temperature"    vcgencmd measure_temp
  run "Throttled"      vcgencmd get_throttled
  run "Fan RPM"        bash -c 'cat /sys/class/hwmon/hwmon*/fan1_input 2>/dev/null || echo n/a'
  run "PMIC rails"     bash -c 'vcgencmd pmic_read_adc'
  run "Toolchain"      bash -c 'gcc --version | head -1; cmake --version | head -1; python3 --version; git --version'
  run "llama.cpp"      bash -c "cd '$LLAMA_DIR' 2>/dev/null && git log -1 --format='commit %H (%cd)' || echo 'not installed yet'"
} > "$OUT"
echo "Saved: $OUT"
