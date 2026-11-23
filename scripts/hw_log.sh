#!/usr/bin/env bash
# Log time, CPU temp, ARM clock, throttle flags and PMIC rail power every N seconds.
# Usage: hw_log.sh out.csv [interval_s]   (stop with: kill %1  or  pkill -f hw_log.sh)
out="$1"; iv="${2:-2}"
echo "unix_ts,temp_c,arm_hz,throttled,pmic_power_w" > "$out"
while true; do
  t=$(vcgencmd measure_temp | grep -oE '[0-9.]+')
  f=$(vcgencmd measure_clock arm | cut -d= -f2)
  th=$(vcgencmd get_throttled | cut -d= -f2)
  p=$(vcgencmd pmic_read_adc | awk '{split($2,a,"="); v=a[2]; gsub(/[AV]/,"",v); n=$1;
        if ($2 ~ /^current/) {sub(/_A$/,"",n); I[n]=v} else if ($2 ~ /^volt/) {sub(/_V$/,"",n); V[n]=v}}
        END {s=0; for (k in I) if (k in V) s+=I[k]*V[k]; printf "%.3f", s}')
  echo "$(date +%s.%N),$t,$f,$th,$p" >> "$out"
  sleep "$iv"
done
