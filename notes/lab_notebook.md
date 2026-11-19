# Lab notebook - Project A1
- 2026-11-19 01:13 | Phase 1: Pi 5 Rev 1.1, Active Cooler, official case (case fan removed), 64GB microSD, 27W PSU
- 2026-11-19 01:13 | Setup issue: Android hotspot WPA2/WPA3 mixed mode - Pi never joined. Fixed by WPA2-Personal only
- 2026-11-19 01:13 | Setup issue: desktop image flashed by mistake - pwmfan not loaded, udevd ~90% CPU, idle 74.7C. Reflashed Lite: idle 39.5C, load 0.24
- 2026-11-19 01:13 | Phase 2A: SSH key auth (ed25519) + ssh config alias a1pi
- 2026-11-19 01:35 | Thermal check: stress-ng --cpu 4 300s, start 52.1C, plateau 68-71C, peak 70.8C, throttled=0x0
- 2026-11-19 21:21 | Tailscale installed on Pi (1.104.7), tailnet IP 100.114.245.116, key expiry disabled
- 2026-11-19 21:28 | Tailscale on Pi: tailnet IP 100.114.245.116, key expiry disabled
- 2026-11-19 21:38 | Tailscale verified: ssh from laptop via tailnet (SSH_CLIENT 100.110.217.96 -> a1pi 100.114.245.116)# on the Pi
- 2026-11-19 22:33 | Phase 2 complete: venv (Python 3.13, pip 26.3, piwheels), VS Code Remote-SSH over Tailscale
