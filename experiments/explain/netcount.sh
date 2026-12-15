#!/usr/bin/env bash
# One line with this node's TCP and network-card counters (see
# experiments/explain/repeat.py, which runs it on every node before and after
# each run and keeps the differences):
#   HOST Tcp.RetransSegs=2301 TcpExt.TCPTimeouts=17 ... eno2.rx_dropped=0 ...
# Tcp.RtoMin is Linux's shortest retransmission timeout in ms (200 by default).
# The counters cover the whole node: on Hype every job has its nodes alone.
tcp="RtoMin ActiveOpens PassiveOpens AttemptFails EstabResets InSegs OutSegs RetransSegs InErrs OutRsts"
ext="TCPTimeouts TCPSynRetrans TCPLossProbes TCPLossProbeRecovery TCPLostRetransmit TCPFastRetrans \
TCPSlowStartRetrans TCPSpuriousRTOs ListenOverflows ListenDrops TCPReqQFullDrop TCPBacklogDrop TCPRcvQDrop \
TCPAbortOnClose TCPAbortOnData TCPAbortOnTimeout TCPAbortOnLinger TCPAbortFailed TCPRetransFail \
TCPDSACKRecv TCPDSACKOldSent TCPOFOQueue TCPZeroWindowDrop PruneCalled TCPRcvCollapsed TCPTimeWaitOverflow"
line=$(hostname -s)
line+=$(awk -v wanted="$tcp $ext" '
    BEGIN { n = split(wanted, w, " "); for (i = 1; i <= n; i++) keep[w[i]] = 1 }
    $1 == prefix { for (i = 2; i <= NF; i++) if (keep[name[i]]) printf " %s.%s=%s", substr($1, 1, length($1) - 1), name[i], $i
                   prefix = ""; next }
    $1 ~ /^(Tcp|TcpExt):$/ { prefix = $1; for (i = 2; i <= NF; i++) name[i] = $i }
' /proc/net/snmp /proc/net/netstat)
for device in /sys/class/net/*; do
    [[ -e $device/device ]] || continue  # physical cards only
    for counter in rx_packets tx_packets rx_dropped rx_missed_errors rx_fifo_errors rx_over_errors rx_errors \
                   tx_dropped tx_errors; do
        [[ -r $device/statistics/$counter ]] && line+=" ${device##*/}.$counter=$(<"$device/statistics/$counter")"
    done
done
echo "$line"
