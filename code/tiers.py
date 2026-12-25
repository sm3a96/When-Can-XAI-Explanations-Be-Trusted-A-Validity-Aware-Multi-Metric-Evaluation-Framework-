"""One actionability rule for both datasets: the same kind of feature gets the same tier.
Tier 1: a flag, port or protocol field, or a fragment count, that a Snort/Suricata rule names directly.
Tier 2: a volume, size, rate, gap between packets, TTL, window or MSS value that a rule option or a threshold can bound.
        Subflow volumes are Tier 2 because they repeat the total volumes of the flow.
Tier 3: spreads (std, variance), whole-flow time (duration, iat_total), idle and active times, ratios, data-packet counts,
        encoded flag statistics, counts of distinct addresses, ports or protocols, and log counts."""
import re
T3 = r"std|variance|^log_|active|idle|duration|iat_total|down_up|act_data|(macs|ips|ports|protocols)_(all|src|dst)_count|(tcp|ip)_flags_(avg|max|min)"
T1 = r"port|^protocol$|flag|fragmented_packets"
def tier(f): return 3 if re.search(T3, f) else 1 if re.search(T1, f) else 2
