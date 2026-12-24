"""Single source of truth for the delay-free HTNet inputs."""

FLOW_FEATURES = [
    "packet_size",
    "packet_interval",
    "packet_loss",
    "harq_error_rate",
]

GNB_FEATURES = [
    "queue_size_bytes",
    "active_dl_flows",
    "tx_power_w",
    "active_dl_ues",
    "scheduler_code",
    "cell_throughput_dl_bps",
    "cell_throughput_ul_bps",
]

LINK_FEATURES = [
    "sinr_dl_db",
    "sinr_ul_db",
    "ue_gnb_distance",
    "ue_speed",
]

TARGET = "individual_dl_throughput_bps"

EXCLUDED_DELAY_FIELDS = ["delay", "mac_delay", "rlcDelay", "total_delay"]

SCHEDULER_TO_CODE = {
    "PF": 0.0,
    "MAXCI": 1.0,
    "DRR": 2.0,
    "MAXCI_MB": 3.0,
    "QOS_PF": 4.0,
    "ALLOCATOR_BESTFIT": 5.0,
}

assert len(FLOW_FEATURES) + len(GNB_FEATURES) + len(LINK_FEATURES) == 15

