"""实测接入链路的独立时间留出检查。该数据不用于星间光链路预算。"""

from __future__ import annotations

import hashlib
import json
import statistics
from typing import Any

from .models import finite


def assess_wetlinks(trace: dict[str, Any], payload_bytes: int) -> dict[str, Any]:
    """对每个站点用前半段上传中位数预测后半段，报告误差并保留缺测数。"""
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("载荷必须是正整数字节数")
    if trace.get("title") != "WetLinks" or trace.get("schema_version") != 1:
        raise ValueError("未知的 WetLinks 数据版本")
    duration = trace["window"]["duration_seconds"]
    finite(duration, "duration_seconds", 0)
    sites = {}
    for site in trace["sites"]:
        first, second = [], []
        rtt, loss = [], []
        previous = -1
        for point in site["samples"]:
            instant = point["offset_seconds"]
            if not previous < instant < duration or instant < 0:
                raise ValueError("实测样本必须按时间严格升序且落在观测期内")
            previous = instant
            rate = point["upload_bps"]
            if rate is not None:
                finite(rate, "upload_bps", 0)
                (first if instant < duration / 2 else second).append(rate)
            if instant >= duration / 2:
                for field, group in (("mean_rtt_ms", rtt), ("packet_loss_percent", loss)):
                    if point[field] is not None:
                        finite(point[field], field, 0)
                        group.append(point[field])
        if not first or not second or site["id"] in sites:
            raise ValueError("站点重复或没有可用于时间留出评估的记录")
        constant = statistics.median(first)
        durations = [payload_bytes * 8 / rate for rate in second if rate > 0]
        sites[site["id"]] = {
            "samples": len(site["samples"]),
            "missing_upload": len(site["samples"]) - len(first) - len(second),
            "fit_n": len(first),
            "test_n": len(second),
            "fit_median_bps": constant,
            "test_median_bps": statistics.median(second),
            "constant_test_mae_bps": statistics.mean(abs(rate - constant) for rate in second),
            "test_zero_rate": len(second) - len(durations),
            "test_median_payload_s_positive_rates": statistics.median(durations)
            if durations
            else None,
            "test_median_rtt_ms": statistics.median(rtt) if rtt else None,
            "test_median_loss_percent": statistics.median(loss) if loss else None,
        }
    if not sites:
        raise ValueError("缺少实测站点")
    return {
        "source": trace["source"],
        "window": trace["window"],
        "trace_sha256": hashlib.sha256(
            json.dumps(trace, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "payload_bytes": payload_bytes,
        "scope": "independent access upload samples; payload time assumes constant measured goodput; no ISL fitting",
        "sites": sites,
    }
