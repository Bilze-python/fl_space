(() => {
  "use strict";

  const get = (id) => document.getElementById(`replay-${id}`);
  const content = get("content");
  const status = get("status");
  const siteSelect = get("site");
  const speedSelect = get("speed");
  const seek = get("seek");
  const clock = get("clock");
  const toggle = get("toggle");
  const previous = get("prev");
  const next = get("next");
  const observation = get("observation");
  const metricsPanel = get("metrics");
  const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
  const metrics = [
    { key: "download_bps", label: "下行吞吐", unit: "Mbps", divisor: 1e6, scaleStep: 100 },
    { key: "upload_bps", label: "上行吞吐", unit: "Mbps", divisor: 1e6, scaleStep: 10 },
    { key: "mean_rtt_ms", label: "平均往返时延", unit: "ms", divisor: 1, scaleStep: 50 },
    { key: "packet_loss_percent", label: "丢包率", unit: "%", divisor: 1, scaleStep: 5 },
    { key: "rain_mm", label: "雨量", unit: "mm", divisor: 1, scaleStep: 0.5 },
  ];

  function makeMetricCards(sites) {
    return metrics.map((metric) => {
      const maximum = Math.max(0, ...sites.flatMap((site) =>
        site.samples.map((sample) => (sample[metric.key] ?? 0) / metric.divisor)
      ));
      const upper = Math.max(metric.scaleStep, Math.ceil(maximum / metric.scaleStep) * metric.scaleStep);
      const card = document.createElement("article");
      card.className = "replay-metric";
      const heading = document.createElement("h3");
      heading.textContent = `${metric.label} (${metric.unit})`;
      const value = document.createElement("div");
      value.className = "replay-metric-value";
      value.dataset.metric = metric.key;
      const canvas = document.createElement("canvas");
      canvas.setAttribute("aria-hidden", "true");
      card.append(heading, value, canvas);
      metricsPanel.append(card);
      return { ...metric, upper, value, canvas };
    });
  }

  function drawChart(metric, samples, duration, position, currentIndex, timeLabel) {
    const { canvas } = metric;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;

    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);

    const left = 35;
    const right = width - 10;
    const top = 9;
    const bottom = height - 23;
    const x = (seconds) => left + seconds / duration * (right - left);
    const y = (value) => bottom - value / metric.upper * (bottom - top);

    context.font = "11px monospace";
    context.textAlign = "right";
    context.textBaseline = "middle";
    context.fillStyle = "#aeb8c4";
    context.strokeStyle = "#30383f";
    for (const value of [0, metric.upper / 2, metric.upper]) {
      const row = y(value);
      context.beginPath();
      context.moveTo(left, row);
      context.lineTo(right, row);
      context.stroke();
      context.fillText(number.format(value), left - 6, row);
    }

    context.textAlign = "center";
    context.textBaseline = "top";
    for (let mark = 0; mark <= 4; mark += 1) {
      const seconds = mark * duration / 4;
      const labelX = Math.min(width - 18, x(seconds));
      context.fillText(timeLabel(seconds).slice(0, 5), labelX, bottom + 8);
    }

    context.strokeStyle = "#72b2b0";
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(x(position), top);
    context.lineTo(x(position), bottom);
    context.stroke();
    context.setLineDash([]);

    samples.forEach((sample, index) => {
      const value = sample[metric.key];
      if (value === null) return;
      const selected = index === currentIndex;
      context.fillStyle = selected ? "#a7f5ee" : "#8a9fad";
      context.beginPath();
      context.arc(x(sample.offset_seconds), y(value / metric.divisor), selected ? 3.9 : 2, 0, Math.PI * 2);
      context.fill();
    });
  }

  function initialize({ source, window: replayWindow, sites }) {
    const duration = replayWindow.duration_seconds;
    // UTC setters provide clock arithmetic for the offset-free source timestamps.
    const startingClock = Date.parse(`${replayWindow.start.replace(" ", "T")}Z`);
    const timeLabel = (seconds) => new Date(startingClock + Math.floor(seconds) * 1000).toISOString().slice(11, 19);
    const charts = makeMetricCards(sites);
    let site = sites[0];
    let position = site.samples[0].offset_seconds;
    let currentIndex = -1;
    let frame = null;
    let previousFrame = null;

    for (const entry of sites) {
      const option = document.createElement("option");
      option.value = entry.id;
      option.textContent = entry.name;
      siteSelect.append(option);
    }
    seek.max = String(duration);
    get("window").textContent = `${replayWindow.start.slice(0, 10)} ${timeLabel(0)}–${timeLabel(duration)}（源时间，时区未注明）`;
    get("authors").textContent = `WetLinks · ${source.authors.join(", ")}`;
    get("paper").href = source.paper_url;
    get("source").href = `${source.project_url}/tree/${source.revision}`;
    get("license").href = source.license_url;

    function render() {
      const firstLaterIndex = site.samples.findIndex((sample) => sample.offset_seconds > position);
      currentIndex = firstLaterIndex === -1 ? site.samples.length - 1 : firstLaterIndex - 1;
      const sample = site.samples[currentIndex];
      seek.value = String(Math.floor(position));
      const displayTime = timeLabel(position);
      clock.textContent = displayTime;
      seek.setAttribute("aria-valuetext", displayTime);
      observation.textContent = sample
        ? `${site.name} · ${sample.timestamp.slice(11)} · 第 ${currentIndex + 1} / ${site.samples.length} 条`
        : `${site.name} · 首条记录尚未开始 · 共 ${site.samples.length} 条`;
      previous.disabled = currentIndex < 0 || (currentIndex === 0 && position === sample.offset_seconds);
      next.disabled = currentIndex === site.samples.length - 1;

      for (const chart of charts) {
        const value = sample?.[chart.key];
        chart.value.textContent = value == null ? (sample ? "缺测" : "—") : number.format(value / chart.divisor);
        drawChart(chart, site.samples, duration, position, currentIndex, timeLabel);
      }
    }

    function pause() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      previousFrame = null;
      toggle.textContent = position >= duration ? "重新播放" : "播放";
    }

    function advance(now) {
      if (previousFrame !== null) {
        const elapsed = (now - previousFrame) / 1000;
        position = Math.min(duration, position + elapsed * Number(speedSelect.value));
        render();
      }
      if (position >= duration) {
        pause();
        return;
      }
      previousFrame = now;
      frame = requestAnimationFrame(advance);
    }

    function seekTo(seconds) {
      position = seconds;
      pause();
      render();
    }

    toggle.addEventListener("click", () => {
      if (frame !== null) {
        pause();
        return;
      }
      if (position >= duration) position = 0;
      toggle.textContent = "暂停";
      render();
      frame = requestAnimationFrame(advance);
    });

    siteSelect.addEventListener("change", () => {
      site = sites.find((entry) => entry.id === siteSelect.value);
      get("source-csv").href = site.source_url;
      render();
    });

    seek.addEventListener("input", () => seekTo(Number(seek.value)));
    previous.addEventListener("click", () => {
      const atSample = position === site.samples[currentIndex].offset_seconds;
      seekTo(site.samples[currentIndex - Number(atSample)].offset_seconds);
    });
    next.addEventListener("click", () => seekTo(site.samples[currentIndex + 1].offset_seconds));

    get("source-csv").href = site.source_url;
    content.hidden = false;
    status.hidden = true;
    render();
    new ResizeObserver(render).observe(metricsPanel);
  }

  fetch("/api/link-replay/wetlinks")
    .then((response) => {
      if (!response.ok) throw new Error(`WetLinks request failed (${response.status})`);
      return response.json();
    })
    .then(initialize)
    .catch(() => { status.textContent = "暂时无法读取 WetLinks 数据。请刷新页面重试。"; });
})();
