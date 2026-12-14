(() => {
  "use strict";

  const get = (id) => document.getElementById(id);
  const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
  const seconds = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });
  const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 3 });
  const modelNames = { astermind: "AsterMind", clockwork: "Clockwork" };
  const pairLabel = ({ a, b }) => `S${a} ↔ S${b}`;
  const svgNS = "http://www.w3.org/2000/svg";

  function addRow(table, values) {
    const row = table.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }

  function comparisonNote(before, after) {
    const a = before.plan;
    const b = after.plan;
    const changes = [];
    const orbit = (p) => JSON.stringify([
      p.altitude_km, p.planes, p.plane_inclinations_deg ?? p.planes.map(() => p.inclination_deg),
      [...p.satellites].sort((s, t) => s.id - t.id).map((s) => [s.id, s.plane, s.phase_deg]),
    ]);
    if (orbit(a) !== orbit(b)) changes.push("卫星或轨道参数变化");
    if (a.time_s !== b.time_s) changes.push("分析起点变化");
    if (before.minimum_separation_km !== after.minimum_separation_km) changes.push("近接筛查阈值变化");
    if (a.max_link_distance_km !== b.max_link_distance_km) changes.push("距离上限变化");
    const edges = (plan) => new Set(plan.links.map(([u, v]) => "S" + u + "–S" + v));
    const left = edges(a);
    const right = edges(b);
    for (const [from, to, label] of [[left, right, "移除"], [right, left, "新增"]]) {
      const diff = [...from].filter((key) => !to.has(key));
      if (diff.length) changes.push(label + (diff.length > 3 ? diff.length + " 条候选链路" : diff.join("、")));
    }
    if (a.communication?.profile !== b.communication?.profile) changes.push("通信模型变化");
    else if (a.communication) {
      const labels = {terminals_per_satellite: "每星终端数", rate_cap_gbps: "速率上限",
        acquisition_s: "建链时间", pointing_error_urad: "指向误差", payload_mb: "单次数据量",
        symbol_rate_mode: "符号率模式"};
      for (const [field, title] of Object.entries(labels)) {
        if (a.communication[field] !== b.communication[field]) changes.push(title + "变化");
      }
    }
    if (!changes.length) return "两组实验的输入配置相同。";
    const points = 100 * (after.graph.connected_duration_s / after.duration_s -
      before.graph.connected_duration_s / before.duration_s);
    const delta = Math.abs(points) < 1e-9 ? "连通占比相同" :
      "连通占比" + (points > 0 ? "增加 " : "减少 ") + seconds.format(Math.abs(points)) + " 个百分点";
    return "相较对照方案，当前方案" + changes.join("、") + "，" + delta + "。" +
      (changes.length > 1 ? "多项输入同时变化，无法单独归因。" : "");
  }

  function plotConnectivity(report) {
    const chart = get("formation-period-chart");
    chart.replaceChildren();
    const windows = report.communication_summary?.connectivity_intervals;
    const jump = get("formation-interval");
    get("formation-interval-controls").hidden = !windows;
    jump.replaceChildren(new Option("选择连通或断连区间", ""));
    const segments = windows || report.samples.map((sample, i) => ({
      start_s: report.start_s + i * report.step_s,
      end_s: report.start_s + (i + 1) * report.step_s,
      connected: sample.components === 1,
    }));
    for (const segment of segments) {
      const {start_s: first, end_s: last, connected} = segment;
      const width = 640 * (last - first) / report.duration_s;
      const x = 640 * (first - report.start_s) / report.duration_s;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", x);
      rect.setAttribute("y", 4);
      rect.setAttribute("width", width);
      rect.setAttribute("height", 18);
      rect.setAttribute("class", connected ? "is-connected" : "is-split");
      if (windows) {
        const label = (connected ? "连通" : "断连") + " · " + seconds.format(first) + "–" +
          seconds.format(last) + " 秒";
        jump.add(new Option(label, String((first + last) / 2)));
        const title = document.createElementNS(svgNS, "title");
        title.textContent = label;
        rect.append(title);
        // 窄窗口保留真实宽度，在带状图外另加短标记。
        if (width < 1) {
          const marker = rect.cloneNode(true);
          marker.setAttribute("x", Math.max(0, Math.min(638, x + width / 2 - 1)));
          marker.setAttribute("width", 2);
          marker.setAttribute("y", 0);
          marker.setAttribute("height", 4);
          chart.append(marker);
        }
      }
      chart.append(rect);
    }
  }

  function create({ getPlan, setTime, fetchJSON, onBusyChange }) {
    const start = get("formation-run-period");
    const pin = get("formation-pin-period");
    const threshold = get("formation-separation");
    const status = get("formation-period-status");
    const results = get("formation-period-results");
    let current;
    let baseline;
    let active;
    let evaluatedKey;

    function setActive(request) {
      active = request;
      start.disabled = Boolean(active);
      onBusyChange();
    }

    function inputs() {
      // 对照从同一模拟起点开始。快照时间滑块不会使整圈结果失效。
      const body = JSON.stringify({ ...getPlan(), time_s: 0 });
      const minimum = threshold.valueAsNumber;
      return { body, minimum, key: JSON.stringify([body, minimum]) };
    }

    function render() {
      results.hidden = !current;
      pin.disabled = !current || current === baseline;
      if (!current) return;

      const summary = get("formation-period-summary");
      summary.replaceChildren();
      const reports = baseline ? [["对照方案", baseline], ["当前方案", current]] : [["当前方案", current]];
      const compareNetwork = reports.some(([, report]) => report.communication_summary);
      get("formation-geometric-column").hidden = !compareNetwork;
      get("formation-capacity-column").hidden = !compareNetwork;
      for (const [name, report] of reports) {
        const graph = report.graph;
        const network = report.communication_summary;
        const config = report.plan.communication;
        const model = (modelNames[config?.profile] ?? "几何") +
          (config?.profile === "astermind" ? (config.symbol_rate_mode === "adaptive" ? " 自适应" : " 固定") : "");
        const cols = [`${name} · ${model}`, percent.format(graph.connected_duration_s / report.duration_s)];
        if (compareNetwork) {
          const geometricSeconds = network?.geometric_connected_duration_s ?? graph.connected_duration_s;
          cols.push(percent.format(geometricSeconds / report.duration_s), network ? number.format(network.capacity_gb) : "—");
        }
        addRow(summary, [...cols, graph.min_max_core, graph.max_components, number.format(report.closest_approach.distance_km)]);
      }
      const note = get("formation-period-diff");
      note.hidden = !baseline;
      note.textContent = baseline ? comparisonNote(baseline, current) : "";
      plotConnectivity(current);
      const method = current.communication_summary
        ? "按链路事件计算。上方短标记提示极短区间"
        : `按 ${number.format(current.step_s)} 秒间隔采样估计`;
      get("formation-period-sampling").textContent = `周期 ${number.format(current.duration_s / 60)} 分钟，${method}。绿色为连通，橙色为断连。`;
      const closest = current.closest_approach;
      get("formation-period-closest").textContent = `最近星对 ${pairLabel(closest)}，${number.format(closest.distance_km)} km，位于 t=${number.format(closest.time_s)} s。筛查阈值内 ${current.close_pairs.length} 对。`;
      const links = get("formation-period-links");
      links.replaceChildren();
      const network = current.communication_summary;
      const networkNote = get("formation-period-network");
      networkNote.hidden = !network;
      for (const id of ["formation-visible-column", "formation-acquiring-column", "formation-volume-column"]) {
        get(id).hidden = !network;
      }
      if (network) {
        const seconds = (key) => number.format(current.links.reduce((sum, link) => sum + link[key], 0));
        networkNote.textContent = `本圈发起建链 ${network.acquisition_count} 次。各链路在几何可用期间因建链、终端占用、功率不足而损失的时间分别合计 ${seconds("acquisition_duration_s")}、${seconds("terminal_busy_duration_s")}、${seconds("below_sensitivity_duration_s")} 秒。单向容量按可用速率对时间积分并逐条累加。`;
      }
      for (const link of current.links) {
        const cols = [pairLabel(link)];
        if (network) cols.push(number.format(link.geometry_duration_s), number.format(link.acquisition_duration_s));
        cols.push(number.format(link.available_duration_s), number.format(link.bridge_duration_s));
        if (network) cols.push(number.format(link.capacity_gb));
        addRow(links, cols);
      }
      if (current.links.length === 0) {
        const cell = links.insertRow().insertCell();
        cell.colSpan = network ? 6 : 3;
        cell.textContent = "未配置链路";
      }

      const pairs = get("formation-period-pairs");
      pairs.replaceChildren();
      get("formation-period-near").hidden = current.close_pairs.length === 0;
      for (const pair of current.close_pairs) {
        addRow(pairs, [pairLabel(pair), number.format(pair.distance_km), number.format(pair.time_s)]);
      }
    }

    function invalidate() {
      const key = inputs().key;
      if (!evaluatedKey || evaluatedKey === key) return;
      active?.abort();
      setActive(undefined);
      evaluatedKey = undefined;
      current = undefined;
      status.textContent = "方案或筛查阈值已调整，可重新分析。";
      render();
    }

    function clear() {
      active?.abort();
      setActive(undefined);
      evaluatedKey = undefined;
      current = undefined;
      baseline = undefined;
      threshold.value = threshold.defaultValue;
      status.textContent = "";
      render();
    }

    function calculate(body, minimum, signal) {
      return fetchJSON(`/api/formation/period?minimum_separation_km=${minimum}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body, signal,
      });
    }

    async function run(savedBaseline) {
      if (!threshold.reportValidity()) return;
      const { body, minimum, key } = inputs();
      const request = new AbortController();
      setActive(request);
      evaluatedKey = key;
      current = undefined;
      status.textContent = "正在分析一圈内的星间距离和连通性…";
      render();
      try {
        const payload = await calculate(body, minimum, request.signal);
        if (active !== request) return;
        current = payload;
        if (savedBaseline) {
          status.textContent = "正在重新计算存档中的对照方案…";
          const comparison = await calculate(JSON.stringify(savedBaseline.plan),
            savedBaseline.minimum_separation_km, request.signal);
          if (active !== request) return;
          baseline = comparison;
        }
        status.textContent = "整圈分析完成。";
        render();
      } catch (error) {
        if (active === request) {
          status.textContent = (current ? "对照重新计算失败 · " : "整圈分析失败 · ") + error.message;
          render();
        }
      } finally {
        if (active === request) setActive(undefined);
      }
    }

    function replay(period, savedBaseline) {
      for (const saved of [period, savedBaseline]) {
        if (!saved) continue;
        const minimum = saved.minimum_separation_km;
        if (!Number.isFinite(minimum) || minimum < 0 || minimum > 20000) {
          status.textContent = "存档的近接阈值无效，请重新分析一圈。";
          return;
        }
      }
      if (period) threshold.value = period.minimum_separation_km;
      return run(savedBaseline);
    }

    start.addEventListener("click", () => run());
    get("formation-interval").addEventListener("change", (event) => {
      if (!current || event.target.value === "") return;
      setTime(Number(event.target.value));
      event.target.value = "";
      get("formation-editor-title").scrollIntoView({ block: "start" });
    });
    threshold.addEventListener("change", invalidate);
    pin.addEventListener("click", () => {
      if (!current) return;
      baseline = current;
      status.textContent = "已保存对照方案。修改编队或链路后再分析一圈。";
      render();
    });
    get("formation-goto-closest").addEventListener("click", () => {
      if (!current) return;
      setTime(current.closest_approach.time_s);
      get("formation-editor-title").scrollIntoView({ block: "start" });
    });

    return {
      clear, replay, invalidate,
      get busy() { return Boolean(active); },
      exportData: () => ({ period: current, comparison_baseline: baseline }),
    };
  }

  window.SpaceFLFormationPeriod = { create };
})();
