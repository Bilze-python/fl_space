(() => {
  "use strict";

  const get = (name) => document.getElementById("formation-optimizer-" + name);
  const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
  const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 3 });
  const fmt = (value) => number.format(value);
  const pct = (value) => percent.format(value);
  const edge = ([a, b]) => "S" + Math.min(a, b) + "–S" + Math.max(a, b);
  const linkKey = (links) => links.map(edge).sort().join(",");
  // 整圈从零时刻开始。仅移动快照时间不改变搜索输入。
  const planKey = (plan) => JSON.stringify({ ...plan, time_s: 0 });

  function openPanel() {
    get("title").focus({ preventScroll: true });
    document.getElementById("formation-optimizer").scrollIntoView({ block: "start" });
  }

  function edgeChanges(original, candidate) {
    const before = new Set(original.map(edge));
    const after = new Set(candidate.map(edge));
    const changes = [];
    for (const [from, to, action] of [[after, before, "新增"], [before, after, "移除"]]) {
      const links = Array.from(from).filter((name) => !to.has(name));
      if (links.length) changes.push(action + " " + links.slice(0, 5).join("、") +
        (links.length > 5 ? " 等 " + links.length + " 条" : ""));
    }
    return changes.join("，") || "链路未变";
  }

  // 共用顶点位置，便于比较两张图。路径和环按相邻次序绘制，避免交叉。
  function circularOrder(ids, links) {
    const adjacent = new Map(ids.map((id) => [id, []]));
    for (const [a, b] of links) {
      adjacent.get(a).push(b);
      adjacent.get(b).push(a);
    }
    if (ids.some((id) => adjacent.get(id).length > 2)) return ids;
    let node = ids.find((id) => adjacent.get(id).length === 1) ?? ids[0];
    const seen = new Set();
    while (node !== undefined) {
      seen.add(node);
      node = adjacent.get(node).find((id) => !seen.has(id));
    }
    return seen.size === ids.length ? [...seen] : ids;
  }

  function renderPreview(ids, original, candidate, label) {
    get("preview").hidden = !candidate;
    if (!candidate) return;
    const positions = new Map();
    circularOrder(ids, candidate).forEach((id, index) => {
      const angle = 2 * Math.PI * index / ids.length;
      positions.set(id, [96 + 76 * Math.sin(angle), 96 - 76 * Math.cos(angle)]);
    });
    const radius = Math.min(14, 200 / ids.length);
    function draw(svg, links, other, changed, name) {
      const shared = new Set(other.map(edge));
      svg.replaceChildren();
      svg.setAttribute("aria-label", name + "部署链路 " + links.map(edge).join("、"));
      function add(tag, attrs) {
        const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
        svg.appendChild(node);
        return node;
      }
      for (const [a, b] of links) {
        const [x1, y1] = positions.get(a);
        const [x2, y2] = positions.get(b);
        const key = edge([a, b]);
        add("line", { x1, y1, x2, y2, class: shared.has(key) ? "" : changed });
      }
      for (const [id, [x, y]] of positions) {
        const circle = add("circle", { cx: x, cy: y, r: radius });
        const title = document.createElementNS(svg.namespaceURI, "title");
        title.textContent = "S" + id;
        circle.appendChild(title);
        const text = id < 10 ? "S" + id : String(id);
        if (radius >= 10 && text.length <= 3) add("text", { x, y }).textContent = text;
      }
    }
    get("caption").textContent = label;
    draw(get("before"), original, candidate, "removed", "原方案");
    draw(get("after"), candidate, original, "added", label);
  }

  function renderTimeline(baseline, candidate, label, duration) {
    const states = { disconnected: "断联", bridges: "连通有桥", protected: "单链路容错" };
    const tracks = get("tracks");
    tracks.replaceChildren();
    for (const [item, name] of [[baseline, "原方案"], [candidate, label]]) {
      if (!item?.redundancy_intervals?.length) continue;
      const summary = document.createElement("p");
      summary.textContent = name;
      const track = document.createElement("div");
      track.className = "formation-optimizer-track";
      const totals = { disconnected: 0, bridges: 0, protected: 0 };
      // 最短区段最后画，窄窗口的标记不会被相邻区段覆盖。
      const windows = [...item.redundancy_intervals].sort((a, b) => (b.end_s - b.start_s) - (a.end_s - a.start_s));
      for (const {start_s: start, end_s: end, state} of windows) {
        totals[state] += end - start;
        const span = document.createElement("span");
        span.className = state;
        span.style.left = "min(" + (start / duration * 100) + "%, 100% - 1px)";
        span.style.width = (end - start) / duration * 100 + "%";
        span.title = states[state] + " · " + fmt(start) + "–" + fmt(end) + " 秒";
        track.appendChild(span);
      }
      for (const [state, seconds] of Object.entries(totals)) {
        const text = document.createElement("span");
        text.className = state;
        text.textContent = states[state] + " " + (seconds > 0 && seconds < 0.001 ? "<0.001" : fmt(seconds)) + " 秒";
        summary.appendChild(text);
      }
      tracks.append(summary, track);
    }
    get("timeline").hidden = !tracks.childElementCount;
  }

  function compare(baseline, candidate, duration) {
    const body = get("comparison");
    body.replaceChildren();
    const rows = [
      ["部署边数", (item) => item.links.length, fmt, 0],
      ["全网连通占比", (item) => item.metrics.connected_fraction, pct, 1],
      ["N−1 保障占比", (item) => item.metrics.redundant_fraction, pct, 1],
      ["N−1 保障时长（秒）", (item) => duration * item.metrics.redundant_fraction, fmt, 1],
      ["单星容错占比", (item) => item.metrics.node_redundant_fraction, pct, 1],
      ["平均吞吐上界（Gb/s）", (item) => item.metrics.throughput_gbps, fmt, 1],
      ["终端占用比例", (item) => item.metrics.terminal_fraction, pct, -1],
      ["桥边累计时长（秒）", (item) => item.metrics.bridge_seconds, fmt, -1],
      ["最差故障连通占比", (item) => item.metrics.worst_failure_fraction, pct, 1],
    ];
    for (const [label, value, format, direction] of rows) {
      const row = body.insertRow();
      row.insertCell().textContent = label;
      const before = value(baseline);
      row.insertCell().textContent = before == null ? "不适用" : format(before);
      const next = row.insertCell();
      const change = row.insertCell();
      if (!candidate || before == null) {
        next.textContent = candidate ? "不适用" : "—";
        change.textContent = "—";
        continue;
      }
      const after = value(candidate);
      next.textContent = format(after);
      const delta = (after - before) * (format === pct ? 100 : 1);
      if (Math.abs(delta) < 1e-9) {
        change.textContent = "持平";
      } else {
        change.textContent = (delta > 0 ? "+" : "−") +
          (Math.abs(delta) < 0.001 ? "<0.001" : fmt(Math.abs(delta))) + (format === pct ? " 个百分点" : "");
        if (direction) change.className = delta * direction > 0 ? "available" : "bridge";
      }
    }
  }

  function create({getPlan, fetchJSON, applyLinks, loadExample, downloadJSON}) {
    const form = get("form");
    const run = document.getElementById("formation-optimize");
    const status = get("status");
    const source = get("source");
    const target = get("target");
    const budget = get("budget");
    const scope = get("scope");
    const chooser = get("candidate");
    const restore = get("restore");
    const apply = get("apply");
    let displayedKey;
    let satelliteIds = [];
    let active;
    let report;
    let restoreLinks;

    function setStatus(text, state = "") {
      status.textContent = text;
      status.dataset.state = state;
    }

    function setRequest(request) {
      active = request;
      run.disabled = Boolean(request) || !getPlan().communication;
      run.textContent = request ? "正在搜索…" : "搜索拓扑";
      get("cancel").hidden = !request;
      restore.disabled = Boolean(request);
      form.setAttribute("aria-busy", String(Boolean(request)));
    }

    function invalidate(message) {
      active?.abort();
      setRequest(undefined);
      report = undefined;
      get("results").hidden = get("export").hidden = true;
      setStatus(message);
    }

    function updateHint() {
      target.setCustomValidity(source.value === target.value ? "源星与宿星不能相同" : "");
      const count = satelliteIds.length;
      const pool = scope.value === "all"
        ? "允许从全部星对新增链路" : "只从当前 " + getPlan().links.length + " 条链路中筛选";
      get("hint").textContent = pool + "。至少需 " + (count - 1) + " 条边才可能全网连通。" +
        "容错占比按可承受任一单链路故障的时长除以整圈时长计算，含初始建链时间。";
    }

    function sync() {
      const plan = getPlan();
      const key = planKey(plan);
      if (displayedKey === key) return;
      displayedKey = key;
      restoreLinks = undefined;
      restore.hidden = true;
      invalidate(plan.communication && (active || report) ? "编队已修改，请重新搜索。" : "");
      get("intro").hidden = Boolean(plan.communication);
      form.hidden = run.hidden = !plan.communication;
      if (!plan.communication) return;
      const ids = plan.satellites.map(({id}) => id).sort((a, b) => a - b);
      if (ids.join(",") !== satelliteIds.join(",")) {
        satelliteIds = ids;
        for (const field of [source, target]) {
          field.replaceChildren(...ids.map((id) => new Option("S" + id, String(id))));
        }
        target.selectedIndex = ids.length - 1;
        budget.max = Math.min(64, ids.length * (ids.length - 1) / 2);
        budget.value = Math.min(ids.length, Number(budget.max));
      }
      updateHint();
    }

    function renderFaults(showOriginal) {
      const item = showOriginal ? report.baseline : report.pareto[chooser.selectedIndex];
      get("fault-original").setAttribute("aria-pressed", String(showOriginal));
      get("fault-candidate").setAttribute("aria-pressed", String(!showOriginal));
      const list = get("failures");
      list.replaceChildren();
      const sorted = [...item.failures].sort((a, b) =>
        a.connected_fraction - b.connected_fraction || a.throughput_gbps - b.throughput_gbps);
      for (const failure of sorted) {
        const row = list.insertRow();
        row.insertCell().textContent = edge([failure.a, failure.b]);
        row.insertCell().textContent = fmt(failure.bridge_duration_s);
        const fraction = row.insertCell();
        fraction.textContent = pct(failure.connected_fraction);
        fraction.className = failure.connected_fraction < item.metrics.connected_fraction ? "bridge" : "";
        row.insertCell().textContent = fmt(failure.throughput_gbps);
      }
      if (!sorted.length) {
        const cell = list.insertRow().insertCell();
        cell.colSpan = 4;
        cell.textContent = "原方案没有可移除的链路。";
      }
    }

    function renderChoice() {
      const item = report.pareto[chooser.selectedIndex];
      const label = chooser.selectedIndex === 0 ? "推荐方案" : "候选 " + (chooser.selectedIndex + 1);
      const deployed = linkKey(getPlan().links);
      const isCurrent = item && linkKey(item.links) === deployed;
      const appliedIndex = report.pareto.findIndex((p) => linkKey(p.links) === deployed);
      const currentName = deployed === linkKey(report.baseline.links) ? "原方案" :
        (appliedIndex === 0 ? "推荐方案" : "候选 " + (appliedIndex + 1));
      get("choice").hidden = get("fault-candidate").hidden = !item;
      get("selected").textContent = item ? label : "无候选";
      get("fault-candidate").textContent = label;
      apply.disabled = Boolean(isCurrent);
      apply.textContent = isCurrent ? "已在编队中" : "应用方案并重算";
      get("changes").textContent = item
        ? "编队视图显示" + currentName + "。相较原方案，" + label + " " + edgeChanges(report.baseline.links, item.links) + "。"
        : report.search.reason;
      compare(report.baseline, item, report.duration_s);
      renderPreview(satelliteIds, report.baseline.links, item?.links, label);
      renderTimeline(report.baseline, item, label, report.duration_s);
      renderFaults(!item);
    }

    function display(result) {
      const {search, settings, pareto, recommendation, baseline, duration_s: duration} = result;
      if (!search || !settings || !baseline?.metrics || !Array.isArray(pareto) ||
        Boolean(recommendation) !== Boolean(pareto.length) || !(duration > 0)) {
        throw new Error("服务返回的优化报告不完整。");
      }
      report = result;
      restoreLinks = undefined;
      restore.hidden = true;
      const outcome = search.exact
        ? (recommendation ? "精确搜索 · 已验证约束范围内最优" : "约束下无解")
        : "启发式搜索 · 未证明全局最优";
      setStatus(outcome + "。可选边 " + search.candidate_count + " 条，已评估 " + fmt(search.evaluated) +
        " 个组合。Pareto 方案 " + fmt(search.pareto_count) + " 个，展示 " + pareto.length + " 个。" +
        (recommendation ? "" : "冷启动下的连通上限为 " + pct(search.cold_start_ceiling) + "。"),
        recommendation && search.exact ? "success" : "warning");
      chooser.replaceChildren(...pareto.map(({links, metrics}, i) => new Option(
        (i === 0 ? "推荐方案" : "候选 " + (i + 1)) + " · " + links.length + " 边 · 容错 " +
        pct(metrics.redundant_fraction) + " · " + fmt(metrics.throughput_gbps) + " Gb/s · 占用 " +
        pct(metrics.terminal_fraction), String(i)
      )));
      get("pair").textContent = "S" + settings.source + " → S" + settings.target +
        " · 整圈对照（" + fmt(duration) + " 秒）";
      renderChoice();
      get("export").hidden = get("results").hidden = false;
    }

    async function search(archive = null) {
      if (!getPlan().communication || (!archive && (active || !form.reportValidity()))) return;
      if (archive) openPanel();
      invalidate("正在按建链窗口评估拓扑与单链路故障…");
      const request = new AbortController();
      setRequest(request);
      const settings = archive ? archive.settings : {
        source: Number(source.value), target: Number(target.value), max_links: budget.valueAsNumber,
        candidate_scope: scope.value, min_redundancy: get("redundancy").valueAsNumber / 100,
        objective: get("objective").value,
      };
      try {
        const result = await fetchJSON("/api/formation/optimize", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ plan: getPlan(), settings }), signal: request.signal,
        });
        if (active !== request) return;
        display(result);
        if (archive) {
          // 使用后端验证过的参数，不把导入的静态结果当作本次搜索输出。
          const config = result.settings;
          source.value = config.source;
          target.value = config.target;
          scope.value = config.candidate_scope;
          budget.value = config.max_links;
          get("redundancy").value = Number((config.min_redundancy * 100).toPrecision(15));
          get("objective").value = config.objective;
          updateHint();
          const hash = archive.reproducibility?.config_sha256;
          if (hash === result.reproducibility?.config_sha256 && hash) {
            status.textContent += " 优化配置指纹一致。";
          } else {
            setStatus(status.textContent + (hash ? " 优化配置指纹与存档不同。" : " 存档缺少优化配置指纹。"), "warning");
          }
        }
      } catch (error) {
        if (active === request) {
          report = undefined;
          setStatus("优化失败 · " + error.message, "error");
        }
      } finally {
        if (active === request) setRequest(undefined);
      }
    }

    function deploy(links) {
      const previous = getPlan();
      if (displayedKey !== planKey(previous) || active) return;
      // 应用搜索结果只替换链路。保留同一份报告，普通手动编辑仍由 sync 失效。
      const previousKey = displayedKey;
      displayedKey = planKey({ ...previous, links });
      if (!applyLinks(links)) {
        displayedKey = previousKey;
        return;
      }
      restore.hidden = !restoreLinks || linkKey(links) === linkKey(restoreLinks);
      if (report) renderChoice();
      else setStatus("已恢复原方案，可重新搜索。");
    }

    async function demo() {
      get("example").disabled = true;
      try {
        if (!await loadExample()) return;
        scope.value = "all";
        get("objective").value = "resilience";
        get("redundancy").value = "0";
        budget.value = satelliteIds.length;
        source.selectedIndex = 0;
        target.selectedIndex = satelliteIds.length - 1;
        updateHint();
        openPanel();
        await search();
      } finally {
        get("example").disabled = false;
      }
    }

    form.addEventListener("submit", (event) => { event.preventDefault(); search(); });
    form.addEventListener("input", () => {
      updateHint();
      invalidate("参数已修改，请重新搜索。");
    });
    get("jump").addEventListener("click", openPanel);
    get("model").addEventListener("click", () => document.getElementById("formation-profile").focus());
    get("example").addEventListener("click", demo);
    get("cancel").addEventListener("click", () => invalidate("已停止等待，服务端可能仍在计算。"));
    get("export").addEventListener("click", () => downloadJSON(report, "spacefl-optimization.json"));
    get("fault-original").addEventListener("click", () => renderFaults(true));
    get("fault-candidate").addEventListener("click", () => renderFaults(false));
    chooser.addEventListener("change", renderChoice);
    apply.addEventListener("click", () => {
      restoreLinks = report.baseline.links;
      deploy(report.pareto[chooser.selectedIndex].links);
    });
    restore.addEventListener("click", () => deploy(restoreLinks));
    return { sync, demo, replay: search };
  }

  window.SpaceFLFormationOptimizer = { create };
})();
