(() => {
  "use strict";

  const get = (id) => document.getElementById(id);
  const svg = get("formation-board");
  const status = get("formation-status");
  const retry = get("formation-retry");
  const exportButton = get("formation-export");
  const importButton = get("formation-import");
  const bridgeExample = get("formation-bridge-example");
  const fileInput = get("formation-file");
  const profileSelect = get("formation-profile");
  const profileFields = get("formation-communication").querySelectorAll("[data-parameter]");
  const profiles = new Map();
  const satelliteSelect = get("formation-satellite");
  const planeSelect = get("formation-satellite-plane");
  const phaseInput = get("formation-satellite-phase");
  const edgeA = get("formation-edge-a");
  const edgeB = get("formation-edge-b");
  const edgeButton = get("formation-edge-toggle");
  const timeSlider = get("formation-time-slider");
  const width = 1000;
  const left = 100;
  const right = 970;
  const top = 110;
  const laneHeight = 114;
  const namespace = "http://www.w3.org/2000/svg";
  const settings = {
    "formation-altitude": "altitude_km",
    "formation-inclination": "inclination_deg",
    "formation-range": "max_link_distance_km",
    "formation-time": "time_s",
  };
  const labels = {
    available: "可用",
    earth_occluded: "地球遮挡",
    out_of_range: "超出距离上限",
    coincident: "端点重合",
    acquiring: "建链中",
    terminal_busy: "终端已占用",
    below_sensitivity: "接收功率不足",
  };
  const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
  const precise = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });
  const satLabel = (id) => "S" + id;
  const planeLabel = (index) => "轨道面 " + (index + 1);
  const edgeKey = (a, b) => Math.min(a, b) + ":" + Math.max(a, b);
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const clone = (value) => JSON.parse(JSON.stringify(value));
  const selectedSat = () => plan.satellites.find((sat) => sat.id === selected);
  const allLayers = ["axes", "edges", "nodes"];
  const layers = Object.fromEntries(allLayers.map((key) => [key, svgElement("g", {}, svg)]));
  const nodeViews = new Map();
  const edgeViews = new Map();
  let plan;
  let example;
  let report;
  let selected;
  let anchor = null;
  let mode = "move";
  let domain = [0, 360];
  let drag = null;
  let timer;
  let request;
  let revision = 0;
  let selectedPlane = 0;
  let view = "2d";
  let globe;
  let globeLoading;
  let periodSeconds = 14400;
  const periodAnalysis = window.SpaceFLFormationPeriod.create({
    getPlan: () => plan, setTime, fetchJSON, onBusyChange: updateExportButton,
  });
  const optimizer = window.SpaceFLFormationOptimizer.create({
    getPlan: () => plan, fetchJSON, downloadJSON,
    loadExample: () => importPlan(null, true),
    applyLinks(links) {
      if (!get("formation-separation").reportValidity()) return false;
      plan.links = clone(links);
      setMode("move");
      commit();
      periodAnalysis.replay();
      get("formation-editor-title").scrollIntoView({ block: "start" });
      return true;
    },
  });

  const joint = window.SpaceFLFormationJoint.create({
    getPlan: () => plan, fetchJSON, downloadJSON,
    loadExample: () => importPlan(null, true),
    applyPlan(next) {
      periodAnalysis.clear();
      replacePlan(next);
      periodAnalysis.replay();
      get("formation-editor-title").scrollIntoView({ block: "start" });
    },
  });

  function updateExportButton() {
    exportButton.disabled = !report || periodAnalysis.busy;
  }

  function svgElement(tag, attributes, parent, content) {
    const element = document.createElementNS(namespace, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (content !== undefined) element.textContent = content;
    if (parent) parent.append(element);
    return element;
  }

  async function fetchJSON(path, options) {
    const response = await fetch(path, options);
    const result = await response.json().catch(() => null);
    if (response.ok) {
      if (!result || typeof result !== "object") throw new Error("服务未返回有效的 JSON 数据。");
      return result;
    }
    const detail = typeof result?.detail === "string" ? result.detail : result?.detail?.message;
    throw new Error(detail || "请求失败（" + response.status + "）");
  }

  function setStatus(text, state = "") {
    status.textContent = text;
    status.dataset.state = state;
    retry.hidden = state !== "error";
  }

  function updateClock() {
    timeSlider.max = Math.max(Math.ceil(periodSeconds), plan.time_s);
    timeSlider.value = plan.time_s;
    get("formation-time-readout").textContent = precise.format(plan.time_s) + " 秒";
  }

  function setTime(seconds) {
    if (!Number.isFinite(seconds) || seconds === plan.time_s) return;
    plan.time_s = clamp(seconds, 0, 14400);
    get("formation-time").value = plan.time_s;
    updateClock();
    scheduleAnalysis();
  }

  function renderGlobe() {
    if (view !== "3d" || !globe) return;
    globe.render({ plan, report, selected, armed: anchor, mode, selectedPlane });
    get("formation-focus").disabled = !report;
    get("formation-overview").disabled = !report;
    if (report?.scene) get("formation-globe-status").hidden = true;
  }

  function renderInstructions() {
    get("formation-instruction").textContent = mode === "link"
      ? "依次选择两颗卫星，添加或移除它们之间的链路。"
      : (view === "3d" ? "沿轨道环拖动卫星可调整初始相位，点选轨道环可查看所属面的参数。"
        : "拖动卫星可调整相位或移入另一轨道面。");
  }

  function highlightPlane(index) {
    selectedPlane = index;
    for (const row of get("formation-planes").children) {
      row.classList.toggle("is-selected", Number(row.dataset.planeIndex) === index);
    }
  }

  async function setView(next) {
    view = next;
    const three = view === "3d";
    get("formation-view-2d").setAttribute("aria-pressed", String(!three));
    get("formation-view-3d").setAttribute("aria-pressed", String(three));
    get("formation-board-panel").hidden = three;
    get("formation-axis-actions").hidden = three;
    get("formation-camera-actions").hidden = !three;
    get("formation-globe-panel").hidden = !three;
    get("formation-view-guide").textContent = three
      ? "同一仿真时刻的地固系快照，可转动和缩放地球。"
      : "横轴为初始轨道相位，纵向分行表示轨道面。";
    renderInstructions();
    if (!three) return;

    const globeStatus = get("formation-globe-status");
    try {
      if (!globe) {
        globeStatus.hidden = false;
        globeStatus.textContent = "正在加载三维地球…";
        globeLoading ??= window.SpaceFLFormation3D.create(get("formation-globe"), {
          onSelectSatellite(id) { if (report) activate(id); },
          onSelectPlane(index) { highlightPlane(index); renderGlobe(); },
          onPhaseChange(id, phase) {
            if (!report || mode !== "move") return;
            selected = id;
            const satellite = selectedSat();
            satellite.phase_deg = phase;
            selectedPlane = satellite.plane;
            revealPhase(phase);
            commit();
          },
        });
        globe = await globeLoading;
      }
      if (view !== "3d") return;
      globe.resize();
      renderGlobe();
    } catch (error) {
      globeLoading = undefined;
      globeStatus.hidden = false;
      globeStatus.textContent = `三维视图加载失败 · ${error.message}。可切回 2D 相位。`;
    }
  }

  function xAt(phase) {
    return left + (phase - domain[0]) / (domain[1] - domain[0]) * (right - left);
  }

  function yAt(plane) {
    return top + laneHeight * plane;
  }

  function fitPhases() {
    const phases = plan.satellites.map((sat) => sat.phase_deg);
    const low = Math.min(...phases);
    const high = Math.max(...phases);
    const padding = clamp((high - low) * 0.16, 0.0001, 16);
    domain = [Math.max(0, low - padding), Math.min(360, high + padding)];
  }

  function revealPhase(phase) {
    if (phase < domain[0] || phase > domain[1]) fitPhases();
  }

  function renderAxes() {
    const height = yAt(plan.planes.length - 1) + 52;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    layers.axes.replaceChildren();
    for (const [index, raan] of plan.planes.entries()) {
      const y = yAt(index);
      svgElement("rect", { class: "formation-lane", x: 8, y: y - 67, width: 977, height: 105 }, layers.axes);
      svgElement("text", { class: "formation-plane-name", x: 18, y: y - 2 }, layers.axes, planeLabel(index));
      svgElement("text", { class: "formation-plane-value", x: 18, y: y + 16 }, layers.axes, "Ω " + number.format(raan) + "°");
      svgElement("line", { class: "formation-lane-grid", x1: left, x2: right, y1: y, y2: y }, layers.axes);
    }
    const tickCount = 6;
    for (let index = 0; index <= tickCount; index++) {
      const tick = domain[0] + index * (domain[1] - domain[0]) / tickCount;
      const x = xAt(tick);
      svgElement("line", { class: "formation-lane-grid", x1: x, x2: x, y1: 39, y2: height - 23 }, layers.axes);
      const anchor = index === tickCount ? "end" : "middle";
      const formatter = domain[1] - domain[0] < 1 ? precise : number;
      svgElement("text", { class: "formation-axis", "text-anchor": anchor, x, y: 27 }, layers.axes, formatter.format(tick) + "°");
    }
  }

  function addNode(sat) {
    const group = svgElement("g", {
      class: "formation-node",
      role: "button",
      tabindex: "0",
      "data-satellite-id": sat.id,
    }, layers.nodes);
    svgElement("circle", { class: "formation-node-hit", r: 22 }, group);
    svgElement("circle", { class: "formation-node-core-ring", r: 18 }, group);
    svgElement("circle", { class: "formation-node-halo", r: 13 }, group);
    svgElement("path", { class: "formation-node-glyph", d: "M-2.5-4h5v8h-5z M-9-3h5v6h-5z M4-3h5v6h-5z M-4-.5h8v1h-8z" }, group);
    svgElement("text", { class: "formation-node-label", y: 31 }, group, satLabel(sat.id));
    const core = svgElement("text", { class: "formation-node-core-value", y: -22 }, group);
    const title = svgElement("title", {}, group);
    const view = { group, core, title };
    nodeViews.set(sat.id, view);
    return view;
  }

  function edgePath(start, end, points) {
    const x1 = Math.min(start.x, end.x);
    const x2 = Math.max(start.x, end.x);
    const y = start.y;
    if (y === end.y) {
      for (const point of points.values()) {
        if (point.y !== y || point.x <= x1 || point.x >= x2) continue;
        // 同轨跨星连线向上绕过核数标签，闭环边不会与相邻链路重合。
        const span = x2 - x1;
        const bend = Math.min(32, span / 4);
        const peak = y - Math.min(60, 48 + span * .015);
        return `M${x1},${y} C${x1 + bend},${peak} ${x1 + bend},${peak} ${(x1 + x2) / 2},${peak} S${x2 - bend},${peak} ${x2},${y}`;
      }
    }
    return `M${start.x},${y} L${end.x},${end.y}`;
  }

  function renderBoard() {
    const graph = report?.graph;
    const cuts = new Set(graph?.articulation_points || []);
    const bridges = new Set((graph?.bridges || []).map(([a, b]) => edgeKey(a, b)));
    const measured = new Map((report?.links || []).map((link) => [edgeKey(link.a, link.b), link]));
    const points = new Map();
    for (const sat of plan.satellites) {
      const current = drag?.moved && drag.id === sat.id ? drag.preview : sat;
      const x = xAt(current.phase_deg);
      const y = yAt(current.plane);
      const visible = current.phase_deg >= domain[0] && current.phase_deg <= domain[1];
      const view = nodeViews.get(sat.id) || addNode(sat);
      const core = graph?.core_numbers[sat.id];
      points.set(sat.id, { x, y, visible });
      view.group.style.display = visible ? "" : "none";
      view.group.setAttribute("transform", "translate(" + x + "," + y + ")");
      view.group.setAttribute("aria-pressed", String(selected === sat.id));
      view.group.classList.toggle("is-selected", selected === sat.id);
      view.group.classList.toggle("is-anchor", anchor === sat.id);
      view.group.classList.toggle("is-cut", cuts.has(sat.id));
      view.group.classList.toggle("is-core", Boolean(graph?.max_core > 0 && core === graph.max_core));
      view.group.classList.toggle("is-dragging", Boolean(drag?.moved && drag.id === sat.id));
      view.core.textContent = core === undefined ? "" : "k=" + core;
      const accessibility = [satLabel(sat.id), planeLabel(current.plane), precise.format(current.phase_deg) + "°"];
      if (core !== undefined) accessibility.push("核数 " + core);
      if (cuts.has(sat.id)) accessibility.push("割点");
      view.title.textContent = accessibility.join(" · ");
      view.group.setAttribute("aria-label", view.title.textContent);
    }
    for (const [id, view] of nodeViews) {
      if (!points.has(id)) {
        view.group.remove();
        nodeViews.delete(id);
      }
    }
    const keys = new Set();
    for (const [a, b] of plan.links) {
      const key = edgeKey(a, b);
      keys.add(key);
      let line = edgeViews.get(key);
      if (!line) {
        line = svgElement("path", { "data-edge": key, fill: "none" }, layers.edges);
        edgeViews.set(key, line);
      }
      const start = points.get(a);
      const end = points.get(b);
      const previewing = drag?.moved && (drag.id === a || drag.id === b);
      const active = !previewing && measured.get(key)?.status === "available";
      line.style.display = start.visible && end.visible ? "" : "none";
      line.setAttribute("class", "formation-edge-stroke" + (active ? (bridges.has(key) ? " bridge" : " available") : ""));
      line.setAttribute("d", edgePath(start, end, points));
    }
    for (const [key, line] of edgeViews) {
      if (!keys.has(key)) {
        line.remove();
        edgeViews.delete(key);
      }
    }
  }

  function setOptions(select, values, value) {
    select.replaceChildren(...values.map(([id, label]) => new Option(label, id)));
    select.value = String(value);
  }

  function refreshEdgeButton() {
    const a = Number(edgeA.value);
    const b = Number(edgeB.value);
    edgeButton.disabled = !a || !b || a === b;
    edgeButton.textContent = plan.links.some(([first, second]) => edgeKey(first, second) === edgeKey(a, b)) ? "移除链路" : "添加链路";
  }

  function syncCommunication() {
    const config = plan.communication;
    const profile = profiles.get(config?.profile);
    if (config && !profile && !Array.from(profileSelect.options).some((option) => option.value === config.profile)) {
      profileSelect.add(new Option(config.profile, config.profile));
    }
    profileSelect.value = config?.profile ?? "geometry";
    get("formation-communication").hidden = !config;
    const source = get("formation-source");
    source.hidden = !profile;
    const note = get("formation-profile-note");
    if (!config) {
      note.textContent = profiles.size ? "按地球遮挡和距离筛选，可切换论文预设加入通信约束。" : "";
      return;
    }
    if (profile) source.href = profile.source_url;
    note.textContent = profile?.description ?? "正在使用导入的通信参数。";
    get("formation-model-assumptions").textContent = config.profile === "astermind"
      ? "速率上限参考 Ring400，默认每星分配两个环内终端，单次数据量由平台设定。自适应模式逐档比较 20、30、40、50、60 GBaud，选择符合误码门限且净速率最高的波形，假设切换波形无需等待。"
      : "默认单次数据量参考论文的输入图像大小。终端数按网格拓扑推算，默认假设固定链路无需建链等待。";
    get("formation-pointing").hidden = config.profile !== "astermind";
    get("formation-symbol-mode").hidden = config.profile !== "astermind";
    for (const field of profileFields) field.value = config[field.dataset.parameter];
    get("formation-example").disabled = !profile?.example_plan;
    get("formation-restore-parameters").disabled = !profile || Array.from(profileFields).every(
      ({ dataset: { parameter } }) => config[parameter] === profile.communication[parameter]
    );
  }

  function changeProfile() {
    const profile = profiles.get(profileSelect.value);
    if (profile) plan.communication = clone(profile.communication);
    else delete plan.communication;
    commit();
  }

  async function loadProfiles() {
    const reload = get("formation-reload-profiles");
    reload.hidden = true;
    try {
      const data = await fetchJSON("/api/formation/profiles");
      for (const profile of data.profiles) profiles.set(profile.id, profile);
      const options = [["geometry", "几何可见性"], ...data.profiles.map(({ id, label }) => [id, label])];
      setOptions(profileSelect, options, plan?.communication?.profile ?? "geometry");
      profileSelect.disabled = false;
      if (plan) syncCommunication();
    } catch {
      reload.hidden = false;
    }
  }

  function syncControls() {
    optimizer.sync();
    joint.sync();
    const sat = selectedSat();
    const satelliteOptions = plan.satellites.map(({ id }) => [id, satLabel(id)]);
    const previousA = Number(edgeA.value);
    const previousB = Number(edgeB.value);
    const fallbackA = plan.satellites[0].id;
    const fallbackB = plan.satellites[1].id;
    setOptions(satelliteSelect, satelliteOptions, selected);
    setOptions(edgeA, satelliteOptions, plan.satellites.some(({ id }) => id === previousA) ? previousA : fallbackA);
    setOptions(edgeB, satelliteOptions, plan.satellites.some(({ id }) => id === previousB) ? previousB : fallbackB);
    setOptions(planeSelect, plan.planes.map((_, index) => [index, planeLabel(index)]), sat.plane);
    phaseInput.value = sat.phase_deg;
    for (const [id, field] of Object.entries(settings)) get(id).value = plan[field];
    syncCommunication();
    updateClock();
    get("formation-add-sat").disabled = plan.satellites.length >= 32;
    get("formation-remove-sat").disabled = plan.satellites.length <= 2;
    get("formation-add-plane").disabled = plan.planes.length >= 6;
    get("formation-planes").replaceChildren(...plan.planes.map((raan, index) => {
      const row = document.createElement("div");
      row.className = "formation-plane-row";
      row.dataset.planeIndex = index;
      const title = document.createElement("strong");
      title.textContent = planeLabel(index);
      const inclination = plan.plane_inclinations_deg?.[index] ?? plan.inclination_deg;
      const raanField = planeField("RAAN（°）", index, raan, 359.999999, (value) => {
        plan.planes[index] = value;
      });
      const inclinationField = planeField("倾角（°）", index, inclination, 180, (value) => {
        plan.plane_inclinations_deg ??= plan.planes.map(() => plan.inclination_deg);
        plan.plane_inclinations_deg[index] = value;
      });
      const remove = document.createElement("button");
      remove.className = "formation-text-button";
      remove.textContent = "移除";
      remove.setAttribute("aria-label", "移除" + planeLabel(index));
      remove.disabled = plan.planes.length <= 1 || plan.satellites.some((node) => node.plane === index);
      remove.addEventListener("click", () => {
        plan.planes.splice(index, 1);
        plan.plane_inclinations_deg?.splice(index, 1);
        for (const node of plan.satellites) if (node.plane > index) node.plane--;
        selectedPlane = selectedSat().plane;
        commit();
      });
      row.append(title, raanField, inclinationField, remove);
      return row;
    }));
    highlightPlane(selectedPlane);
    refreshEdgeButton();
  }

  function planeField(text, index, previous, maximum, update) {
    const label = document.createElement("label");
    label.textContent = text;
    const input = document.createElement("input");
    Object.assign(input, { type: "number", min: 0, max: maximum, step: "any", value: previous, required: true });
    input.setAttribute("aria-label", planeLabel(index) + " " + text);
    input.addEventListener("change", () => changeNumber(input, previous, (value) => {
      update(value);
      selectedPlane = index;
      commit();
    }));
    label.append(input);
    return label;
  }

  function renderCore() {
    const core = report?.graph.core_numbers[selected];
    const cut = report?.graph.articulation_points.includes(selected);
    get("formation-node-core").textContent = "核数 " + (core ?? "—") + (cut ? " · 割点" : "");
  }

  function renderReport() {
    const graph = report?.graph;
    get("metric-links").textContent = (graph?.active_links ?? "—") + " / " + plan.links.length;
    get("metric-components").textContent = graph?.components.length ?? "—";
    get("metric-core").textContent = graph?.max_core ?? "—";
    get("metric-diameter").textContent = graph ? (graph.diameter_hops ?? "不连通") : "—";
    get("formation-cuts").textContent = graph ? (graph.articulation_points.map(satLabel).join("、") || "无") : "—";
    get("formation-bridges").textContent = graph ? (graph.bridges.map(([a, b]) => satLabel(a) + " ↔ " + satLabel(b)).join("、") || "无") : "—";
    get("formation-epoch").textContent = "t = " + precise.format(plan.time_s) + " s";
    const fingerprint = get("formation-fingerprint");
    const hash = report?.reproducibility?.config_sha256;
    fingerprint.hidden = !hash;
    if (hash) {
      fingerprint.title = hash;
      fingerprint.textContent = "配置 SHA-256 · " + hash.slice(0, 12);
    }
    const communication = plan.communication;
    const optical = communication?.profile === "astermind";
    get("formation-symbol-column").hidden = !optical;
    get("formation-rate-column").hidden = !communication;
    get("formation-transfer-column").hidden = !communication;
    const transferNote = get("formation-transfer-note");
    transferNote.hidden = !communication;
    if (communication) {
      transferNote.textContent = `按当前速率估算单条链路发送 ${precise.format(communication.payload_mb)} MB 的单程耗时，含传播和发送时间。`;
    }
    const nextLink = get("formation-next-link");
    const pending = (report?.links ?? []).filter((link) => link.status === "acquiring" &&
      link.ready_at_s > plan.time_s && link.ready_at_s <= 14400);
    nextLink.hidden = !pending.length;
    if (pending.length) {
      const nextTime = Math.min(...pending.map((link) => link.ready_at_s));
      nextLink.textContent = `查看预计建链时刻 · ${precise.format(nextTime)} 秒`;
      nextLink.onclick = () => setTime(nextTime);
    }
    renderCore();
    const measured = new Map((report?.links || []).map((link) => [edgeKey(link.a, link.b), link]));
    const bridges = new Set((graph?.bridges || []).map(([a, b]) => edgeKey(a, b)));
    const table = get("formation-links");
    table.replaceChildren();
    if (!plan.links.length) {
      const cell = table.insertRow().insertCell();
      cell.colSpan = optical ? 8 : (communication ? 7 : 5);
      cell.textContent = "请在编辑链路模式选择两个端点。";
    }
    for (const [a, b] of plan.links) {
      const key = edgeKey(a, b);
      const link = measured.get(key);
      const bridge = bridges.has(key);
      const row = table.insertRow();
      row.dataset.edge = key;
      row.insertCell().textContent = satLabel(a) + " ↔ " + satLabel(b);
      const cell = row.insertCell();
      cell.textContent = link ? (bridge ? "可用 · 桥边" : labels[link.status]) : "待校验";
      cell.className = bridge ? "bridge" : (link?.status === "available" ? "available" : "unavailable");
      row.insertCell().textContent = link ? precise.format(link.distance_km) : "—";
      row.insertCell().textContent = link?.propagation_ms == null ? "—" : precise.format(link.propagation_ms);
      if (optical) {
        const budget = link?.optical_budget;
        const symbol = row.insertCell();
        symbol.textContent = budget?.modulation_order ? String(budget.symbol_rate_gbaud) : "—";
        if (budget) {
          symbol.title = "调制阶数 " + (budget.modulation_order || "无可用调制") +
            " · SNR " + number.format(budget.snr_db) + " dB · BER " + budget.ber.toExponential(2);
        }
      }
      if (communication) {
        row.insertCell().textContent = link?.rate_gbps == null ? "—" : precise.format(link.rate_gbps);
        row.insertCell().textContent = link?.transfer_ms == null ? "—" : precise.format(link.transfer_ms);
      }
      const remove = document.createElement("button");
      remove.className = "formation-text-button";
      remove.textContent = "移除";
      remove.setAttribute("aria-label", "移除链路 " + satLabel(a) + " ↔ " + satLabel(b));
      remove.addEventListener("click", () => toggleLink(a, b));
      row.insertCell().append(remove);
    }
  }

  async function analyzeSnapshot(snapshot, signal) {
    const result = await fetchJSON("/api/formation/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(snapshot),
      signal,
    });
    if (!result.plan?.satellites?.length || !result.scene || !result.graph || !Array.isArray(result.links)) {
      throw new Error("服务返回的编队快照不完整。");
    }
    return result;
  }

  function showSnapshot(result) {
    report = result;
    periodSeconds = result.scene.period_s;
    updateClock();
    renderReport();
    renderBoard();
    renderGlobe();
    updateExportButton();
    setStatus("分析完成 · " + result.graph.active_links + " 条可用链路");
  }

  function scheduleAnalysis() {
    const version = ++revision;
    clearTimeout(timer);
    request?.abort();
    report = undefined;
    periodAnalysis.invalidate();
    updateExportButton();
    if (globe && view === "3d") {
      get("formation-globe-status").textContent = "正在更新当前轨道快照…";
      get("formation-globe-status").hidden = false;
    }
    setStatus("正在计算链路和拓扑…");
    renderReport();
    renderBoard();
    renderGlobe();
    timer = setTimeout(async () => {
      request = new AbortController();
      try {
        const result = await analyzeSnapshot(plan, request.signal);
        if (version !== revision) return;
        showSnapshot(result);
      } catch (error) {
        if (version === revision) {
          setStatus("分析失败 · " + error.message, "error");
          if (globe) get("formation-globe-status").textContent = "快照更新失败，当前画面为上一次结果。";
        }
      }
    }, 170);
  }

  function commit() {
    syncControls();
    renderAxes();
    scheduleAnalysis();
  }

  function changeNumber(input, previous, handler) {
    const value = input.valueAsNumber;
    if (!Number.isFinite(value) || !input.validity.valid) {
      input.reportValidity();
      input.value = previous;
      return;
    }
    if (value !== previous) handler(value);
  }

  function setMode(next) {
    mode = next;
    anchor = null;
    svg.dataset.mode = mode;
    get("mode-move").setAttribute("aria-pressed", String(mode === "move"));
    get("mode-link").setAttribute("aria-pressed", String(mode === "link"));
    renderInstructions();
    renderBoard();
    renderGlobe();
  }

  function toggleLink(a, b) {
    if (a === b) return;
    const index = plan.links.findIndex(([first, second]) => edgeKey(first, second) === edgeKey(a, b));
    const newLink = index === -1;
    if (newLink) plan.links.push([Math.min(a, b), Math.max(a, b)]);
    else plan.links.splice(index, 1);
    anchor = null;
    if (mode === "link") get("formation-instruction").textContent =
      (newLink ? "已添加 " : "已移除 ") + satLabel(a) + " ↔ " + satLabel(b) + "。可继续选择端点。";
    commit();
  }

  function activate(id) {
    selected = id;
    selectedPlane = selectedSat().plane;
    if (mode === "link") {
      if (anchor != null && anchor !== id) {
        toggleLink(anchor, id);
        return;
      }
      anchor = anchor === id ? null : id;
      get("formation-instruction").textContent = anchor == null
        ? "请选择第一个链路端点。"
        : "已选择 " + satLabel(id) + "，请选择另一颗卫星。";
    }
    syncControls();
    renderCore();
    renderBoard();
    renderGlobe();
  }

  function pointerPoint(event) {
    return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  }

  function endDrag(event, cancelled) {
    if (drag?.pointerId !== event.pointerId) return;
    const finished = drag;
    drag = null;
    if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
    if (cancelled || (mode === "link" && finished.moved)) {
      renderBoard();
      return;
    }
    if (finished.moved) {
      selected = finished.id;
      Object.assign(selectedSat(), finished.preview);
      selectedPlane = selectedSat().plane;
      commit();
    } else {
      activate(finished.id);
    }
  }

  svg.addEventListener("pointerdown", (event) => {
    const node = event.target.closest("[data-satellite-id]");
    if (!node || !event.isPrimary || event.button !== 0) return;
    node.focus({ preventScroll: true });
    const id = Number(node.dataset.satelliteId);
    const sat = plan.satellites.find((entry) => entry.id === id);
    const point = pointerPoint(event);
    drag = { id, pointerId: event.pointerId, x: event.clientX, y: event.clientY, offsetX: xAt(sat.phase_deg) - point.x,
      offsetY: yAt(sat.plane) - point.y, preview: clone(sat), moved: false };
    svg.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  svg.addEventListener("pointermove", (event) => {
    if (drag?.pointerId !== event.pointerId) return;
    if (!drag.moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 4) return;
    drag.moved = true;
    if (mode !== "move") return;
    const point = pointerPoint(event);
    const phase = domain[0] + (point.x + drag.offsetX - left) / (right - left) * (domain[1] - domain[0]);
    drag.preview.phase_deg = clamp(Number(phase.toFixed(6)), domain[0], Math.min(359.999999, domain[1]));
    drag.preview.plane = clamp(Math.round((point.y + drag.offsetY - top) / laneHeight), 0, plan.planes.length - 1);
    renderBoard();
  });
  svg.addEventListener("pointerup", (event) => endDrag(event, false));
  svg.addEventListener("pointercancel", (event) => endDrag(event, true));
  svg.addEventListener("lostpointercapture", (event) => endDrag(event, true));
  // 触摸卫星时保留拖动手势，触摸网格空白处仍可滚动视图。
  svg.addEventListener("touchstart", (event) => {
    if (mode === "move" && event.target.closest("[data-satellite-id]")) event.preventDefault();
  }, { passive: false });
  svg.addEventListener("keydown", (event) => {
    const node = event.target.closest("[data-satellite-id]");
    if (!node || ![" ", "Enter"].includes(event.key)) return;
    event.preventDefault();
    activate(Number(node.dataset.satelliteId));
  });

  get("mode-move").addEventListener("click", () => setMode("move"));
  get("mode-link").addEventListener("click", () => setMode("link"));
  get("formation-view-2d").addEventListener("click", () => setView("2d"));
  get("formation-view-3d").addEventListener("click", () => setView("3d"));
  get("formation-focus").addEventListener("click", () => globe.frame(true));
  get("formation-overview").addEventListener("click", () => globe.frame(false));
  get("formation-reload-profiles").addEventListener("click", loadProfiles);
  profileSelect.addEventListener("change", changeProfile);
  get("formation-restore-parameters").addEventListener("click", changeProfile);
  get("formation-example").addEventListener("click", () => {
    const profile = profiles.get(profileSelect.value);
    replacePlan(profile.example_plan);
  });
  for (const input of profileFields) {
    const key = input.dataset.parameter;
    if (key === "symbol_rate_mode") {
      input.addEventListener("change", () => {
        plan.communication[key] = input.value;
        commit();
      });
      continue;
    }
    input.addEventListener("change", () => changeNumber(input, plan.communication[key], (value) => {
      plan.communication[key] = value;
      commit();
    }));
  }
  timeSlider.addEventListener("input", () => setTime(timeSlider.valueAsNumber));
  get("formation-full").addEventListener("click", () => {
    domain = [0, 360];
    renderAxes();
    renderBoard();
  });
  get("formation-fit").addEventListener("click", () => {
    fitPhases();
    renderAxes();
    renderBoard();
  });
  satelliteSelect.addEventListener("change", () => {
    selected = Number(satelliteSelect.value);
    selectedPlane = selectedSat().plane;
    syncControls();
    renderCore();
    renderBoard();
    renderGlobe();
  });
  planeSelect.addEventListener("change", () => {
    selectedSat().plane = Number(planeSelect.value);
    selectedPlane = selectedSat().plane;
    commit();
  });
  phaseInput.required = true;
  phaseInput.addEventListener("change", () => changeNumber(phaseInput, selectedSat().phase_deg, (value) => {
    selectedSat().phase_deg = value;
    revealPhase(value);
    commit();
  }));
  for (const [id, field] of Object.entries(settings)) {
    const input = get(id);
    input.required = true;
    input.addEventListener("change", () => changeNumber(input, plan[field], (value) => {
      if (field === "time_s") {
        setTime(value);
        return;
      }
      plan[field] = value;
      if (field === "inclination_deg") delete plan.plane_inclinations_deg;
      commit();
    }));
  }
  edgeA.addEventListener("change", refreshEdgeButton);
  edgeB.addEventListener("change", refreshEdgeButton);
  edgeButton.addEventListener("click", () => toggleLink(Number(edgeA.value), Number(edgeB.value)));
  get("formation-add-plane").addEventListener("click", () => {
    let raan = (plan.planes[plan.planes.length - 1] + 15) % 360;
    while (plan.planes.includes(raan)) raan = (raan + 15) % 360;
    plan.planes.push(raan);
    plan.plane_inclinations_deg?.push(plan.inclination_deg);
    selectedPlane = plan.planes.length - 1;
    commit();
  });
  get("formation-add-sat").addEventListener("click", () => {
    const initial = selectedSat();
    let id = 1;
    while (plan.satellites.some((sat) => sat.id === id)) id++;
    let phase = (initial.phase_deg + 11) % 360;
    while (plan.satellites.some((sat) => sat.plane === initial.plane && sat.phase_deg === phase)) phase = (phase + 11) % 360;
    plan.satellites.push({ id, plane: initial.plane, phase_deg: phase });
    selected = id;
    revealPhase(phase);
    revealPhase(phase);
    commit();
  });
  get("formation-remove-sat").addEventListener("click", () => {
    plan.satellites = plan.satellites.filter((sat) => sat.id !== selected);
    plan.links = plan.links.filter((edge) => !edge.includes(selected));
    if (anchor === selected) setMode("move");
    selected = plan.satellites[0].id;
    selectedPlane = selectedSat().plane;
    commit();
  });

  function replacePlan(next, validated) {
    plan = clone(next);
    selected = plan.satellites[0].id;
    selectedPlane = selectedSat().plane;
    drag = null;
    report = undefined;
    fitPhases();
    setMode("move");
    syncControls();
    renderAxes();
    if (validated) {
      revision++;
      clearTimeout(timer);
      request?.abort();
      showSnapshot(validated);
    } else {
      scheduleAnalysis();
    }
  }

  function reset() {
    periodAnalysis.clear();
    replacePlan(example);
  }

  async function importPlan(file, useBridgeExample = false) {
    if (!file && !useBridgeExample) return;
    const startRevision = revision;
    importButton.disabled = bridgeExample.disabled = true;
    try {
      if (file?.size > 10 * 1024 * 1024) throw new Error("请选择 10 MB 以内的编队 JSON 文件。");
      const archive = useBridgeExample
        ? await fetchJSON("/assets/formation-bridge.json")
        : JSON.parse(await file.text());
      const validated = await analyzeSnapshot(archive?.plan ?? archive);
      if (revision !== startRevision) throw new Error("当前编队已修改，请重新导入。");
      if (archive.optimization_version && (!validated.plan.communication || !archive.settings)) {
        throw new Error("优化报告缺少通信模型或搜索参数。");
      }
      periodAnalysis.clear();
      replacePlan(validated.plan, validated);
      if (archive.optimization_version) {
        setStatus("已导入原方案。复算状态见动态图拓扑优化区。");
        await optimizer.replay(archive);
        return;
      }
      const savedHash = archive.reproducibility?.config_sha256;
      const hash = validated.reproducibility?.config_sha256;
      if (archive.joint_version) {
        setStatus("已导入联合报告的原编队。完整复算请使用 run joint --input 报告路径 --verify。");
      } else if (useBridgeExample) {
        setStatus("六星对照 · 当前方案移除了 S1–S2。可在整圈轨道分析中对比两组结果。");
      } else if (savedHash && hash && savedHash !== hash) {
        setStatus("已按文件中的方案重新计算，配置指纹与存档不同。", "warning");
      } else {
        setStatus("已导入并重新计算" + (savedHash && hash ? " · 配置指纹一致" : ""));
      }
      const importedRevision = revision;
      if (archive.period || archive.comparison_baseline) {
        await periodAnalysis.replay(archive.period, archive.comparison_baseline);
      }
      return revision === importedRevision;
    } catch (error) {
      const reason = error instanceof SyntaxError ? "请检查 JSON 文件格式。" : error.message;
      setStatus("导入失败 · " + reason, "warning");
    } finally {
      fileInput.value = "";
      importButton.disabled = bridgeExample.disabled = false;
    }
  }

  async function load() {
    setStatus("正在读取示例编队…");
    try {
      example = await fetchJSON("/api/formation/default");
      get("formation-workspace").hidden = false;
      get("formation-reset").disabled = false;
      get("formation-optimizer-jump").disabled = false;
      get("joint-jump").disabled = false;
      importButton.disabled = false;
      reset();
      if (location.hash === "#bridge") await importPlan(null, true);
      if (location.hash === "#optimizer") await optimizer.demo();
      if (location.hash === "#joint") await joint.demo();
    } catch (error) {
      setStatus("示例读取失败 · " + error.message, "error");
    }
  }

  get("formation-reset").addEventListener("click", reset);
  importButton.addEventListener("click", () => fileInput.click());
  bridgeExample.addEventListener("click", () => importPlan(null, true));
  fileInput.addEventListener("change", () => importPlan(fileInput.files[0]));
  retry.addEventListener("click", () => plan ? scheduleAnalysis() : load());
  function downloadJSON(exportData, filename) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(exportData, null, 2) + "\n"], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  exportButton.addEventListener("click", () => {
    if (report) downloadJSON({ ...report, ...periodAnalysis.exportData() }, "spacefl-formation.json");
  });
  loadProfiles();
  load();
})();
