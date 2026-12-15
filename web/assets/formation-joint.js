(() => {
  "use strict";
  const get = (id) => document.getElementById("joint-" + id);
  const num = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
  const fmt = (value) => num.format(value);
  const signed = (value) => (value > 0 ? "+" : "") + fmt(value) + "°";
  const key = (plan) => JSON.stringify({ ...plan, time_s: 0 });
  const labels = {
    baseline: "原方案", topology_only: "仅改链路", formation_only: "仅改编队",
    joint_network: "联合 · 网络优先", joint_service: "联合 · 交付优先",
  };

  function create({ getPlan, loadExample, applyPlan, fetchJSON, downloadJSON }) {
    const form = get("form");
    const status = get("status");
    let displayed, active, report, previousIds;
    function open() {
      get("title").focus({ preventScroll: true });
      document.getElementById("formation-joint").scrollIntoView({ block: "start" });
    }
    function reset(message) {
      active?.abort();
      active = undefined;
      report = undefined;
      get("results").hidden = get("export").hidden = get("restore").hidden = true;
      get("run").disabled = false;
      status.textContent = message;
    }
    function sync() {
      const plan = getPlan();
      if (displayed === key(plan)) return;
      displayed = key(plan);
      reset(active || report ? "编队已变更，请重新搜索。" : "");
      const ids = plan.satellites.map((s) => s.id).sort((a,b) => a - b);
      form.hidden = !plan.communication || ids.length > 6;
      get("intro").hidden = !form.hidden;
      const planes = [...new Set(plan.satellites.map((s) => s.plane))].sort((a,b) => a - b);
      const nextIds = JSON.stringify([ids, planes]);
      if (previousIds === nextIds) return;
      previousIds = nextIds;
      for (const field of [get("sat"), get("target")]) {
        field.replaceChildren(...ids.map((id) => new Option("S" + id, id)));
        field.selectedIndex = ids.length - 1;
      }
      get("plane").replaceChildren(...planes.map((index) => new Option("P" + (index + 1), index)));
      get("plane").selectedIndex = planes.length - 1;
    }
    function inputs() {
      const plan = getPlan();
      const ids = plan.satellites.map((s) => s.id).sort((a,b) => a - b);
      const target = Number(get("target").value);
      const step = get("step").valueAsNumber;
      return {
        plan,
        settings: {
          source: ids.find((id) => id !== target), target, candidate_scope: "all",
          min_redundancy: get("min").valueAsNumber / 100, objective: "resilience",
          max_links: Math.min(ids.length, ids.length * (ids.length - 1) / 2),
        },
        grid: {
          phase_satellite: Number(get("sat").value), raan_plane: Number(get("plane").value),
          phase_offsets_deg: [-step, 0, step], raan_offsets_deg: [-step, 0, step],
          minimum_separation_km: get("separation").valueAsNumber,
        },
        workload: {
          release_times_s: [5, 1405, 2805, 4205], validation_times_s: [705, 2105, 3505, 4905],
          budget_s: get("deadline").valueAsNumber / 1000, relay_s: 0.001,
          payload_bytes: Math.round(get("size").valueAsNumber * 1e6),
        },
      };
    }
    function selectTrial(trial, cell) {
      for (const item of get("matrix").querySelectorAll("button")) {
        item.setAttribute("aria-pressed", String(cell === item));
      }
      const {best, phase_offset_deg: phase, raan_offset_deg: raan} = trial;
      const {grid} = report;
      get("label").textContent = (cell.classList.contains("winner") ? "推荐 · " : "") +
        "S" + grid.phase_satellite + " " + signed(phase) + " / P" + (grid.raan_plane + 1) + " " + signed(raan);
      const gap = "最近星距 " + fmt(trial.closest_approach.distance_km) + " km。";
      let note;
      if (best) {
        const service = best.service;
        note = "正常送达 " + fmt(service.delivered_bytes / 1e6) + " MB，最差故障送达 " +
          fmt(service.worst_failure_bytes / 1e6) + " MB。" +
          (service.mean_latency_s == null ? "" : "已送达消息平均时延 " + fmt(service.mean_latency_s * 1000) + " ms。") +
          "正常场景逐跳累计发送 " + fmt(service.hop_payload_bytes / 1e6) + " MB，终端占用 " +
          fmt(best.metrics.terminal_fraction * 100) + "%。" + gap;
      } else {
        note = gap + (trial.separation_ok ? trial.search.reason : "未通过最小间距检查。");
      }
      get("detail").textContent = note;
      get("links").textContent = best ? best.links.map(([a,b]) => "S" + a + "–S" + b).join("、") : "";
    }
    function renderPointing(cases, workload) {
      const test = cases.joint_service?.pointing_control;
      get("pointing").hidden = !test;
      if (!test) return;
      const reference = cases.topology_only?.pointing_control?.rows;
      const body = get("pointing-rows");
      const failed = [];
      body.replaceChildren();
      for (const entry of test.rows) {
        const error = entry.pointing_error_urad;
        const control = reference?.find((item) => item.pointing_error_urad === error);
        const row = body.insertRow();
        row.insertCell().textContent = fmt(error) + (error === test.nominal_urad ? " *" : "");
        row.insertCell().textContent = control ? fmt(control.redundant_fraction * 100) + "%" : "—";
        row.insertCell().textContent = fmt(entry.redundant_fraction * 100) + "%";
        for (const field of ["delivered_bytes", "worst_failure_bytes"]) {
          row.insertCell().textContent = (entry.validation[field] / workload.payload_bytes) + "/" +
            entry.validation.offered_bytes / workload.payload_bytes;
        }
        const ok = entry.meets_network_constraint;
        row.insertCell().textContent = ok ? "通过" : "未达标";
        if (!ok) {
          failed.push(fmt(error));
          row.classList.add("miss");
        }
      }
      get("pointing-label").textContent = "光终端指向误差测试 · " + (failed.length ?
        "联合推荐在 " + failed.join("、") + " μrad 下未达标" : "联合推荐在各测试档均达标");
    }
    function render() {
      const {search, cases, trials, workload} = report;
      const winner = cases.joint_service;
      status.textContent = (search.service_exact ? "已穷举给定网格" : "有限搜索，未证明全局最优") +
        " · 评估 " + fmt(search.evaluated) + " 个部署 · 可行 " + search.feasible +
        " 个 · 业务回放 " + search.service_evaluated + " 个" +
        (winner ? "" : "。未找到可行部署，请检查间距或容错约束。");
      const matrix = get("matrix");
      matrix.replaceChildren();
      const axis = (label) => {
        const span = document.createElement("span");
        span.textContent = label;
        matrix.append(span);
      };
      axis("相位 / RAAN");
      report.grid.raan_offsets_deg.forEach((d) => axis(signed(d)));
      for (const [i,trial] of trials.entries()) {
        if (i % 3 === 0) axis(signed(trial.phase_offset_deg));
        const cell = document.createElement("button");
        cell.type = "button";
        const service = trial.best?.service;
        if (service) {
          const fraction = service.worst_failure_bytes / service.offered_bytes;
          cell.textContent = fmt(fraction * 100) + "%";
          cell.style.setProperty("--score", String(0.08 + fraction * 0.44));
        } else {
          cell.textContent = !trial.separation_ok ? "间距不足" : trial.search.exact ? "无解" : "未找到";
        }
        cell.setAttribute("aria-label", "相位" + signed(trial.phase_offset_deg) +
          "，RAAN" + signed(trial.raan_offset_deg) + "，" + cell.textContent);
        if (winner && trial.phase_offset_deg === winner.phase_offset_deg &&
            trial.raan_offset_deg === winner.raan_offset_deg) cell.className = "winner";
        cell.addEventListener("click", () => selectTrial(trial, cell));
        matrix.append(cell);
      }
      (matrix.querySelector(".winner") || matrix.querySelector("button")).click();
      const body = get("comparison");
      body.replaceChildren();
      for (const [name, label] of Object.entries(labels)) {
        const item = cases[name];
        if (!item) continue;
        const row = body.insertRow();
        row.insertCell().textContent = label + (item.feasible ? "" : " *");
        for (const service of [item.service, item.validation]) {
          for (const field of ["delivered_bytes", "worst_failure_bytes"]) {
            row.insertCell().textContent = (service[field] / workload.payload_bytes) + "/" +
              service.offered_bytes / workload.payload_bytes;
          }
        }
      }
      get("note").textContent = (cases.baseline.feasible ? "" : "* 原方案不满足当前约束，仅作参照。") +
        (cases.formation_only ? "" : "保持原链路时，未找到可行编队。") +
        (winner ? " 应用按钮始终使用推荐方案，矩阵仅供查看。" : "");
      renderPointing(cases, workload);
      get("results").hidden = get("export").hidden = false;
      get("apply").hidden = !winner;
      get("apply").disabled = Boolean(winner && key(winner.plan) === displayed);
    }
    async function search() {
      if (active || form.hidden || !form.reportValidity()) return;
      reset("正在计算整圈窗口并重放逐边故障…");
      const request = new AbortController();
      active = request;
      get("run").disabled = true;
      try {
        const result = await fetchJSON("/api/formation/joint", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(inputs()), signal: request.signal,
        });
        if (active !== request) return;
        report = result;
        render();
      } catch (error) {
        if (active === request) reset("计算失败 · " + error.message);
      } finally {
        if (active === request) {
          active = undefined;
          get("run").disabled = false;
        }
      }
    }
    async function demo() {
      get("demo").disabled = true;
      try {
        if (!await loadExample()) return;
        form.reset();
        for (const field of [get("sat"), get("target"), get("plane")]) {
          field.selectedIndex = field.options.length - 1;
        }
        open();
        await search();
      } finally {
        get("demo").disabled = false;
      }
    }
    function apply(restore) {
      if (!report || displayed !== key(getPlan())) return;
      const next = restore ? report.plan : report.cases.joint_service.plan;
      displayed = key(next);
      applyPlan({...next, time_s: getPlan().time_s});
      get("restore").hidden = restore;
      get("apply").disabled = !restore;
    }
    form.addEventListener("submit", (event) => { event.preventDefault(); search(); });
    form.addEventListener("input", () => reset("参数已变更，请重新搜索。"));
    get("jump").addEventListener("click", open);
    get("demo").addEventListener("click", demo);
    get("apply").addEventListener("click", () => apply(false));
    get("restore").addEventListener("click", () => apply(true));
    get("export").addEventListener("click", () => downloadJSON(report, "spacefl-joint.json"));
    return {sync, demo};
  }
  window.SpaceFLFormationJoint = {create};
})();
