(() => {
  "use strict";

  const ellipsoidTiles = "/cesium/Assets/Textures/NaturalEarthII";
  const planeColors = ["#8fc6ee", "#d3acec", "#6bc6c1", "#ebbd7c", "#efa3b0", "#b6bbf5"];
  const turn = Math.PI * 2;
  const ringSegments = 180;
  const wrapDegrees = (angle) => ((angle % 360) + 360) % 360;
  const linkKey = (a, b) => Math.min(a, b) + ":" + Math.max(a, b);
  let loadingCesium;

  function loadCesium() {
    if (window.Cesium) return Promise.resolve(window.Cesium);
    if (!loadingCesium) {
      window.CESIUM_BASE_URL = "/cesium/";
      if (!document.querySelector('link[href="/cesium/Widgets/widgets.css"]')) {
        const styles = document.createElement("link");
        styles.rel = "stylesheet";
        styles.href = "/cesium/Widgets/widgets.css";
        document.head.append(styles);
      }
      loadingCesium = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "/cesium/Cesium.js";
        script.onload = () => resolve(window.Cesium);
        script.onerror = () => {
          script.remove();
          reject(new Error("三维资源加载失败，请检查本地 Cesium 文件。"));
        };
        document.head.append(script);
      }).catch((error) => {
        loadingCesium = undefined;
        throw error;
      });
    }
    return loadingCesium;
  }

  async function create(container, { onSelectSatellite, onPhaseChange, onSelectPlane }) {
    const C = await loadCesium();
    let viewer;
    try {
      viewer = new C.Viewer(container, {
        animation: false,
        timeline: false,
        baseLayerPicker: false,
        baseLayer: false,
        geocoder: false,
        homeButton: false,
        sceneModePicker: false,
        navigationHelpButton: false,
        fullscreenButton: false,
        infoBox: false,
        selectionIndicator: false,
        skyBox: false,
        scene3DOnly: true,
        requestRenderMode: true,
        maximumRenderTimeChange: Infinity,
      });
    } catch (error) {
      container.replaceChildren();
      throw new Error("三维视图无法初始化。请在支持 WebGL 2 的浏览器中打开。", { cause: error });
    }

    const scene = viewer.scene;
    const canvas = scene.canvas;
    const camera = viewer.camera;
    const controller = scene.screenSpaceCameraController;
    const ellipsoid = scene.globe.ellipsoid;
    const color = C.Color.fromCssColorString;
    const available = color("#6bd5b8");
    const bridge = color("#efb46c");
    const inactive = color("#aab5c3").withAlpha(.66);
    const dashed = new C.PolylineDashMaterialProperty({ color: inactive, dashLength: 13 });
    const dark = color("#0a1623");
    const white = color("#edf4ff");
    const pointById = new Map();
    const planeByIndex = new Map();
    const edges = [];
    let snapshot;
    let state;
    let gesture;
    let initialView = true;
    let trackCluster = false;

    scene.backgroundColor = color("#07101a");
    scene.globe.baseColor = color("#235475");
    scene.globe.depthTestAgainstTerrain = true;
    scene.globe.showWaterEffect = false;
    scene.globe.enableLighting = false;
    scene.fog.enabled = false;
    controller.minimumZoomDistance = 160_000;
    controller.maximumZoomDistance = 60_000_000;
    canvas.setAttribute("aria-label", "三维星座轨道与星间链路");
    viewer.screenSpaceEventHandler.removeInputAction(C.ScreenSpaceEventType.LEFT_CLICK);
    viewer.screenSpaceEventHandler.removeInputAction(C.ScreenSpaceEventType.LEFT_DOUBLE_CLICK);

    C.TileMapServiceImageryProvider.fromUrl(ellipsoidTiles, {
      fileExtension: "jpg",
      maximumLevel: 2,
      credit: "Natural Earth II",
    }).then((provider) => {
      viewer.imageryLayers.addImageryProvider(provider);
      scene.requestRender();
    }).catch(() => {
      // 本地底图读取失败时仍保留椭球和轨道编辑。
    });

    function ringPoint(plane, angle) {
      const x = plane.radius_m * Math.cos(angle);
      const y = plane.radius_m * Math.sin(angle);
      return new C.Cartesian3(
        x * plane.x_axis_ecef[0] + y * plane.y_axis_ecef[0],
        x * plane.x_axis_ecef[1] + y * plane.y_axis_ecef[1],
        x * plane.x_axis_ecef[2] + y * plane.y_axis_ecef[2],
      );
    }

    function frameConstellation(focus) {
      if (!pointById.size) return;
      const points = Array.from(pointById.values(), (point) => point.position);
      const cluster = C.BoundingSphere.fromPoints(points);
      const normal = C.Cartesian3.normalize(C.Cartesian3.magnitude(cluster.center) < 1 ?
        points[0] : cluster.center, new C.Cartesian3());
      const forward = C.Cartesian3.negate(normal, new C.Cartesian3());
      const north = Math.abs(normal.z) < .96 ? C.Cartesian3.UNIT_Z : C.Cartesian3.UNIT_Y;
      const side = C.Cartesian3.cross(forward, north, new C.Cartesian3());
      const up = C.Cartesian3.normalize(C.Cartesian3.cross(side, forward, side), side);
      const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
      const narrowHalfFov = Math.atan(Math.tan(camera.frustum.fov / 2) /
        Math.max(aspect, 1 / aspect));
      const orbitRadius = Math.max(...snapshot.scene.planes.map((plane) => plane.radius_m));
      const overviewDistance = 1.1 * orbitRadius / Math.sin(narrowHalfFov);
      // 千米级编队在全球视角内会重合，从卫星平面上方按实际包围球半径取景。
      const focusDistance = orbitRadius + 1.35 * Math.max(cluster.radius, 500) / Math.sin(narrowHalfFov);
      const useFocus = focus ?? cluster.radius < 100_000;
      trackCluster = useFocus && cluster.radius < 100_000;
      const distance = useFocus ? Math.min(focusDistance, overviewDistance) : overviewDistance;
      camera.setView({
        destination: C.Cartesian3.multiplyByScalar(normal, distance, new C.Cartesian3()),
        orientation: { direction: forward, up },
      });
      scene.requestRender();
    }

    function buildGeometry(report) {
      snapshot = report;
      pointById.clear();
      planeByIndex.clear();
      edges.length = 0;
      // 先提交删除，避免 Cesium 将同一批次内同 ID 的重建合并成无变化。
      viewer.entities.removeAll();
      viewer.entities.suspendEvents();
      try {
        for (const plane of report.scene.planes) {
          const tint = color(planeColors[plane.index % planeColors.length]);
          const positions = Array.from({ length: ringSegments + 1 }, (_, index) =>
            ringPoint(plane, turn * index / ringSegments));
          const entity = viewer.entities.add({
            id: `plane:${plane.index}`,
            position: positions[0],
            polyline: { positions, arcType: C.ArcType.NONE, width: 2, material: tint.withAlpha(.62) },
            label: {
              text: `轨道面 ${plane.index + 1}`,
              font: "12px sans-serif",
              fillColor: tint,
              style: C.LabelStyle.FILL_AND_OUTLINE,
              outlineColor: dark,
              outlineWidth: 2,
              pixelOffset: new C.Cartesian2(9, 12),
              horizontalOrigin: C.HorizontalOrigin.LEFT,
              show: false,
            },
          });
          planeByIndex.set(plane.index, { plane, tint, positions, entity });
        }
        for (const sat of report.plan.satellites) {
          const position = C.Cartesian3.fromArray(report.scene.positions_m[sat.id]);
          const entity = viewer.entities.add({
            id: `satellite:${sat.id}`,
            position,
            point: { pixelSize: 10, outlineWidth: 2, outlineColor: dark },
            label: {
              text: `S${sat.id}`,
              font: "13px sans-serif",
              fillColor: white,
              horizontalOrigin: C.HorizontalOrigin.LEFT,
              style: C.LabelStyle.FILL_AND_OUTLINE,
              outlineColor: dark,
              outlineWidth: 3,
              pixelOffset: new C.Cartesian2(11, -13),
            },
          });
          pointById.set(sat.id, { position, entity, plane: sat.plane });
        }
        const bridges = new Set(report.graph.bridges.map(([a, b]) => linkKey(a, b)));
        for (const link of report.links) {
          if (link.status === "coincident") continue;
          const key = linkKey(link.a, link.b);
          const isBridge = bridges.has(key);
          const entity = viewer.entities.add({
            id: `link:${key}`,
            polyline: {
              positions: [pointById.get(link.a).position, pointById.get(link.b).position],
              arcType: C.ArcType.NONE,
              width: isBridge ? 3 : 2,
              material: link.status === "available" ? (isBridge ? bridge : available) : dashed,
            },
          });
          edges.push({ link, entity });
        }
      } finally {
        viewer.entities.resumeEvents();
      }
      if (initialView || trackCluster) {
        viewer.resize();
        frameConstellation();
        initialView = false;
      }
    }

    function syncAppearance() {
      if (!snapshot) return;
      const pending = !state.report?.scene;
      const cuts = new Set(pending ? [] : snapshot.graph.articulation_points);
      const maxCore = pending ? 0 : snapshot.graph.max_core;
      const selectedPlane = state.selectedPlane ?? pointById.get(state.selected)?.plane;
      for (const [index, plane] of planeByIndex) {
        const focused = index === selectedPlane;
        plane.entity.polyline.width = focused ? 3 : 1.6;
        plane.entity.polyline.material = plane.tint.withAlpha(focused ? .95 : .66);
        plane.entity.label.show = focused;
      }
      for (const [id, point] of pointById) {
        const selected = id === state.selected;
        const armed = id === state.armed;
        const core = pending ? undefined : snapshot.graph.core_numbers[id];
        const tint = planeByIndex.get(point.plane).tint;
        point.entity.point.color = armed ? white : (core === maxCore && maxCore > 0 ? available : tint);
        point.entity.point.outlineColor = selected || armed ? white : (cuts.has(id) ? bridge : dark);
        point.entity.point.outlineWidth = selected || armed || cuts.has(id) ? 3 : 2;
        point.entity.point.pixelSize = selected || armed ? 14 : 10;
        point.entity.label.text = `S${id}${core === undefined ? "" : ` · k=${core}`}`;
      }
      for (const { entity, link } of edges) {
        entity.show = !pending && !(gesture?.moved && (gesture.id === link.a || gesture.id === link.b));
      }
    }

    function screenPoint(event) {
      const bounds = canvas.getBoundingClientRect();
      return new C.Cartesian2(event.clientX - bounds.left, event.clientY - bounds.top);
    }

    function visibleRing(plane) {
      const start = ellipsoid.transformPositionToScaledSpace(camera.positionWC);
      const delta = new C.Cartesian3();
      const closest = new C.Cartesian3();
      return plane.positions.map((position) => {
        const end = ellipsoid.transformPositionToScaledSpace(position, delta);
        C.Cartesian3.subtract(end, start, delta);
        const fraction = Math.max(0, Math.min(1, -C.Cartesian3.dot(start, delta) /
          C.Cartesian3.magnitudeSquared(delta)));
        C.Cartesian3.add(start, C.Cartesian3.multiplyByScalar(delta, fraction, closest), closest);
        if (C.Cartesian3.magnitudeSquared(closest) < 1) return undefined;
        return C.SceneTransforms.worldToWindowCoordinates(scene, position);
      });
    }

    function nearestAngle(target, arc, previousAngle, plane) {
      let best;
      for (let index = 0; index < arc.length - 1; index += 1) {
        const start = arc[index];
        const end = arc[index + 1];
        if (!start || !end) continue;
        const dx = end.x - start.x;
        const dy = end.y - start.y;
        const lengthSquared = dx * dx + dy * dy;
        if (lengthSquared === 0) continue;
        const ratio = ((target.x - start.x) * dx + (target.y - start.y) * dy) / lengthSquared;
        const fraction = Math.max(0, Math.min(1, ratio));
        const angle = turn * (index + fraction) / ringSegments;
        const difference = angle - previousAngle;
        const turnDistance = Math.abs(Math.atan2(Math.sin(difference), Math.cos(difference)));
        // 轨道接近侧视时，优先拖向当前点附近的重叠弧段。
        const score = (start.x + dx * fraction - target.x) ** 2 +
          (start.y + dy * fraction - target.y) ** 2 + turnDistance * turnDistance;
        if (!best || score < best.score) best = { angle, score, index };
      }
      if (!best || !trackCluster) return best?.angle;
      // 聚焦千米级编队时透视变化很大，在候选弧段上按实际投影细化相位。
      const distance = (angle) => {
        const point = C.SceneTransforms.worldToWindowCoordinates(scene, ringPoint(plane, angle));
        return point ? C.Cartesian2.distanceSquared(point, target) : Infinity;
      };
      let low = turn * best.index / ringSegments;
      let high = turn * (best.index + 1) / ringSegments;
      while (high - low > 1e-9) {
        const third = (high - low) / 3;
        if (distance(low + third) < distance(high - third)) high -= third;
        else low += third;
      }
      return (low + high) / 2;
    }

    function stopGesture() {
      if (!gesture) return undefined;
      const previous = gesture;
      gesture = undefined;
      if (canvas.hasPointerCapture(previous.pointerId)) canvas.releasePointerCapture(previous.pointerId);
      controller.enableInputs = previous.cameraInput;
      canvas.style.cursor = "";
      if (previous.moved && previous.point) previous.point.entity.position = previous.point.position;
      syncAppearance();
      scene.requestRender();
      return previous;
    }

    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || !event.isPrimary || !state?.report?.scene) return;
      const start = screenPoint(event);
      const picked = scene.drillPick(start, 8).map((hit) => hit.id?.id);
      const id = picked.find((key) => key?.startsWith("satellite:")) ||
        picked.find((key) => key?.startsWith("plane:"));
      if (!id) return;
      const [type, number] = id.split(":");
      const index = Number(number);
      gesture = { pointerId: event.pointerId, type, id: index, start, mode: state.mode,
        cameraInput: controller.enableInputs, moved: false };
      if (type === "satellite" && state.mode === "move") {
        const point = pointById.get(index);
        const ring = planeByIndex.get(point.plane);
        const origin = C.SceneTransforms.worldToWindowCoordinates(scene, point.position);
        if (origin) {
          gesture.point = point;
          gesture.ring = ring;
          gesture.arc = visibleRing(ring);
          gesture.offset = C.Cartesian2.subtract(origin, start, new C.Cartesian2());
          const phase = snapshot.plan.satellites.find((sat) => sat.id === index).phase_deg;
          gesture.angle = C.Math.toRadians(phase) + turn * snapshot.plan.time_s / snapshot.scene.period_s;
        }
      }
      controller.enableInputs = false;
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
      event.stopImmediatePropagation();
    }, true);

    canvas.addEventListener("pointermove", (event) => {
      if (gesture?.pointerId !== event.pointerId) return;
      const position = screenPoint(event);
      if (!gesture.moved && C.Cartesian2.distance(position, gesture.start) < 4) return;
      gesture.moved = true;
      event.preventDefault();
      event.stopImmediatePropagation();
      if (!gesture.arc) return;
      C.Cartesian2.add(position, gesture.offset, position);
      const angle = nearestAngle(position, gesture.arc, gesture.angle, gesture.ring.plane);
      if (angle === undefined) return;
      gesture.angle = angle;
      gesture.previewed = true;
      canvas.style.cursor = "grabbing";
      gesture.point.entity.position = ringPoint(gesture.ring.plane, angle);
      syncAppearance();
      scene.requestRender();
    }, true);

    function endGesture(event, cancelled) {
      if (gesture?.pointerId !== event.pointerId) return;
      event.stopImmediatePropagation();
      const ended = stopGesture();
      if (cancelled) return;
      if (ended.previewed && ended.mode === "move") {
        const phase = C.Math.toDegrees(ended.angle) - 360 * snapshot.plan.time_s / snapshot.scene.period_s;
        onPhaseChange(ended.id, wrapDegrees(Number(phase.toFixed(6))));
      } else if (!ended.moved) {
        if (ended.type === "satellite") onSelectSatellite(ended.id);
        else onSelectPlane(ended.id);
      }
    }

    canvas.addEventListener("pointerup", (event) => endGesture(event, false), true);
    canvas.addEventListener("pointercancel", (event) => endGesture(event, true), true);
    canvas.addEventListener("lostpointercapture", (event) => endGesture(event, true));
    const observer = new ResizeObserver(() => {
      if (container.clientWidth && container.clientHeight) {
        viewer.resize();
        scene.requestRender();
      }
    });
    observer.observe(container);

    return {
      frame: frameConstellation,
      render(next) {
        if (next.plan !== state?.plan) initialView = true;
        const reportChanged = next.report !== snapshot;
        if (reportChanged || next.mode !== state?.mode) stopGesture();
        state = next;
        if (reportChanged && next.report?.scene) buildGeometry(next.report);
        syncAppearance();
        scene.requestRender();
      },
      resize() {
        viewer.resize();
        scene.requestRender();
      },
    };
  }

  window.SpaceFLFormation3D = { create };
})();
