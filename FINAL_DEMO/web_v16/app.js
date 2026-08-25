const $ = (id) => document.getElementById(id);

const decisionClass = (decision) => {
  if (decision === "GENERAL_TRASH") return "general-trash";
  if (decision === "RECYCLABLE") return "recyclable";
  if (decision === "MIXED") return "mixed";
  return "ready";
};

const stateText = (item) => {
  if (item.label_confidence == null) return "";
  const value = item.has_label === true
    ? "REMOVE LABEL"
    : item.has_label === false
      ? "LABEL REMOVED"
      : "CHECK LABEL";
  return `${value} · ${(item.label_confidence * 100).toFixed(1)}%`;
};

function renderLabelAction(objects) {
  const card = $("label-action-card");
  const text = $("label-action");
  const detail = $("label-action-detail");
  const targets = objects.filter((item) => item.label_confidence != null);
  if (!targets.length) {
    card.className = "card label-action hidden";
    return;
  }
  const needsRemoval = targets.some((item) => item.has_label === true);
  const uncertain = targets.some((item) => item.has_label == null);
  card.className = `card label-action ${needsRemoval ? "remove" : uncertain ? "check" : "removed"}`;
  if (needsRemoval) {
    text.textContent = "REMOVE LABEL";
    detail.textContent = "라벨 제거 후 재활용";
  } else if (uncertain) {
    text.textContent = "CHECK LABEL";
    detail.textContent = "라벨 상태를 확인하세요";
  } else {
    text.textContent = "LABEL REMOVED";
    detail.textContent = "재활용 준비 완료";
  }
}

function renderDentStatus(objects) {
  const card = $("dent-status-card");
  const list = $("dent-status-list");
  const representatives = {};

  objects.forEach((item) => {
    const container = String(item.class_name || "").toUpperCase();
    if (container !== "CAN" && container !== "PET") return;
    if (!representatives[container]
        || Number(item.confidence) > Number(representatives[container].confidence)) {
      representatives[container] = item;
    }
  });

  const rows = ["CAN", "PET"].filter((container) => representatives[container]);
  if (!rows.length) {
    card.className = "card dent-status no-container";
    list.innerHTML = '<span class="dent-empty">NO CONTAINER</span>';
    return;
  }

  card.className = "card dent-status";
  list.innerHTML = rows.map((container) => {
    const item = representatives[container];
    const state = item.is_dented === true
      ? "DENTED"
      : item.is_dented === false
        ? "NORMAL"
        : "-";
    const stateClass = state === "DENTED" ? "dented" : state === "NORMAL" ? "normal" : "unknown";
    return `<div class="dent-row"><span>${container}</span><strong class="${stateClass}">${state}</strong></div>`;
  }).join("");
}

const dentState = (item) => {
  if (item.dent_confidence == null) return null;
  const value = item.is_dented === true
    ? "DENTED"
    : item.is_dented === false
      ? "NORMAL"
      : "CHECK DENT";
  return {
    text: `${value} · ${(item.dent_confidence * 100).toFixed(1)}%`,
    className: item.is_dented === true ? "dented" : item.is_dented === false ? "normal" : "unknown",
  };
};

function renderObjects(objects) {
  $("object-total").textContent = objects.length;
  if (!objects.length) {
    $("object-list").innerHTML = '<p class="empty">검출된 물체가 없습니다.</p>';
    return;
  }
  $("object-list").innerHTML = objects.map((item) => {
    const state = stateText(item);
    const dent = dentState(item);
    return `
      <div class="object-item">
        <div class="object-top"><span>${item.class_name}</span><span>${(item.confidence * 100).toFixed(1)}%</span></div>
        <div class="object-meta">${item.category} · ${item.original_source}</div>
        ${state ? `<span class="state-badge">${state}</span>` : ""}
        ${dent ? `<span class="state-badge dent ${dent.className}">${dent.text}</span>` : ""}
      </div>`;
  }).join("");
}

async function refresh() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    $("service").textContent = data.service.toUpperCase();
    $("live-dot").className = `dot ${data.service === "running" ? "live" : data.service === "error" ? "error" : ""}`;
    $("decision").textContent = data.decision;
    $("decision-card").className = `card decision ${decisionClass(data.decision)}`;
    $("fps").textContent = Number(data.fps).toFixed(1);
    $("latency").textContent = `${Number(data.processing_ms).toFixed(1)} ms`;
    $("frame-id").textContent = data.frame_id;
    $("general-count").textContent = data.general_count;
    $("recycle-count").textContent = data.recyclable_count;
    renderObjects(data.objects || []);
    renderLabelAction(data.objects || []);
    renderDentStatus(data.objects || []);
    $("stream-error").classList.toggle("hidden", data.service !== "error");
    if (data.error) $("stream-error").textContent = data.error;
  } catch (error) {
    $("service").textContent = "DISCONNECTED";
    $("live-dot").className = "dot error";
    $("stream-error").textContent = "Jetson 웹 서비스에 연결할 수 없습니다.";
    $("stream-error").classList.remove("hidden");
  }
}

$("address").textContent = `http://${window.location.host}`;
setInterval(refresh, 500);
refresh();
