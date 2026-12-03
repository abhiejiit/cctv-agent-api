(() => {
  "use strict";

  const config = window.CCTV_AGENT_CONFIG || {};
  const agentEndpoint = config.agentEndpoint || "/cctv-agent";
  const clearEndpoint = config.clearHistoryEndpoint || "/conversation-history";
  const shell = document.querySelector(".app-shell");
  const form = document.getElementById("message-form");
  const input = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const clearButton = document.getElementById("clear-conversation");
  const clearDialog = document.getElementById("clear-dialog");
  const confirmClearButton = document.getElementById("confirm-clear");
  const helpButton = document.getElementById("help-button");
  const helpDialog = document.getElementById("help-dialog");
  const messages = document.getElementById("message-list");
  const conversation = document.getElementById("conversation");
  const requestStatus = document.getElementById("request-status");
  let isSending = false;

  const intentNames = {
    front_entrance: "Front entrance",
    parking: "Parking",
    back_entrance: "Back entrance",
    common_lawn: "Common lawn",
    greetings: "Greeting",
    intent_clarify: "Clarification",
    out_of_scope: "Other request",
  };

  function apiHeaders() {
    const headers = { "Content-Type": "application/json" };
    if (typeof config.getAuthHeaders === "function") {
      const authHeaders = config.getAuthHeaders();
      if (authHeaders && typeof authHeaders === "object") {
        Object.assign(headers, authHeaders);
      }
    }
    return headers;
  }

  function setBusy(busy) {
    isSending = busy;
    sendButton.disabled = busy;
    input.disabled = busy;
    clearButton.disabled = busy;
    sendButton.querySelector("span").textContent = busy ? "Checking…" : "Send";
    sendButton.setAttribute("aria-label", busy ? "Checking your question" : "Send question");
  }

  function setStatus(message, kind = "") {
    requestStatus.textContent = message;
    requestStatus.className = `request-status${kind ? ` ${kind}` : ""}`;
  }

  function addMessage(role, text, response = null) {
    const row = document.createElement("article");
    row.className = `message-row ${role}`;
    row.setAttribute("aria-label", role === "user" ? "Your message" : "Assistant reply");

    if (role === "assistant") {
      const avatar = document.createElement("span");
      avatar.className = "message-avatar";
      avatar.setAttribute("aria-hidden", "true");
      avatar.append(createApertureIcon());
      row.append(avatar);
    }

    const content = document.createElement("div");
    content.className = "message-content";
    const paragraph = document.createElement("p");
    paragraph.className = "message-text";
    paragraph.textContent = text;
    content.append(paragraph);

    if (role === "assistant" && response) {
      const metadata = buildResponseMetadata(response);
      if (metadata) content.append(metadata);
    }

    row.append(content);
    messages.append(row);
    shell.classList.add("has-messages");
    requestAnimationFrame(() => {
      conversation.scrollTo({ top: conversation.scrollHeight, behavior: "smooth" });
    });
    return row;
  }

  function createApertureIcon() {
    const namespace = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(namespace, "svg");
    svg.setAttribute("viewBox", "0 0 32 32");
    svg.setAttribute("fill", "none");
    const circles = [
      { radius: "10", stroke: true },
      { radius: "4.5", stroke: true },
      { radius: "1.3", fill: true },
    ];
    circles.forEach(({ radius, stroke, fill }) => {
      const circle = document.createElementNS(namespace, "circle");
      circle.setAttribute("cx", "16");
      circle.setAttribute("cy", "16");
      circle.setAttribute("r", radius);
      if (stroke) {
        circle.setAttribute("stroke", "currentColor");
        circle.setAttribute("stroke-width", "1.5");
      }
      if (fill) circle.setAttribute("fill", "currentColor");
      svg.append(circle);
    });
    return svg;
  }

  function buildResponseMetadata(response) {
    const meta = document.createElement("div");
    meta.className = "response-meta";

    const intentName = intentNames[response.intent] || "Camera question";
    const routeBadge = document.createElement("span");
    routeBadge.className = "route-badge";
    routeBadge.textContent = `Area: ${intentName}`;
    meta.append(routeBadge);

    if (response.status === "guardrail_blocked") {
      const statusBadge = document.createElement("span");
      statusBadge.className = "status-badge blocked";
      statusBadge.textContent = "Please rephrase";
      meta.append(statusBadge);
    } else if (response.status === "technical_failure") {
      const statusBadge = document.createElement("span");
      statusBadge.className = "status-badge technical";
      statusBadge.textContent = "Request not processed";
      meta.append(statusBadge);
    }

    if (response.observation) {
      const observation = document.createElement("span");
      const dataStatus = response.observation.data_status || "unavailable";
      observation.className = `observation-badge ${dataStatus}`;
      observation.textContent = observationLabel(dataStatus, response.observation.captured_at);
      meta.append(observation);
    }

    if (response.reason) {
      const reason = document.createElement("span");
      reason.className = "response-reason";
      const label = document.createElement("strong");
      label.textContent = "Why this area: ";
      reason.append(label, document.createTextNode(response.reason));
      meta.append(reason);
    }
    return meta;
  }

  function observationLabel(status, capturedAt) {
    const labels = {
      mock: "Demo camera data · not live",
      fresh: "Recent camera snapshot",
      stale: "Older camera snapshot",
      unavailable: "Camera data unavailable",
    };
    let label = labels[status] || "Camera observation";
    if (capturedAt && status !== "mock" && status !== "unavailable") {
      const date = new Date(capturedAt);
      if (!Number.isNaN(date.getTime())) {
        label += ` · ${date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
      }
    }
    return label;
  }

  function addTypingIndicator() {
    const row = document.createElement("article");
    row.className = "message-row assistant";
    row.setAttribute("aria-label", "Assistant is preparing a reply");
    row.id = "typing-indicator";

    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.append(createApertureIcon());

    const content = document.createElement("div");
    content.className = "message-content";
    const indicator = document.createElement("div");
    indicator.className = "typing-indicator";
    indicator.setAttribute("role", "status");
    indicator.append(document.createTextNode("Checking your request"));
    for (let i = 0; i < 3; i += 1) {
      const dot = document.createElement("span");
      dot.setAttribute("aria-hidden", "true");
      indicator.append(dot);
    }
    content.append(indicator);
    row.append(avatar, content);
    messages.append(row);
    conversation.scrollTo({ top: conversation.scrollHeight, behavior: "smooth" });
    return row;
  }

  async function sendMessage(rawMessage, { existingUserMessage = false } = {}) {
    const message = rawMessage.trim();
    if (!message || isSending) return;

    if (!existingUserMessage) addMessage("user", message);
    setBusy(true);
    setStatus("");
    const typing = addTypingIndicator();

    try {
      const response = await fetch(agentEndpoint, {
        method: "POST",
        credentials: "same-origin",
        headers: apiHeaders(),
        body: JSON.stringify({ message }),
      });
      const body = await response.json().catch(() => ({}));
      typing.remove();

      if (!response.ok) {
        addMessage(
          "assistant",
          "The assistant couldn’t complete your request right now. Please try again shortly.",
          { status: "technical_failure" },
        );
        setStatus("Request not processed. Please try again shortly.", "error");
        return;
      }

      if (body.status === "guardrail_blocked") {
        addMessage(
          "assistant",
          "Sorry, I can’t help with that request. Please rephrase it as a question about one of your camera areas.",
          body,
        );
        setStatus("");
      } else if (["agent_unavailable", "guardrail_unavailable", "classification_fallback"].includes(body.status)) {
        addMessage(
          "assistant",
          "The assistant couldn’t complete your request right now. Please try again shortly.",
          { ...body, status: "technical_failure" },
        );
        setStatus("Request not processed. Please try again shortly.", "error");
      } else {
        addMessage("assistant", body.answer || "I couldn’t prepare a response. Please try again.", body);
        setStatus("");
      }
    } catch (_error) {
      typing.remove();
      addMessage(
        "assistant",
        "The assistant couldn’t complete your request right now. Please try again shortly.",
        { status: "technical_failure" },
      );
      setStatus("Request not processed. Please check your connection and try again.", "error");
    } finally {
      setBusy(false);
      input.focus();
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const message = input.value;
    if (!message.trim() || isSending) return;
    input.value = "";
    input.style.height = "auto";
    void sendMessage(message);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt || "";
      input.focus();
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  });

  clearButton.addEventListener("click", () => {
    if (!isSending && !clearDialog.open) clearDialog.showModal();
  });

  document.getElementById("cancel-clear").addEventListener("click", () => clearDialog.close());

  confirmClearButton.addEventListener("click", async () => {
    if (isSending) return;
    clearDialog.close();
    setBusy(true);
    setStatus("Clearing conversation…");
    try {
      const response = await fetch(clearEndpoint, {
        method: "POST",
        credentials: "same-origin",
        headers: apiHeaders(),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(typeof body.detail === "string" ? body.detail : "Conversation could not be cleared.");
      }
      const rows = [...messages.querySelectorAll(".message-row")];
      if (rows.length) {
        messages.classList.add("is-clearing");
        await Promise.all(rows.map((row) => new Promise((resolve) => {
          row.addEventListener("animationend", resolve, { once: true });
          window.setTimeout(resolve, 700);
        })));
      }
      messages.replaceChildren();
      messages.classList.remove("is-clearing");
      shell.classList.remove("has-messages");
      setStatus("Chat and saved context cleared.", "success");
      input.value = "";
      input.focus();
    } catch (error) {
      messages.classList.remove("is-clearing");
      setStatus(error.message || "Conversation could not be cleared. Please try again.", "error");
    } finally {
      setBusy(false);
    }
  });

  helpButton.addEventListener("click", () => helpDialog.showModal());
  document.getElementById("close-help").addEventListener("click", () => helpDialog.close());
  document.getElementById("close-help-button").addEventListener("click", () => helpDialog.close());
})();
