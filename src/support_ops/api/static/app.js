// Customer Operations demo client. Same-origin only; no third-party code.
// All server data is rendered with textContent/createElement (never as HTML), money stays
// the exact decimal string from the API, and the demo token lives in memory only.

const MAX_MESSAGE = 2000;
const CASE_ID = /^CASE-[A-Z0-9]+(?:[._-][A-Z0-9]+)*$/;

const OUTCOMES = {
  completed: { label: "Completed", tone: "success", note: "The request finished and the result was verified by deterministic services." },
  needs_clarification: { label: "Needs more detail", tone: "info", note: "Reply with the requested detail to continue." },
  escalated: { label: "Escalated to a specialist", tone: "warn", note: "A person will follow up. Keep the case reference." },
  denied: { label: "Not approved", tone: "neutral", note: "Verified account and policy checks did not allow this request. Nothing was executed." },
  requires_approval: { label: "Pending supervisor approval", tone: "warn", note: "Nothing has been executed or charged yet." },
  execution_failed: { label: "Could not complete", tone: "danger", note: "The action failed before completing. No success has been recorded." },
  reconciliation_required: { label: "Confirming outcome", tone: "warn", note: "The result was uncertain and is being reconciled. Do not resubmit; check the case status later." },
  internal_error: { label: "Temporarily unavailable", tone: "danger", note: "Nothing further was done for this request. You can try again later." },
};

const ERRORS = {
  unauthenticated: "Your demo token was not accepted. Sign in with a configured demo token.",
  forbidden: "This account cannot perform that request.",
  invalid_request: "Please check your input. Messages must be 1 to 2,000 characters.",
  request_too_large: "That request is too large.",
  case_not_found: "No case with that reference was found for your account.",
  server_busy: "The service is busy. Please retry in a few seconds.",
  service_unavailable: "The demo service is not configured right now.",
  dependency_unavailable: "A required service is unavailable. Please retry later.",
  operation_timeout: "The request did not finish in time. If an action had started it may still complete; check your case status before retrying.",
  internal_error: "Something went wrong. Please try again later.",
};

const LABELS = {
  refund: "Refund", return: "Return", replacement: "Replacement", cancellation: "Cancellation",
  proposed: "Proposed", authorized: "Authorized", awaiting_approval: "Awaiting approval",
  executing: "In progress", succeeded: "Succeeded", failed: "Failed", unknown: "Being confirmed",
  denied: "Denied", rejected: "Rejected", allow: "Allowed", deny: "Denied",
  requires_approval: "Requires approval", open: "Open", escalated: "Escalated", resolved: "Resolved",
  pending: "Pending", approved: "Approved",
};

const state = { token: null, busy: false };

const $ = (id) => document.getElementById(id);

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined && options.text !== null) node.textContent = String(options.text);
  for (const [name, value] of Object.entries(options.attrs || {})) node.setAttribute(name, value);
  for (const child of children) if (child) node.append(child);
  return node;
}

function label(value) {
  return LABELS[value] || String(value).replaceAll("_", " ");
}

function money(amount, currency) {
  return amount === null || amount === undefined ? null : `${amount} ${currency || ""}`.trim();
}

function details(rows) {
  const list = el("dl", { className: "details" });
  for (const [term, value] of rows) {
    if (value === null || value === undefined || value === "") continue;
    list.append(el("dt", { text: term }), el("dd", { text: value }));
  }
  return list.childElementCount ? list : null;
}

function show(...nodes) {
  const region = $("result");
  region.replaceChildren(...nodes.filter(Boolean));
  region.setAttribute("aria-busy", "false");
}

function focusResult() {
  $("result-heading").focus();
}

function setBusy(busy, text) {
  state.busy = busy;
  for (const id of ["send-button", "case-button"]) $(id).disabled = busy;
  if (busy) {
    const region = $("result");
    region.setAttribute("aria-busy", "true");
    region.replaceChildren(
      el("div", { className: "loading", attrs: { role: "status" } }, [
        el("span", { className: "spinner", attrs: { "aria-hidden": "true" } }),
        el("span", { text }),
      ]),
    );
  }
}

function showError(code, fallback) {
  show(el("p", { className: "alert tone-danger", attrs: { role: "alert" }, text: ERRORS[code] || fallback || ERRORS.internal_error }));
  focusResult();
}

async function call(path, init) {
  const headers = { Accept: "application/json", ...(init.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let response;
  try {
    response = await fetch(path, { ...init, headers, credentials: "same-origin", cache: "no-store" });
  } catch {
    return { network: true };
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  return { status: response.status, body };
}

function renderOperation(body) {
  const meta = OUTCOMES[body.outcome] || OUTCOMES.internal_error;
  const parts = [
    el("p", {}, [el("span", { className: `badge tone-${meta.tone}`, text: meta.label })]),
    el("p", { className: "message", text: body.customer_message }),
    el("p", { className: "outcome-explainer", text: meta.note }),
  ];

  const action = body.action;
  const escalation = body.escalation;
  parts.push(
    details([
      ["Case reference", body.case_id || (escalation && escalation.case_id)],
      ["Action", action && action.action_type ? label(action.action_type) : null],
      ["Action status", action && action.status ? label(action.status) : null],
      ["Decision", action && action.decision ? label(action.decision) : null],
      ["Amount", action ? money(action.amount, action.currency) : null],
      ["Escalation", escalation ? label(escalation.reason_code) : null],
    ]),
  );

  if (body.policy_citations && body.policy_citations.length) {
    const list = el("ul", { className: "citations" });
    for (const item of body.policy_citations) {
      list.append(el("li", { text: `${item.section_id}: ${item.citation} (policy v${item.policy_version})` }));
    }
    parts.push(el("h3", { text: "Policy sources" }), list);
  }

  parts.push(el("p", { className: "reference", text: `Reference ${body.trace_id} · ${body.run_id}` }));
  if (body.case_id || (escalation && escalation.case_id)) {
    $("case-id").value = body.case_id || escalation.case_id;
  }
  show(el("div", { className: "outcome" }, parts));
  focusResult();
}

function renderCase(body) {
  const parts = [
    el("p", {}, [el("span", { className: "badge tone-info", text: `Case ${label(body.status)}` })]),
    details([
      ["Case reference", body.case_id],
      ["Order", body.order_id],
    ]),
  ];
  if (body.actions.length) {
    const list = el("ul", { className: "case-actions" });
    for (const action of body.actions) {
      const summary = [label(action.action_type), label(action.status), money(action.amount, action.currency)]
        .filter(Boolean)
        .join(" · ");
      const item = el("li", {}, [el("p", { text: summary })]);
      if (action.approval_status) item.append(el("p", { className: "hint", text: `Approval: ${label(action.approval_status)}` }));
      if (action.reconciliation_required) item.append(el("p", { className: "hint", text: "Outcome is being reconciled; it will not be retried blindly." }));
      list.append(item);
    }
    parts.push(el("h3", { text: "Actions" }), list);
  } else {
    parts.push(el("p", { className: "empty", text: "No actions have been recorded on this case." }));
  }
  show(el("div", { className: "outcome" }, parts));
  focusResult();
}

function handleFailure(result) {
  if (result.network) return showError(null, "Could not reach the service. Check your connection and try again.");
  const error = result.body && result.body.error;
  if (error && error.code) {
    if (error.code === "unauthenticated") signOut("Your demo token was not accepted.");
    return showError(error.code);
  }
  return showError("internal_error");
}

async function submitRequest(event) {
  event.preventDefault();
  if (state.busy) return;
  const message = $("message").value.trim();
  if (!state.token) return showError("unauthenticated");
  if (!message || message.length > MAX_MESSAGE) return showError("invalid_request");
  setBusy(true, "Working on your request. Specialist agents are checking your order and policy; this can take up to a minute.");
  try {
    const result = await call("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    if (result.body && typeof result.body.outcome === "string") renderOperation(result.body);
    else handleFailure(result);
  } finally {
    setBusy(false);
  }
}

async function submitCase(event) {
  event.preventDefault();
  if (state.busy) return;
  const caseId = $("case-id").value.trim().toUpperCase();
  if (!state.token) return showError("unauthenticated");
  if (!CASE_ID.test(caseId)) return showError(null, "Enter a case reference such as CASE-ABC123.");
  setBusy(true, "Checking case status.");
  try {
    const result = await call(`/cases/${encodeURIComponent(caseId)}`, { method: "GET" });
    if (result.status === 200 && result.body) renderCase(result.body);
    else handleFailure(result);
  } finally {
    setBusy(false);
  }
}

function signIn(event) {
  event.preventDefault();
  const value = $("token").value.trim();
  if (!value) {
    $("signin-status").textContent = "Enter a demo access token.";
    return;
  }
  state.token = value;
  $("token").value = "";
  $("signin-status").textContent = "Token set for this tab. It is verified on your next request.";
  $("signin-status").classList.add("ok");
  $("signout-button").hidden = false;
  $("message").focus();
}

function signOut(reason) {
  state.token = null;
  $("signin-status").textContent = typeof reason === "string" ? reason : "Signed out.";
  $("signin-status").classList.remove("ok");
  $("signout-button").hidden = true;
}

function updateCount() {
  $("message-count").textContent = `${$("message").value.length} / ${MAX_MESSAGE}`;
}

function init() {
  $("signin-form").addEventListener("submit", signIn);
  $("signout-button").addEventListener("click", () => signOut());
  $("request-form").addEventListener("submit", submitRequest);
  $("case-form").addEventListener("submit", submitCase);
  $("message").addEventListener("input", updateCount);
  $("message").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("request-form").requestSubmit();
  });
  for (const chip of document.querySelectorAll("[data-sample]")) {
    chip.addEventListener("click", () => {
      $("message").value = chip.dataset.sample;
      updateCount();
      $("message").focus();
    });
  }
  updateCount();
}

init();
