"use strict";

const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const messages = document.getElementById("messages");
const status = document.getElementById("status");
const error = document.getElementById("error");
const send = document.getElementById("send");
const newChat = document.getElementById("new-chat");
const language = document.getElementById("language");
const emptyState = document.getElementById("empty").cloneNode(true);
let session = null;
let feedbackTimer;

function icon(name) {
  const image = document.createElement("img");
  image.src = `/static/icons/${name}.svg`;
  image.className = "icon";
  image.alt = "";
  image.width = 18;
  image.height = 18;
  return image;
}

function showFeedback(message) {
  const feedback = document.getElementById("feedback");
  clearTimeout(feedbackTimer);
  feedback.textContent = message;
  feedback.hidden = false;
  feedbackTimer = setTimeout(() => { feedback.hidden = true; }, 3500);
}

function responseActions(text) {
  const actions = document.createElement("div");
  actions.className = "message-actions";
  for (const action of ["Copy", "Share"]) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "icon-button";
    button.setAttribute("aria-label", `${action} response`);
    button.title = `${action} response`;
    button.append(icon(action === "Copy" ? "copy" : "share-2"));
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        if (action === "Share" && typeof navigator.share === "function") {
          await navigator.share({ title: "Dexter", text });
          showFeedback("Response shared");
        } else {
          if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
          await navigator.clipboard.writeText(text);
          showFeedback(action === "Copy" ? "Response copied" : "Response copied to share");
        }
      } catch (failure) {
        if (failure?.name !== "AbortError") {
          showFeedback(action === "Copy" ? "Couldn't copy. Check clipboard permissions." : "Couldn't share. Try copying the response.");
        }
      } finally {
        button.disabled = false;
      }
    });
    actions.append(button);
  }
  return actions;
}

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

async function post(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) {
    if (response.status === 401) {
      throw new Error("Your session expired. Start a new conversation before sending again.");
    }
    throw new Error(`Request failed (HTTP ${response.status}). Your message is still in the composer.`);
  }
  return response.json();
}

function appendMessage(speaker, text, html) {
  document.getElementById("empty")?.remove();
  const entry = document.createElement("article");
  entry.className = `message ${speaker === "You" ? "user" : "assistant"}`;
  const heading = document.createElement("h2");
  heading.className = "message-speaker";
  heading.textContent = speaker;
  const content = document.createElement("div");
  if (speaker !== "You" && typeof html === "string") {
    content.className = "message-content markdown";
    content.innerHTML = html;
  } else {
    content.className = "message-content plain-text";
    content.textContent = text;
  }
  entry.append(heading, content);
  if (speaker !== "You") entry.append(responseActions(text));
  messages.append(entry);
  messages.scrollTop = messages.scrollHeight;
  return entry;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || send.disabled) return;

  error.hidden = true;
  send.disabled = true;
  newChat.disabled = true;
  input.disabled = true;
  language.disabled = true;
  const pendingMessage = appendMessage("You", message);
  input.value = "";
  status.textContent = "Waiting for a response...";
  status.classList.add("is-pending");
  try {
    if (!session) {
      session = await post("/api/chat/session", {});
    }
    const payload = { ...session, message, language: language.value };
    const result = await post("/api/chat", payload);
    appendMessage("Dexter", result.response, result.response_html);
    status.textContent = result.intent === "unsupported"
      ? "No matching agent"
      : result.intent === "host_unavailable" ? "Response unavailable" : "Ready";
  } catch (failure) {
    pendingMessage.remove();
    input.value = message;
    error.textContent = failure instanceof Error ? failure.message : "The request failed.";
    error.hidden = false;
    status.textContent = "No response received. A timed-out request may still be processing.";
  } finally {
    status.classList.remove("is-pending");
    send.disabled = false;
    newChat.disabled = false;
    input.disabled = false;
    language.disabled = false;
    input.focus();
  }
});

newChat.addEventListener("click", () => {
  session = null;
  messages.replaceChildren(emptyState.cloneNode(true));
  clearTimeout(feedbackTimer);
  document.getElementById("feedback").hidden = true;
  error.hidden = true;
  status.textContent = "Ready for a new conversation";
  input.focus();
});
