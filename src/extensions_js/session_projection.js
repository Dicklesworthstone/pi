// Shared by the coding-agent virtual module and the bridge's synchronous
// sessionManager. Keep this source independent of the runtime and its globals.
function createCustomMessage(customType, content, display, details, timestamp) {
  return {
    role: "custom",
    customType,
    content,
    display,
    details,
    timestamp: new Date(timestamp).getTime(),
  };
}

function createBranchSummaryMessage(summary, fromId, timestamp) {
  return {
    role: "branchSummary",
    summary,
    fromId,
    timestamp: new Date(timestamp).getTime(),
  };
}

function createCompactionSummaryMessage(summary, tokensBefore, timestamp) {
  return {
    role: "compactionSummary",
    summary,
    tokensBefore,
    timestamp: new Date(timestamp).getTime(),
  };
}

// Project an entry without mutating the transcript. Preserve message identity
// except when an older or hand-edited session omitted a required content field.
function sessionEntryToContextMessages(entry) {
  switch (entry?.type) {
    case "message": {
      const message = entry.message;
      if (!message || typeof message !== "object") return [];
      if (message.content == null) {
        if (message.role === "system") return [{ ...message, content: "" }];
        if (["user", "assistant", "toolResult"].includes(message.role)) {
          return [{ ...message, content: [] }];
        }
      }
      return [message];
    }
    case "custom_message":
      return [createCustomMessage(
        entry.customType, entry.content ?? [], entry.display, entry.details, entry.timestamp,
      )];
    case "branch_summary":
      return entry.summary ? [createBranchSummaryMessage(entry.summary, entry.fromId, entry.timestamp)] : [];
    case "compaction": {
      const summary = createCompactionSummaryMessage(entry.summary, entry.tokensBefore, entry.timestamp);
      return entry.systemMessage ? [entry.systemMessage, summary] : [summary];
    }
    default:
      return [];
  }
}

function buildSessionProjection(entries = [], leafId = undefined, byId = undefined) {
  if (leafId === null) return projectSessionBranch([]);
  const list = Array.isArray(entries) ? entries : [];
  let index = byId;
  if (!index || typeof index.get !== "function") {
    index = new Map();
    for (const entry of list) {
      if (typeof entry?.id === "string") index.set(entry.id, entry);
    }
  }

  // A malformed parent chain must terminate. Accumulate in reverse to avoid
  // repeatedly shifting the entire history on long sessions.
  const path = [];
  const visited = new Set();
  let entry = (leafId && index.get(leafId)) || list[list.length - 1];
  while (entry) {
    const key = entry.id ?? entry;
    if (visited.has(key)) break;
    visited.add(key);
    path.push(entry);
    entry = entry.parentId ? index.get(entry.parentId) : undefined;
  }
  return projectSessionBranch(path.reverse());
}

function projectSessionBranch(path) {
  let thinkingLevel = "off";
  let model = null;
  let checkpoint = -1;
  for (let i = 0; i < path.length; i++) {
    const entry = path[i];
    if (entry?.type === "thinking_level_change") {
      thinkingLevel = entry.thinkingLevel;
    } else if (entry?.type === "model_change") {
      model = { provider: entry.provider, modelId: entry.modelId };
    } else if (entry?.type === "message" && entry.message?.role === "assistant") {
      model = { provider: entry.message.provider, modelId: entry.message.model };
    } else if (entry?.type === "compaction") {
      checkpoint = i;
    }
  }

  let selected = path;
  if (checkpoint >= 0) {
    // The checkpoint already carries the system state. Don't replay older
    // system updates or summaries, even if their raw entries were retained.
    const last = path[checkpoint];
    selected = [last];
    let keep = false;
    for (let i = 0; i < path.length; i++) {
      const entry = path[i];
      if (i === checkpoint) continue;
      if (i < checkpoint) {
        if (entry?.id === last.firstKeptEntryId) keep = true;
        if (!keep || (entry?.type === "message" && entry.message?.role === "system")) continue;
      }
      selected.push(entry);
    }
  }

  // Edits apply only within the retained path. An omitted entry still has
  // provenance in the projection even when it contributes zero messages.
  const edits = new Map();
  for (const entry of selected) {
    if (entry?.type === "context_edit") edits.set(entry.targetId, entry.replacement);
  }
  const messages = [];
  const entries = selected.map((sourceEntry, i) => {
    const replacement = edits.get(sourceEntry?.id);
    let projected = [];
    if (replacement !== null && !(i > 0 && sourceEntry?.type === "compaction")) {
      projected = sessionEntryToContextMessages(sourceEntry);
      if (replacement) {
        projected = projected.map((message) => {
          const role = message.role;
          if (!["user", "assistant", "toolResult", "custom"].includes(role)) return message;
          let content = replacement.content;
          if ((role === "assistant" || role === "toolResult") && typeof content === "string") {
            content = [{ type: "text", text: content }];
          }
          return { ...message, content };
        });
      }
    }
    for (const message of projected) messages.push(message);
    return { sourceEntry, messages: projected };
  });
  return { entries, messages, thinkingLevel, model };
}

function sessionContextFromProjection({ messages, thinkingLevel, model }) {
  return { messages, thinkingLevel, model };
}

function buildSessionContext(entries, leafId, byId) {
  return sessionContextFromProjection(buildSessionProjection(entries, leafId, byId));
}
