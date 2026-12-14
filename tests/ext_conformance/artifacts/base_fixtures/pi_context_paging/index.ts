// Focused reproduction of @rochecompaan/pi-context-paging@0.3.12 (#297).
// This fixture exposes the state observed by the next hook and command.
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import {
  estimateTokens,
  sessionEntryToContextMessages,
  type ExtensionAPI,
  type SessionEntry,
} from "@earendil-works/pi-coding-agent";

async function readSettings(path: string) {
  try {
    return JSON.parse(await readFile(path, "utf8"));
  } catch (error) {
    if ((error as { code?: string }).code === "ENOENT") return undefined;
    throw error;
  }
}

export default function contextPaging(pi: ExtensionAPI) {
  pi.registerTool({
    name: "history_search",
    label: "History search",
    description: "Search saved history",
    parameters: { type: "object", properties: { query: { type: "string" } } },
    execute: async (_id, _input, _signal, _update, ctx) => ({
      content: [],
      details: ctx.sessionManager.buildSessionProjection().messages.map(m => m.content),
    }),
  });

  let budget: number;
  let enabled: boolean | undefined;
  let trusted: boolean;
  let ready: boolean;
  pi.on("session_start", async (_event, ctx) => {
    enabled = undefined;
    const agent = await import("@earendil-works/pi-coding-agent");
    trusted = ctx.isProjectTrusted();
    const global = await readSettings(join(agent.getAgentDir(), "settings.json"));
    if (global?.private !== undefined) throw new Error("unrelated settings leaked");
    budget = global?.contextPaging?.tokenBudget;
    const project = trusted
      ? await readSettings(join(ctx.cwd, agent.CONFIG_DIR_NAME ?? ".pi", "settings.json"))
      : undefined;
    enabled = project?.contextPaging?.enabled ?? global?.contextPaging?.enabled ?? true;
  });
  pi.on("session_start", () => {
    // A detached Promise could finish before the command, but not before this hook.
    ready = enabled !== undefined;
  });

  pi.on("context", (_event, ctx) => ({
    messages: ctx.sessionManager.buildSessionProjection().messages,
  }));

  pi.registerCommand("context-paging", {
    description: "Report paging state and saved history",
    handler: async (_args, ctx) => {
      const saved = ctx.sessionManager.getEntries()
        .flatMap((entry: SessionEntry) => sessionEntryToContextMessages(entry));
      const { messages } = ctx.sessionManager.buildSessionProjection();
      const active = new Set(pi.getActiveTools());
      const copy = pi.getAllTools().find(t => t.name === "history_search");
      copy.parameters.properties.query.type = "number";
      const tool = pi.getAllTools().find(t => t.name === "history_search" && active.has(t.name));
      return { display: JSON.stringify({
        enabled, trusted, ready, budget,
        saved: saved.map(m => m.content),
        projected: messages.map(m => m.content),
        counted: saved.some(m => estimateTokens(m) > 0),
        description: tool?.description,
        queryType: tool?.parameters?.properties?.query?.type,
      }) };
    },
  });
}
