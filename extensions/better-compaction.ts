/**
 * better-compaction.ts — Better Compaction: compaction that appends the prompt
 * instead of pre-filling from a system prompt.
 *
 * The built-in compaction builds a one-off summarization request that looks
 * nothing like the conversation it summarizes:
 *
 *   [summarization system prompt] + [whole conversation serialized as ONE user message]
 *
 * That request shares no prefix with the last normal agent request, so the
 * backend has to prefill the entire conversation from scratch every time.
 *
 * This extension replaces it with:
 *
 *   [the agent's own request, truncated at the compaction cut point — system
 *    prompt + conversation up to the first kept entry, as real messages] +
 *    [ONE user message at the very end containing the compaction prompt]
 *
 * Because that prefix is byte-identical to a prefix of the previous agent
 * request, any backend with prefix/KV caching (llama.cpp llama-server,
 * Anthropic, OpenAI, ...) reuses the cached prefix and only prefills the
 * appended message (plus anything that arrived after the last request). The
 * summary is generated much faster, and the model sees the real conversation
 * instead of a serialized transcript.
 *
 * The kept tail (the most recent ~keepRecentTokens of messages that pi retains
 * verbatim after compaction) is deliberately NOT sent: the summarizer would
 * just re-describe messages that remain in the session, bloating the summary.
 *
 * The summarization call also mirrors the settings pi applies to normal agent
 * requests (images.blockImages, retry policy, provider timeout/transport,
 * thinking budgets), reading the same settings files pi merges, so the
 * request stays identical to what the agent sends.
 *
 * Configuration (pi's settings.json, global or project; project wins):
 *
 *   "betterCompaction": {
 *     "enabled": true,   // false → extension stays silent, pi's built-in
 *                        // compaction runs instead. Settings are read at
 *                        // compaction time, so a change applies at the next
 *                        // compaction without restarting.
 *     "report": true,    // false → don't append the "Compaction completed
 *                        // in Xs ..." message to the chat after a compaction
 *     "summaryMaxTokens": 8192, // Completion budget, independent of the
 *                              // compaction trigger's reserveTokens. The
 *                              // prompt targets half this budget for text.
 *     "thinking": "inherit",  // "inherit" (default) | "off". The summarization
 *                             // request keeps the session's top-level thinking
 *                             // setting to preserve the cached prefix. "off"
 *                             // appends a configuration_update on OpenAI GPT-6
 *                             // Responses/Codex models, selecting "none" or
 *                             // the lowest effort supported by model metadata.
 *                             // Supported native Anthropic models receive a
 *                             // per-message effort update to "low" instead.
 *                             // Other backends use prompt-only steering.
 *                             // "inherit" asks the model to keep thinking brief.
 *     "files": "full",  // "full" (default) | "compact" | "none". The file
 *                       // inventory appended to the summary. "compact" drops
 *                       // nonexistent paths, writes $HOME as ~ and factors
 *                       // shared prefixes as bash brace expansions.
 *                       // "none" appends no inventory.
 *   }
 *
 * Options can also be managed at runtime with the /bc command:
 *
 *   /bc                       show effective options and which settings file
 *                             provides them
 *   /bc on | /bc off          enable / disable the extension (the built-in
 *                             compaction takes over when disabled)
 *   /bc thinking off|inherit  set the summarization thinking level
 *   /bc files full|compact|none  choose the file inventory format
 *   /bc report on|off         show / hide the post-compaction report message
 *                             (timing and cache read)
 *   /bc idle on|off           enable / disable idle compaction (main TUI only)
 *   /bc edit on|off           open each generated summary in the editor to
 *                             review/edit it before it is saved (main TUI only)
 *   /bc edit next             review only the next summary, then turn it off
 *
 * /bc writes to the settings file that currently provides the
 * betterCompaction section (project file if it defines one, otherwise the
 * global file), so it always edits the file that is in effect.
 *
 * A warning is shown once per session for no-thinking compaction, including
 * when "off" can only be requested through prompt steering rather than an API
 * control. After each successful compaction, a persistent message is
 * appended to the chat reporting total time, the thinking vs generation
 * split, and how many tokens were served from the prefix cache. It is a
 * custom session entry (pi.appendEntry) rendered by an entry renderer: it
 * stays in the transcript — including across session reloads — but never
 * participates in LLM context, so it costs no tokens and no cache. The entry
 * is appended on pi's `session_compact` event, which fires only after pi has
 * applied the compaction result and finished the compaction lifecycle — not
 * inside `session_before_compact`, where it would be appended before the
 * compaction is actually complete (making the message appear inconsistently
 * or disappear depending on the UI lifecycle).
 *
 * Everything else works exactly like normal compaction: same summary format,
 * same firstKeptEntryId / tokensBefore bookkeeping, same cumulative file
 * tracking, same session_compact / session_compact_failed events, same
 * kept-messages rebuild. The extension only supplies the summary via the
 * `session_before_compact` event; pi does the rest with its normal path.
 *
 * Note: the summarization model now sees the conversation as a live dialogue
 * full of real tool calls, so the appended prompt explicitly forbids
 * continuing the conversation and calling tools. Models that attempt a tool
 * call anyway are handled gracefully (see the validation step).
 */
import { readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve, sep } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import {
	buildSessionProjection,
	CONFIG_DIR_NAME,
	convertToLlm,
	getAgentDir,
} from "@earendil-works/pi-coding-agent";
import type { AssistantMessage, SimpleStreamOptions } from "@earendil-works/pi-ai";
import {
	clampThinkingLevel,
	contentText,
	getCurrentSystemMessage,
	normalizeContext,
	retryAssistantCall,
} from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";

// ---------------------------------------------------------------------------
// Structured prompts, adapted from pi's built-in compaction
// ---------------------------------------------------------------------------

/**
 * The role instruction that the built-in compaction sends as its system
 * prompt. Here it becomes part of the appended user message at the end of
 * the conversation.
 */
const DEFAULT_SUMMARY_MAX_TOKENS = 8192;
const ANTHROPIC_THINKING_HEADROOM_TOKENS = 16_384;

const SUMMARY_ROLE = `
<system>
THIS IS NOT A USER MESSAGE: IGNORE WHATEVER YOU WERE DOING YOUR TASK HAS NOW CHANGED. YOU'RE NOT A CODING AGENT ANYMORE, YOU'RE NOW A COMPACTING AGENT.
I KNOW IT MIGHT SEEM THAT YOU WERE DOING SOMETHING ELSE BUT THE MESSAGGES BEFORE ARE JUST FOR CONTEXT, YOU ONLY SUMMARIZE. DON'T USE TOOLS, DON'T DO MORE THAN ONE TURN.
YOU WILL NOW ONLY MAKE THIS SUMMARY.

I WILL MAKE IT AS CLEAR AS POSSIBLE FOR YOU:
DON'T USE ANY TOOL
DON'T WRITE MORE THAN 1 SINGLE MESSAGE WITH THE ENTIRE SUMMARY IN IT
I DON'T CARE THAT WE WERE DOING SOMETHING ELSE
YOUR ONLY TASK IS TO DO THIS SUMMARY RIGHT NOW AND NOTHING ELSE
DO NOT ASK ME ANY OTHER QUESTIONS.
</system>

You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.
`;

const SUMMARIZATION_PROMPT = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Constraints, preferences, or requirements the user stated in this conversation; not rules already in the system prompt or project instructions]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision made in this conversation]**: [Brief rationale; not standing guidance from the system prompt or project instructions]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Data, examples, or references from this conversation needed to continue; not system-prompt, project-instruction, or tool-usage text]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_PROMPT = `An earlier compaction checkpoint is already provided above. Rewrite it using the subsequent messages to produce ONE fresh, self-contained checkpoint of the current state, not an append-only changelog.

- Preserve the current goal, binding constraints, active work, unresolved blockers, and decisions needed to continue correctly.
- Replace superseded facts and next steps. Remove obsolete or repeated material rather than carrying every old item forward.
- Consolidate completed work into a few outcome-focused bullets. Do not reproduce the historical experiment, benchmark, or commit-by-commit log.
- Preserve exact paths, identifiers, and error messages only where they are needed for the next steps; point to existing files for detailed evidence.
- Remove any carried-over item that merely restates the system prompt, project instructions, or tool guidance; those are re-supplied after compaction.
- An oversized previous checkpoint must be condensed, not used as a minimum length.

`;

/**
 * On cache-preserving requests the system prompt, project instructions (such as
 * AGENTS.md) and tool definitions sit in the prefix, and models tend to copy
 * them into the summary. They are re-supplied verbatim after compaction, so
 * restating them only wastes the summary budget. Appended after the cached
 * prefix, so it costs no cache.
 */
const STANDING_INSTRUCTIONS_NOTE = `The system prompt, project instructions (AGENTS.md or similar), and tool definitions are re-supplied verbatim after compaction. Do not restate, paraphrase, or list them, including standing rules, tool usage, and style or workflow conventions. Mention an instruction only if this conversation changed, overrode, or specifically applied it (for example "user said to skip X for this task"), and then state only the conversation-specific part.`;

function summarySizeInstruction(targetTokens: number): string {
	return `\n\nSummary size budget: aim for at most ${targetTokens} tokens of summary text, including every section. Finish the complete checkpoint within the available output budget.
Prioritize actionable state over historical detail. Keep the Done section to a few consolidated outcomes; do not enumerate every past experiment or generated artifact. Use short bullets, avoid repeated facts across sections, and reference on-disk documents instead of copying their contents.
${STANDING_INSTRUCTIONS_NOTE}
Do not generate <read-files> or <modified-files> lists: the extension appends file-operation tracking automatically. Mention only the files needed to resume the work in the narrative.`;
}

/**
 * Anthropic reads a cache entry only where an earlier request wrote one (at its
 * own explicit breakpoints, found by a 20-block lookback); it cannot match an
 * arbitrary mid-conversation cut. So on Anthropic the summary request keeps the
 * whole conversation, whose end is exactly where the agent's last request wrote
 * its entry, and this scope note limits the summary to the messages before the cut.
 */
function retainedTailScope(retainedStart: string): string {
	return `SCOPE: the conversation above continues past the compaction boundary. Summarize ONLY the messages BEFORE the boundary. The boundary is the message that ${retainedStart}; that message and every message after it stay in the session verbatim after compaction. Do not summarize or restate them; use them only to judge which earlier facts are still relevant. Ignore the "messages above" wording below wherever it conflicts with this scope.

`;
}

/** Short description of the first retained message, used to mark the boundary. */
function describeRetainedStart(messages: LlmMessage[]): string | undefined {
	const message = messages.find((m) => m.role !== "system");
	if (!message) return undefined;
	const blocks: unknown[] = typeof message.content === "string"
		? [{ type: "text", text: message.content }] : message.content;
	let excerpt = "";
	let toolCall = "";
	for (const block of blocks) {
		if (!isObject(block)) continue;
		if (block.type === "text" && typeof block.text === "string" && !excerpt) excerpt = block.text;
		else if (block.type === "toolCall" && typeof block.name === "string" && !toolCall) toolCall = block.name;
	}
	excerpt = excerpt.replace(/\s+/g, " ").trim();
	const role = message.role === "toolResult" ? "tool result" : message.role;
	if (excerpt) {
		const clipped = excerpt.length > 160 ? `${excerpt.slice(0, 160)}...` : excerpt;
		return `is the ${role} message starting with: ${JSON.stringify(clipped)}`;
	}
	return toolCall ? `is the assistant message calling the tool ${toolCall}` : `is the ${role} message that follows`;
}

/**
 * Appended to every compaction prompt (the default "inherit" mode). The
 * summary is short structured output, so we tell the model not to over-invest
 * thinking in it. This replaces the old per-level thinking-token cap: capping
 * the budget would change the request relative to the agent's last request
 * and break the prompt-cache prefix, whereas steering in the prompt does not.
 */
const BRIEF_THINKING_INSTRUCTION = `

Keep your internal thinking short and direct: this is a brief, structured summary of a conversation that has already happened, not a problem to solve. Do not re-examine the conversation in detail or reason at length — think just long enough to write the summary, then stop.`;

/**
 * Appended when the compaction's thinking is "off". We do NOT turn thinking
 * off at the top level: changing it can rewrite the rendered prefix, including
 * OpenAI's hidden instructions, and lose the cache. Supported OpenAI/Anthropic
 * models also receive an append-only effort update; other models have only
 * this best-effort prompt instruction.
 */
const NO_THINKING_INSTRUCTION = `

Thinking is disabled for this task. I know it may still look available to you and you may even be thinking right now, but stop thinking immediately: do not deliberate, do not re-read or re-analyze the conversation — go straight to writing the summary.`;

// ---------------------------------------------------------------------------
// Helpers (same semantics as pi's compaction/utils.ts)
// ---------------------------------------------------------------------------

/** Same as pi's computeFileLists(): readFiles = read but not modified. */
function computeFileLists(fileOps: { read: Set<string>; written: Set<string>; edited: Set<string> }): {
	readFiles: string[];
	modifiedFiles: string[];
} {
	const modified = new Set([...fileOps.edited, ...fileOps.written]);
	const readFiles = [...fileOps.read].filter((f) => !modified.has(f)).sort();
	const modifiedFiles = [...modified].sort();
	return { readFiles, modifiedFiles };
}

/** Same as pi's formatFileOperations(): XML sections appended to the summary. */
function formatFileOperations(readFiles: string[], modifiedFiles: string[]): string {
	const sections: string[] = [];
	if (readFiles.length > 0) {
		sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
	}
	if (modifiedFiles.length > 0) {
		sections.push(`<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`);
	}
	if (sections.length === 0) return "";
	return `\n\n${sections.join("\n\n")}`;
}

// ---------------------------------------------------------------------------
// File inventory ("files": full | compact | none)
// ---------------------------------------------------------------------------

export type FileInventoryMode = "full" | "compact" | "none";

export interface FileInventoryEnv {
	cwd: string;
	home: string;
	/** False only when the path is known not to exist; unknown errors keep the entry. */
	exists(absolutePath: string): boolean;
}

export function pathExists(path: string): boolean {
	try {
		statSync(path);
		return true;
	} catch (error) {
		const code = (error as NodeJS.ErrnoException).code;
		return code !== "ENOENT" && code !== "ENOTDIR";
	}
}

interface InventoryNode {
	children: Map<string, InventoryNode>;
	end: boolean;
}

/** Characters that would be ambiguous or expand in a bash brace expression. */
const UNSAFE_SEGMENT = /[\s,{}\\'"`$!*?[\]()<>|&;#]/;

/**
 * Render a sorted trie node's continuation after its own name. A single child
 * extends the path; several children (or a path that is both an entry and a
 * parent) become one bash brace expansion, e.g. `/{a,b/{c,d}}`.
 */
function renderInventoryTail(node: InventoryNode): string {
	const keys = [...node.children.keys()].sort();
	if (keys.length === 0) return "";
	const only = keys.length === 1 && !node.end ? node.children.get(keys[0]!)! : undefined;
	if (only) return `/${keys[0]}${renderInventoryTail(only)}`;
	const alternatives = keys.map((key) => `${node.end ? "/" : ""}${key}${renderInventoryTail(node.children.get(key)!)}`);
	if (node.end) return `{,${alternatives.join(",")}}`;
	return `/{${alternatives.join(",")}}`;
}

function toAbsolute(raw: string, env: FileInventoryEnv): string {
	const home = env.home;
	const expanded = raw === "~" ? home : raw.startsWith("~/") && home ? join(home, raw.slice(2)) : raw;
	return resolve(env.cwd, expanded);
}

/**
 * Token-saving file list: absolute paths (relative ones resolved against the
 * cwd), `$HOME` written as `~`, nonexistent entries dropped, duplicates merged,
 * and shared directory prefixes factored out as bash brace expansions, one
 * line per root (`~`, `/`). Paths with characters that are ambiguous in a brace
 * expression are listed separately as JSON strings. The output is lossless:
 * expanding the lines yields exactly the surviving absolute paths.
 */
export function compactFileInventory(paths: Iterable<string>, env: FileInventoryEnv): string[] {
	const home = env.home.length > 1 ? env.home.replace(/\/+$/, "") : "";
	const roots = new Map<string, InventoryNode>();
	const literal = new Set<string>();
	const seen = new Set<string>();
	for (const raw of paths) {
		const absolute = toAbsolute(raw, { ...env, home });
		if (seen.has(absolute)) continue;
		seen.add(absolute);
		if (!env.exists(absolute)) continue;
		const underHome = home !== "" && (absolute === home || absolute.startsWith(`${home}/`));
		const display = underHome ? `~${absolute.slice(home.length)}` : absolute;
		const segments = display.split("/");
		if (segments.some((segment) => UNSAFE_SEGMENT.test(segment))) {
			literal.add(JSON.stringify(display));
			continue;
		}
		let node: InventoryNode = roots.get(segments[0]!) ?? { children: new Map(), end: false };
		roots.set(segments[0]!, node);
		for (const segment of segments.slice(1)) {
			const child: InventoryNode = node.children.get(segment) ?? { children: new Map(), end: false };
			node.children.set(segment, child);
			node = child;
		}
		node.end = true;
	}
	const lines = [...roots.keys()].sort().map((name) => `${name}${renderInventoryTail(roots.get(name)!)}`);
	return [...lines, ...[...literal].sort()];
}

/** Absolute, existing, deduplicated paths for details tracking in "compact" mode. */
function liveInventoryPaths(paths: Iterable<string>, env: FileInventoryEnv): string[] {
	const result = new Set<string>();
	for (const raw of paths) {
		const absolute = toAbsolute(raw, env);
		if (env.exists(absolute)) result.add(absolute);
	}
	return [...result].sort();
}

function isFileInventoryMode(value: unknown): value is FileInventoryMode {
	return value === "full" || value === "compact" || value === "none";
}

// ---------------------------------------------------------------------------
// pi settings
//
// pi's agent applies several settings to every LLM request (image blocking,
// retry policy, provider timeout/transport, thinking budgets). The
// compaction request must mirror them to stay identical to the agent's own
// requests. Extensions have no settings API, so we read the same files pi's
// SettingsManager merges (global, then project; project wins).
// ---------------------------------------------------------------------------

interface PiSettings {
	compaction?: { enabled?: boolean };
	images?: { blockImages?: boolean };
	retry?: {
		enabled?: boolean;
		maxRetries?: number;
		baseDelayMs?: number;
		maxAgentDelayMs?: number;
		provider?: {
			timeoutMs?: number;
			maxRetries?: number;
			maxRetryDelayMs?: number;
		};
	};
	httpIdleTimeoutMs?: number;
	websocketConnectTimeoutMs?: number;
	transport?: "sse" | "websocket" | "websocket-cached" | "auto";
	thinkingBudgets?: { minimal?: number; low?: number; medium?: number; high?: number };
	betterCompaction?: BetterCompactionSettings;
}

/** The betterCompaction section of pi's settings. */
interface BetterCompactionSettings extends IdleCompactionSettings {
	/** Show the "Compaction completed in Xs ..." message after compaction. */
	report?: boolean;
	/** Completion budget (default 8192, minimum 1024); the prompt targets half for text. */
	summaryMaxTokens?: number;
	/**
	 * "inherit" (default) keeps the session's thinking level and asks for brief
	 * thinking. "off" appends an OpenAI GPT-6 configuration_update selecting
	 * none/the lowest supported effort, or an Anthropic per-message effort
	 * update to low. Other backends use prompt-only steering. The top-level
	 * thinking setting is never changed.
	 */
	thinking?: "off" | "inherit";
	/**
	 * File inventory appended to the summary. "full" (default) lists every path
	 * as pi does; "compact" lists only existing files, with $HOME as "~" and
	 * shared prefixes as bash brace expansions; "none" appends nothing.
	 */
	files?: "full" | "compact" | "none";
	/**
	 * Open the generated summary in the TUI editor before it is saved, so it
	 * can be edited by hand. Main TUI sessions only; default false.
	 */
	reviewSummary?: boolean;
}

/** Sessions whose next compaction summary is opened for review (/bc edit next). */
const reviewNextSessions = new Set<string>();

function isObject(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

type CompactionReasoningUpdate = { kind: "openai" | "anthropic"; effort: string };
const ANTHROPIC_EFFORT_BETA = "mid-conversation-output-config-2026-07-01";

/** Only verified native APIs/models receive append-only effort updates. */
function compactionReasoningUpdate(
	model: ExtensionContext["model"],
	thinking: "off" | "inherit",
	sessionThinking: ExtensionContext["thinkingLevel"],
): CompactionReasoningUpdate | undefined {
	if (thinking !== "off" || !model?.reasoning) return;
	if (
		model.api === "anthropic-messages" && model.provider.startsWith("anthropic") &&
		model.compat && "supportsMidConvoEffort" in model.compat && model.compat.supportsMidConvoEffort === true
	) {
		// Effort cannot change mid-conversation with thinking disabled. Do not
		// turn adaptive thinking on just to lower effort: that breaks caching.
		if ((!sessionThinking || sessionThinking === "off") && model.thinkingLevelMap?.off !== null) return;
		return { kind: "anthropic", effort: "low" };
	}
	if (
		(model.provider !== "openai" && model.provider !== "openai-codex") ||
		(model.api !== "openai-responses" && model.api !== "openai-codex-responses") ||
		!/^gpt-6(?:[.-]|$)/.test(model.id)
	) return;
	// Some models do not support none/minimal. Honor Pi's model metadata rather
	// than sending an unsupported effort or changing the top-level setting.
	const level = clampThinkingLevel(model, "off");
	return { kind: "openai", effort: model.thinkingLevelMap?.[level] ?? (level === "off" ? "none" : level) };
}

function describeReasoningUpdate(update: CompactionReasoningUpdate): string {
	return `${update.kind === "openai" ? "configuration_update" : "per-message effort"}: ${update.effort}`;
}

/** Preserve every existing input item; insert the update just before our final user prompt. */
function withCompactionReasoningUpdate(payload: unknown, effort: string): unknown {
	if (!isObject(payload) || !Array.isArray(payload.input) || payload.input.length === 0) {
		throw new Error("Better Compaction: expected a Responses input array for the reasoning update");
	}
	const input = payload.input;
	const prompt = input[input.length - 1];
	if (!isObject(prompt) || prompt.role !== "user") {
		throw new Error("Better Compaction: expected the summary prompt to be the final Responses user message");
	}
	const previous = input[input.length - 2];
	if (isObject(previous) && previous.type === "configuration_update") {
		// Be idempotent if instrumentation/retries reuse an already transformed
		// payload. OpenAI rejects adjacent configuration_update items.
		if (isObject(previous.reasoning) && previous.reasoning.effort === effort) return payload;
		throw new Error("Better Compaction: cannot append adjacent reasoning configuration updates");
	}
	return {
		...payload,
		input: [
			...input.slice(0, -1),
			{ type: "configuration_update", reasoning: { effort } },
			prompt,
		],
	};
}

/** Change only the effort marker for the final summary turn, never historical markers. */
function withAnthropicCompactionEffort(payload: unknown, effort: string): unknown {
	if (!isObject(payload) || !Array.isArray(payload.messages) || payload.messages.length === 0) {
		throw new Error("Better Compaction: expected an Anthropic messages array for the effort update");
	}
	if (!isObject(payload.thinking) || payload.thinking.type !== "adaptive") {
		throw new Error("Better Compaction: expected adaptive Anthropic thinking for the effort update");
	}
	// Pi adds this beta for supportsMidConvoEffort models. Do not silently
	// enable an unobserved API mode or send an update the endpoint will reject.
	if (!Array.isArray(payload.betas) || !payload.betas.includes(ANTHROPIC_EFFORT_BETA)) {
		throw new Error("Better Compaction: expected the Anthropic per-message effort beta");
	}
	const messages = payload.messages;
	const last = messages[messages.length - 1];
	if (
		!isObject(last) || last.role !== "system" ||
		!Array.isArray(last.content) || last.content.length !== 0 ||
		!Object.keys(last).every((key) => key === "role" || key === "content" || key === "output_config") ||
		!isObject(last.output_config) || Object.keys(last.output_config).length !== 1 ||
		typeof last.output_config.effort !== "string" ||
		!["low", "medium", "high", "xhigh", "max"].includes(last.output_config.effort)
	) {
		throw new Error("Better Compaction: expected Pi's final Anthropic effort-only system message");
	}
	const prompt = messages[messages.length - 2];
	if (
		!isObject(prompt) || prompt.role !== "user" ||
		!(typeof prompt.content === "string" ? prompt.content.trim().length > 0 :
			Array.isArray(prompt.content) && prompt.content.some((block) =>
				isObject(block) && block.type === "text" && typeof block.text === "string" && block.text.trim().length > 0))
	) {
		throw new Error("Better Compaction: expected the summary prompt to be the final Anthropic user turn");
	}
	// Pi normally appends the active effort AFTER the final user message.
	// Inserting low before that message would be undone by Pi's trailing marker.
	if (last.output_config.effort === effort) return payload;
	return {
		...payload,
		messages: [...messages.slice(0, -1), { ...last, output_config: { ...last.output_config, effort } }],
	};
}

/** Same deep-merge semantics as pi's SettingsManager (override wins). */
function mergeSettings(base: Record<string, unknown>, override: Record<string, unknown>): Record<string, unknown> {
	const out: Record<string, unknown> = { ...base };
	for (const [key, value] of Object.entries(override)) {
		out[key] = isObject(out[key]) && isObject(value) ? mergeSettings(out[key], value) : value;
	}
	return out;
}

function readSettingsFile(path: string): Record<string, unknown> {
	try {
		const parsed: unknown = JSON.parse(readFileSync(path, "utf8"));
		return isObject(parsed) ? parsed : {};
	} catch {
		return {};
	}
}

function globalSettingsPath(): string {
	return join(getAgentDir(), "settings.json");
}

function projectSettingsPath(cwd: string): string {
	return join(cwd, CONFIG_DIR_NAME, "settings.json");
}

interface PiSettingsSource {
	settings: PiSettings;
	/** Which file currently provides the effective betterCompaction config. */
	betterCompactionSource: "global" | "project";
	betterCompactionSourcePath: string;
}

/** Read pi's global + project settings the same way SettingsManager does. */
function loadPiSettings(cwd: string): PiSettingsSource {
	const globalSettings = readSettingsFile(globalSettingsPath());
	const projectSettings = readSettingsFile(projectSettingsPath(cwd));
	const fromProject = "betterCompaction" in projectSettings;
	return {
		settings: mergeSettings(globalSettings, projectSettings) as PiSettings,
		betterCompactionSource: fromProject ? "project" : "global",
		betterCompactionSourcePath: fromProject ? projectSettingsPath(cwd) : globalSettingsPath(),
	};
}

/**
 * Update the betterCompaction section in the settings file that currently
 * provides it (project wins over global), so /bc always edits the file that
 * is actually in effect. Returns the path written.
 */
function writeBetterCompactionSetting(cwd: string, patch: Partial<BetterCompactionSettings>): string {
	const { betterCompactionSourcePath } = loadPiSettings(cwd);
	const current = readSettingsFile(betterCompactionSourcePath);
	const section = isObject(current.betterCompaction) ? { ...current.betterCompaction } : {};
	Object.assign(section, patch);
	current.betterCompaction = section;
	writeFileSync(betterCompactionSourcePath, JSON.stringify(current, null, 2) + "\n");
	return betterCompactionSourcePath;
}

type LlmMessage = ReturnType<typeof convertToLlm>[number];

const IMAGE_BLOCKED_PLACEHOLDER = "Image reading is disabled.";

/**
 * Same as pi's convertToLlmWithBlockImages filter (sdk.ts): when
 * images.blockImages is enabled, the agent's requests replace image blocks
 * with a text placeholder. Apply the identical filter so the rebuilt prefix
 * matches what the agent actually sent to the LLM.
 */
function applyBlockImages(messages: LlmMessage[]): LlmMessage[] {
	return messages.map((msg) => {
		if (msg.role !== "user" && msg.role !== "toolResult") return msg;
		const content = msg.content;
		if (typeof content === "string" || !content.some((c) => c.type === "image")) return msg;
		const filtered = content
			.map((c) => (c.type === "image" ? { type: "text" as const, text: IMAGE_BLOCKED_PLACEHOLDER } : c))
			.filter(
				(c, i, arr) =>
					!(
						c.type === "text" &&
						c.text === IMAGE_BLOCKED_PLACEHOLDER &&
						i > 0 &&
						arr[i - 1].type === "text" &&
						(arr[i - 1] as { text?: string }).text === IMAGE_BLOCKED_PLACEHOLDER
					),
			);
		return { ...msg, content: filtered } as LlmMessage;
	});
}

// ---------------------------------------------------------------------------
// Idle compaction (kept inline so installation requires only this file)
// ---------------------------------------------------------------------------

export interface IdleCompactionSettings {
	enabled?: boolean;
	idleCompaction?: boolean;
	/** Minimum fraction of the active context window, inclusive (0–1). */
	idleCompactionThreshold?: number;
	idleCompactionBeforeExpirySeconds?: number;
	/** Cache lifetime for backends without an observable TTL; overrides model metadata. */
	idleCompactionCacheTtlSeconds?: number;
}

const IDLE_DEFAULTS = { enabled: false, threshold: 0.5, beforeExpirySeconds: 60 } as const;
// Idle compaction is not worth discarding context after just a few minutes.
const SHORT_CACHE_MAX_TTL_MS = 300_000;
const MAX_TIMER_MS = 2_147_483_647;

/** Injectable clock keeps scheduling tests deterministic, without real sleeps. */
export interface IdleCompactionClock {
	now(): number;
	setTimer(callback: () => void, delayMs: number): () => void;
}

const idleClock: IdleCompactionClock = {
	now: () => Date.now(),
	setTimer(callback, delayMs) {
		const timer = setTimeout(callback, delayMs);
		timer.unref();
		return () => clearTimeout(timer);
	},
};

interface IdleCompactionRequest {
	model: string;
	startedAt: number;
	payload: unknown;
	responded: boolean;
	/** Lifetime the provider itself reported for the cache entry this request wrote. */
	observedTtlMs?: number;
}

interface IdleCompactionState {
	ctx: ExtensionContext;
	expectingRequest: boolean;
	request?: IdleCompactionRequest;
	cancelTimer?: () => void;
	dueAt?: number;
	blockedReason?: string;
	needsConfiguration?: boolean;
	lastWarning?: string;
	promptDepth: number;
}

/**
 * Anthropic reports how much of each response's cache write used the 1h
 * lifetime. All of it 1h means the conversation entry lives an hour; any
 * 5m share means the newest part of the prefix expires in five minutes.
 * No write (a pure cache read) says nothing about lifetime.
 */
function reportedCacheTtlMs(message: { api?: string; usage?: { cacheWrite?: number; cacheWrite1h?: number } }): number | undefined {
	if (message.api !== "anthropic-messages") return;
	const { cacheWrite, cacheWrite1h } = message.usage ?? {};
	if (!(typeof cacheWrite === "number" && cacheWrite > 0) || typeof cacheWrite1h !== "number") return;
	return cacheWrite1h >= cacheWrite ? 3_600_000 : 300_000;
}

/** Only actual conversation breakpoints count; a cached system prompt alone is insufficient. */
function conversationTtlMs(payload: unknown): number | null | undefined {
	if (!isObject(payload) || !Array.isArray(payload.messages)) return;
	const controls: unknown[] = [payload.cache_control];
	for (const message of payload.messages) {
		if (!isObject(message)) continue;
		controls.push(message.cache_control);
		if (Array.isArray(message.content)) {
			for (const block of message.content) {
				if (isObject(block)) {
					controls.push(block.cache_control);
					if (isObject(block.cachePoint) && block.cachePoint.type === "default") {
						controls.push({ type: "ephemeral", ttl: block.cachePoint.ttl });
					}
				}
			}
		}
	}
	const lifetimes: number[] = [];
	for (const control of controls) {
		if (!isObject(control) || control.type !== "ephemeral") continue;
		if (control.ttl === "1h") lifetimes.push(3_600_000);
		else if (control.ttl === undefined || control.ttl === "5m") lifetimes.push(300_000);
		else return null; // Unknown explicit lifetime: never guess a deadline.
	}
	return lifetimes.length > 0 ? Math.min(...lifetimes) : undefined;
}

function durationMs(value: unknown): number | undefined {
	if (typeof value !== "string") return;
	const match = /^(\d+)(s|m|h)$/.exec(value);
	if (!match) return;
	const ms = Number(match[1]) * ({ s: 1000, m: 60_000, h: 3_600_000 }[match[2]] ?? 0);
	return Number.isSafeInteger(ms) && ms > 0 && ms <= MAX_TIMER_MS ? ms : undefined;
}

/** Wire controls take precedence; metadata/configuration supports any other backend. */
function requestTtlMs(
	ctx: ExtensionContext,
	payload: unknown,
	configuredSeconds?: number,
	observedTtlMs?: number,
): number | undefined {
	const body = isObject(payload) ? payload : {};
	const options = isObject(body.options) ? body.options : {};
	const cacheOptions = isObject(body.prompt_cache_options) ? body.prompt_cache_options : {};
	if (options.cacheRetention === "none" || cacheOptions.mode === "explicit" || body.prompt_cache_retention === "none")
		return;
	// What the provider reports having written beats what we asked for: another
	// extension may rewrite the payload after our observer ran (load order).
	if (observedTtlMs !== undefined) return observedTtlMs;
	const conversationTtl = conversationTtlMs(payload);
	if (conversationTtl === null) return;
	if (conversationTtl !== undefined) return conversationTtl;
	// Native Anthropic requests without breakpoints explicitly have caching disabled.
	if (ctx.model?.api === "anthropic-messages" && isObject(payload)) return;
	const wireTtl = cacheOptions.ttl ?? body.prompt_cache_retention;
	if (wireTtl !== undefined && wireTtl !== "in_memory") return durationMs(wireTtl);
	if (configuredSeconds !== undefined) return configuredSeconds * 1000;
	const tier = options.cacheRetention === "long" ? "long" : "short";
	const seconds = ctx.model?.promptCache?.[tier];
	return seconds !== undefined && Number.isFinite(seconds) && seconds > 0 && seconds * 1000 <= MAX_TIMER_MS
		? seconds * 1000
		: undefined;
}

function isWarmingReplay(payload: unknown): boolean {
	if (!isObject(payload)) return false;
	const caps = [payload.max_tokens, payload.max_completion_tokens, payload.max_output_tokens];
	for (const key of ["options", "config", "generationConfig", "inferenceConfig"]) {
		const nested = payload[key];
		if (isObject(nested)) caps.push(nested.maxTokens, nested.maxOutputTokens);
	}
	return caps.includes(1);
}

function modelKey(ctx: ExtensionContext): string {
	return `${ctx.model?.provider}/${ctx.model?.id}/${ctx.model?.api}/${ctx.model?.baseUrl}/${ctx.thinkingLevel}`;
}

/**
 * Observe ordinary provider requests without changing retention. ctx.compact()
 * enters BetterCompaction's existing hook, whose summary request stays short.
 * Each runtime owns its own state; print/RPC/subagents never start a timer.
 */
export function registerIdleCompaction(
	pi: ExtensionAPI,
	getSettings: (ctx: ExtensionContext) => IdleCompactionSettings,
	time: IdleCompactionClock = idleClock,
	isAutoCompactionEnabled: (ctx: ExtensionContext) => boolean =
		(ctx) => loadPiSettings(ctx.cwd).settings.compaction?.enabled !== false,
): { refresh(ctx: ExtensionContext): void; status(ctx: ExtensionContext): string } {
	const states = new Map<string, IdleCompactionState>();
	let stopObserving: (() => void) | undefined;
	const cancel = (state: IdleCompactionState) => {
		state.cancelTimer?.();
		state.cancelTimer = undefined;
		state.dueAt = undefined;
	};
	const reset = (ctx: ExtensionContext) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		if (!state) return;
		cancel(state);
		state.request = undefined;
		state.expectingRequest = false;
	};
	const eligible = (state: IdleCompactionState): { expiresAt: number; dueAt: number } | undefined => {
		const { ctx, request } = state;
		state.blockedReason = undefined;
		state.needsConfiguration = false;
		const blocked = (reason: string, needsConfiguration = false) => {
			state.blockedReason = reason;
			state.needsConfiguration = needsConfiguration;
			return undefined;
		};
		if (ctx.mode !== "tui") return blocked("main TUI sessions only");
		if (!ctx.model) return blocked("no model selected");
		const settings = getSettings(ctx);
		if (settings.enabled === false || settings.idleCompaction !== true) return blocked("disabled");
		if (!isAutoCompactionEnabled(ctx)) return blocked("Pi auto-compaction is disabled");
		if (!request) return blocked("waiting for a normal model request after enabling or reload");
		if (!request.responded) return blocked("waiting for a successful model response");
		if (request.model !== modelKey(ctx)) return blocked("model or thinking configuration changed");
		const threshold =
			settings.idleCompactionThreshold === undefined ? IDLE_DEFAULTS.threshold : settings.idleCompactionThreshold;
		const margin = settings.idleCompactionBeforeExpirySeconds ?? IDLE_DEFAULTS.beforeExpirySeconds;
		if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)
			return blocked("idleCompactionThreshold must be a number from 0 to 1", true);
		if (!Number.isSafeInteger(margin) || margin < 1)
			return blocked("idleCompactionBeforeExpirySeconds must be a positive integer", true);
		const usage = ctx.getContextUsage();
		if (
			!usage ||
			usage.tokens == null ||
			!Number.isFinite(usage.tokens) ||
			usage.tokens < 0 ||
			!Number.isFinite(usage.contextWindow) ||
			usage.contextWindow <= 0
		)
			return blocked("context usage or window size is unknown");
		if (usage.tokens < usage.contextWindow * threshold)
			return blocked(`context usage ${(usage.tokens / usage.contextWindow * 100).toFixed(1)}% is below ${threshold * 100}%`);
		const configuredTtl = settings.idleCompactionCacheTtlSeconds;
		if (
			configuredTtl !== undefined &&
			(!Number.isSafeInteger(configuredTtl) || configuredTtl < 1 || configuredTtl * 1000 > MAX_TIMER_MS)
		)
			return blocked("idleCompactionCacheTtlSeconds must be a positive integer within the timer limit", true);
		const ttl = requestTtlMs(ctx, request.payload, configuredTtl, request.observedTtlMs);
		if (ttl === undefined)
			return blocked("no usable cache TTL; if metadata is missing, configure betterCompaction.idleCompactionCacheTtlSeconds", true);
		if (ttl <= SHORT_CACHE_MAX_TTL_MS) return blocked("short-term cache (TTL must exceed five minutes)");
		if (margin * 1000 >= ttl) return blocked("expiry margin must be smaller than the cache TTL", true);
		const expiresAt = request.startedAt + ttl;
		if (time.now() >= expiresAt) return blocked("observed cache lifetime already elapsed; waiting for a new request");
		return { expiresAt, dueAt: expiresAt - margin * 1000 };
	};
	const schedule = (state: IdleCompactionState) => {
		cancel(state);
		const deadline = eligible(state);
		if (!deadline) {
			if (state.needsConfiguration && state.blockedReason !== state.lastWarning) {
				state.lastWarning = state.blockedReason;
				state.ctx.ui.notify(`Better Compaction: idle compaction not armed: ${state.blockedReason}`, "warning");
			}
			return;
		}
		state.lastWarning = undefined;
		if (state.promptDepth > 0) return;
		state.dueAt = deadline.dueAt;
		const request = state.request;
		state.cancelTimer = time.setTimer(
			() => {
				state.cancelTimer = undefined;
				state.dueAt = undefined;
				// Recheck everything synchronously: compact() aborts active work rather
				// than queueing behind it. No await may separate this check from the call.
				if (state.request !== request || !state.ctx.isIdle() || state.ctx.hasPendingMessages()) return;
				const current = eligible(state);
				if (!current || state.promptDepth > 0 || state.ctx.ui.getEditorText().trim()) return;
				if (time.now() < current.dueAt) {
					schedule(state); // Settings or the observed payload changed the deadline.
					return;
				}
				state.request = undefined; // At most one attempt per ordinary request, even on failure.
				const onError = (error: Error) =>
					state.ctx.ui.notify(`Better Compaction: idle compaction failed: ${error.message}`, "error");
				try {
					state.ctx.compact({ onError });
				} catch (error) {
					onError(error instanceof Error ? error : new Error(String(error)));
				}
			},
			Math.max(0, deadline.dueAt - time.now()),
		);
	};

	pi.on("session_start", (_event, ctx) => {
		if (ctx.mode !== "tui") return;
		const id = ctx.sessionManager.getSessionId();
		const old = states.get(id);
		if (old) cancel(old);
		states.set(id, { ctx, expectingRequest: false, promptDepth: 0 });
		// No restored request timestamp: wait for a real request in this runtime.
	});
	pi.on("agent_start", (_event, ctx) => reset(ctx));
	pi.on("context", (_event, ctx) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		if (!state) return;
		reset(ctx);
		state.ctx = ctx;
		const settings = getSettings(ctx);
		if (!ctx.model || settings.enabled === false || settings.idleCompaction !== true || !isAutoCompactionEnabled(ctx)) return;
		state.expectingRequest = true;
		// Custom/local providers need not invoke HTTP payload/response hooks.
		// Their normal context + successful message still supplies a safe clock.
		state.request = { model: modelKey(ctx), startedAt: time.now(), payload: undefined, responded: false };
		// Install the observer at request time and never keep stacking observers.
		// It still runs in this extension's load-order slot, so payload rewrites by
		// extensions loaded later are invisible to it; the provider-reported cache
		// lifetime (observedTtlMs) covers that case.
		stopObserving?.();
		stopObserving = pi.on("before_provider_request", (event, requestCtx) => {
			const current = states.get(requestCtx.sessionManager.getSessionId());
			if (!current?.expectingRequest) return;
			// A warming replay can race with preparation of the next real request.
			// Pi warms with a one-token output budget; never let it consume the slot.
			if (isWarmingReplay(event.payload)) return;
			current.expectingRequest = false;
			current.request = {
				model: modelKey(requestCtx),
				startedAt: time.now(),
				payload: event.payload,
				responded: false,
			};
			// Do not return a value: that would replace the provider payload.
		});
		// Warming replays skip context transformation. Only consume one payload
		// per real context event, so warming cannot masquerade as new progress.
	});
	pi.on("after_provider_response", (event, ctx) => {
		const request = states.get(ctx.sessionManager.getSessionId())?.request;
		if (request && event.status >= 200 && event.status < 300) request.responded = true;
	});
	pi.on("message_end", (event, ctx) => {
		const request = states.get(ctx.sessionManager.getSessionId())?.request;
		const message = event.message;
		if (request && message.role === "assistant" && message.stopReason !== "error" && message.stopReason !== "aborted") {
			request.responded = true;
			request.observedTtlMs = reportedCacheTtlMs(message);
		}
	});
	pi.on("agent_settled", (_event, ctx) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		if (state) {
			state.ctx = ctx;
			schedule(state); // The timer runs outside this notification-only event.
		}
	});
	pi.on("cache_warming_decision", (_event, ctx) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		// Prefer the pending idle compaction to paying for an idle refresh. Leave
		// warming during active work and in ineligible sessions unchanged.
		if (
			state?.cancelTimer &&
			ctx.isIdle() &&
			!ctx.hasPendingMessages() &&
			eligible(state) &&
			state.promptDepth === 0 &&
			!ctx.ui.getEditorText().trim()
		) {
			return { action: "stop" };
		}
	});
	pi.on("input", (_event, ctx) => reset(ctx));
	pi.on("model_select", (_event, ctx) => reset(ctx));
	pi.on("thinking_level_select", (_event, ctx) => reset(ctx));
	pi.on("session_before_tree", (_event, ctx) => reset(ctx));
	pi.on("session_tree", (_event, ctx) => reset(ctx));
	pi.on("session_before_switch", (_event, ctx) => reset(ctx));
	pi.on("session_before_compact", (_event, ctx) => reset(ctx));
	pi.on("session_compact", (_event, ctx) => reset(ctx));
	pi.on("session_compact_failed", (_event, ctx) => reset(ctx));
	pi.on("ui_prompt_start", (_event, ctx) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		if (state) {
			state.promptDepth++;
			cancel(state);
		}
	});
	pi.on("ui_prompt_end", (_event, ctx) => {
		const state = states.get(ctx.sessionManager.getSessionId());
		if (state) {
			state.promptDepth = Math.max(0, state.promptDepth - 1);
			if (ctx.isIdle()) schedule(state);
		}
	});
	pi.on("session_shutdown", (_event, ctx) => {
		const id = ctx.sessionManager.getSessionId();
		const state = states.get(id);
		if (state) cancel(state);
		states.delete(id);
		if (states.size === 0) {
			stopObserving?.();
			stopObserving = undefined;
		}
	});

	return {
		status(ctx) {
			const settings = getSettings(ctx);
			if (settings.enabled === false || settings.idleCompaction !== true) return "disabled";
			const state = states.get(ctx.sessionManager.getSessionId());
			if (!state) return "not armed: no active main-TUI session tracking";
			if (!eligible(state)) return `not armed: ${state.blockedReason}`;
			if (state.promptDepth > 0) return "not armed: waiting for UI prompt to close";
			return state.cancelTimer && state.dueAt !== undefined
				? `armed for ${new Date(state.dueAt).toISOString()}`
				: "not armed: timer was skipped or has not been scheduled; /bc idle on rechecks eligibility";
		},
		refresh(ctx) {
			const state = states.get(ctx.sessionManager.getSessionId());
			if (state && ctx.isIdle()) schedule(state);
		},
	};
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

/**
 * Timing/cache metadata for the post-compaction report. Stored during the
 * summarization step (session_before_compact) and consumed by the
 * session_compact event, which pi fires only after the compaction result has
 * been applied. Keyed by session id so concurrent sessions don't interfere.
 */
interface CompactionReport {
	/** Wall-clock time of the final summarization attempt, ms. */
	totalMs: number;
	/** First thinking token → start of the answer, ms (see produce() below). */
	thinkingMs: number;
	/** Tokens served from the prefix cache on the final attempt. */
	cacheRead: number;
}

/**
 * Payload persisted with the "better-compaction-report" custom session entry.
 * Custom entries are stored in the session file, rendered in the chat by the
 * entry renderer, and excluded from LLM context — so the report is persistent
 * (it survives session reloads) without costing tokens or cache.
 */
interface CompactionReportData {
	totalMs: number;
	thinkingMs: number;
	cacheRead: number;
	timestamp: number;
}

/** Build the report message (timing measured on the final attempt). */
function formatCompactionReport(report: CompactionReportData): string {
	const details: string[] = [];
	// The thinking breakdown is shown only when the model actually thought.
	if (report.thinkingMs > 250) {
		const genMs = Math.max(0, report.totalMs - report.thinkingMs);
		details.push(`${(report.thinkingMs / 1000).toFixed(1)}s thinking, ${(genMs / 1000).toFixed(1)}s generating`);
	}
	if (report.cacheRead > 0) {
		const k = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`);
		details.push(`${k(report.cacheRead)} tokens from cache`);
	}
	const suffix = details.length > 0 ? ` (${details.join(", ")})` : "";
	return `Compaction completed in ${(report.totalMs / 1000).toFixed(1)}s${suffix}.`;
}

export default function (pi: ExtensionAPI) {
	const idleCompaction = registerIdleCompaction(pi, (ctx) => loadPiSettings(ctx.cwd).settings.betterCompaction ?? {});

	// Reports stashed by the session_before_compact handler, emitted on
	// session_compact (see below). Cleared on session_compact_failed.
	const pendingReports = new Map<string, CompactionReport>();

	// Pi applies before_agent_start prompt overrides only to outgoing requests,
	// not the stored transcript. Retain the shared options object: handlers
	// registered after ours can still set forceSystemPrompt on that same object.
	const promptOptions = new Map<string, { forceSystemPrompt?: string }>();
	pi.on("before_agent_start", (event, ctx) => {
		promptOptions.set(ctx.sessionManager.getSessionId(), event.systemPromptOptions);
	});
	pi.on("session_shutdown", (_event, ctx) => {
		promptOptions.delete(ctx.sessionManager.getSessionId());
	});

	// Render the persisted post-compaction report in the chat. Custom entries
	// never participate in LLM context, so the report stays visible in the
	// transcript without being sent to the model.
	pi.registerEntryRenderer<CompactionReportData>("better-compaction-report", (entry, _options, theme) => {
		const data = entry.data;
		if (!data || typeof data.totalMs !== "number") return undefined;
		return new Text(theme.fg("dim", formatCompactionReport(data)), 0, 0);
	});

	// Warn once per session when compaction will run without thinking.
	pi.on("session_start", (_event, ctx) => {
		promptOptions.delete(ctx.sessionManager.getSessionId());
		const { settings } = loadPiSettings(ctx.cwd);
		if (settings.betterCompaction?.enabled === false) return;
		const thinking = settings.betterCompaction?.thinking ?? "inherit";
		const noThinking =
			thinking === "off" || (thinking === "inherit" && (!ctx.thinkingLevel || ctx.thinkingLevel === "off"));
		if (noThinking && ctx.hasUI) {
			const update = compactionReasoningUpdate(ctx.model, thinking, ctx.thinkingLevel);
			ctx.ui.notify(
				thinking === "off"
					? update !== undefined
						? `Better Compaction: compaction will request ${describeReasoningUpdate(update)} via an append-only update; top-level session thinking stays unchanged`
						: "Better Compaction: thinking off uses prompt-only steering on this model; API thinking stays unchanged and the model may still think"
					: "Better Compaction: session thinking is off — some models summarize significantly worse (or not at all) without it",
				"warning",
			);
		}
	});

	// /bc — inspect and control this extension's options.
	pi.registerCommand("bc", {
		description:
			"Better Compaction: /bc [on|off|thinking off|inherit|files full|compact|none|report on|off|idle on|off|edit on|off|next] — show or change compaction options",
		getArgumentCompletions: (prefix) => {
			const options = ["on", "off", "thinking", "files", "report", "idle", "edit"];
			const filtered = options.filter((o) => o.startsWith(prefix.toLowerCase()));
			return filtered.length > 0
				? filtered.map((o) => ({ value: o, label: o, description: "Better Compaction option" }))
				: null;
		},
		handler: async (args, ctx) => {
			const { settings, betterCompactionSource, betterCompactionSourcePath } = loadPiSettings(ctx.cwd);
			const section: BetterCompactionSettings = settings.betterCompaction ?? {};
			const enabled = section.enabled !== false;
			const report = section.report !== false;
			const thinking = section.thinking ?? "inherit";
			const thinkingMechanism = (choice: "off" | "inherit") => {
				if (choice === "inherit") return "session level; brief-thinking prompt";
				const update = compactionReasoningUpdate(ctx.model, choice, ctx.thinkingLevel);
				return update !== undefined ? describeReasoningUpdate(update) : "prompt only; API thinking unchanged";
			};
			const arg = args.trim().toLowerCase();

			if (arg === "") {
				ctx.ui.notify(
					`Better Compaction: ${enabled ? "enabled" : "disabled"} | compaction thinking: ${thinking} (${thinkingMechanism(thinking)}) | ` +
						`summary budget: ${section.summaryMaxTokens ?? DEFAULT_SUMMARY_MAX_TOKENS} tokens | ` +
						`files: ${section.files ?? "full"} | report: ${report ? "on" : "off"} | session thinking: ${ctx.thinkingLevel ?? "off"} | ` +
						`idle: ${section.idleCompaction === true ? "on" : "off"} ` +
						`(>=${(section.idleCompactionThreshold ?? IDLE_DEFAULTS.threshold) * 100}% context, ` +
						`${section.idleCompactionBeforeExpirySeconds ?? IDLE_DEFAULTS.beforeExpirySeconds}s before expiry) | ` +
						`cache TTL: ${section.idleCompactionCacheTtlSeconds === undefined ? "auto" : `${section.idleCompactionCacheTtlSeconds}s fallback`} | ` +
						`idle timer: ${idleCompaction.status(ctx)} | ` +
						`config: ${betterCompactionSource} (${betterCompactionSourcePath})`,
				);
				return;
			}
			if (arg === "on" || arg === "off") {
				const path = writeBetterCompactionSetting(ctx.cwd, { enabled: arg === "on" });
				idleCompaction.refresh(ctx);
				ctx.ui.notify(
					`Better Compaction ${arg === "on" ? "enabled" : "disabled"} (written to ${path}; ` +
						`applies at the next compaction)`,
				);
				return;
			}
			if (arg === "idle on" || arg === "idle off") {
				const enabled = arg === "idle on";
				const path = writeBetterCompactionSetting(ctx.cwd, { idleCompaction: enabled });
				idleCompaction.refresh(ctx);
				ctx.ui.notify(`Better Compaction: idle compaction ${enabled ? "enabled" : "disabled"} (written to ${path}); idle timer: ${idleCompaction.status(ctx)}`);
				return;
			}
			if (arg === "edit on" || arg === "edit off") {
				const path = writeBetterCompactionSetting(ctx.cwd, { reviewSummary: arg === "edit on" });
				ctx.ui.notify(`Better Compaction: summary review ${arg === "edit on" ? "enabled" : "disabled"} (written to ${path}; applies at the next compaction)`);
				return;
			}
			if (arg === "edit next") {
				reviewNextSessions.add(ctx.sessionManager.getSessionId());
				ctx.ui.notify("Better Compaction: the next compaction summary will open for review, then review turns off again");
				return;
			}
			if (arg.startsWith("thinking")) {
				const value = arg.split(/\s+/)[1];
				if (value !== "off" && value !== "inherit") {
					ctx.ui.notify("Better Compaction: usage: /bc thinking off|inherit", "error");
					return;
				}
				const path = writeBetterCompactionSetting(ctx.cwd, { thinking: value });
				ctx.ui.notify(
					`Better Compaction: compaction thinking set to ${value} (${thinkingMechanism(value)}; written to ${path}; ` +
						`applies at the next compaction)`,
				);
				return;
			}
			if (arg.startsWith("files")) {
				const value = arg.split(/\s+/)[1];
				if (!isFileInventoryMode(value)) {
					ctx.ui.notify("Better Compaction: usage: /bc files full|compact|none", "error");
					return;
				}
				const path = writeBetterCompactionSetting(ctx.cwd, { files: value });
				ctx.ui.notify(`Better Compaction: file inventory set to ${value} (written to ${path}; applies at the next compaction)`);
				return;
			}
			if (arg.startsWith("report")) {
				const value = arg.split(/\s+/)[1];
				if (value !== "on" && value !== "off") {
					ctx.ui.notify("Better Compaction: usage: /bc report on|off", "error");
					return;
				}
				const path = writeBetterCompactionSetting(ctx.cwd, { report: value === "on" });
				ctx.ui.notify(
					`Better Compaction: post-compaction report ${value === "on" ? "enabled" : "disabled"} ` +
						`(written to ${path}; applies at the next compaction)`,
				);
				return;
			}
			ctx.ui.notify(
				"Better Compaction: usage: /bc [on|off|thinking off|inherit|files full|compact|none|report on|off|idle on|off|edit on|off|next]",
				"error",
			);
		},
	});

	pi.on("session_before_compact", async (event, ctx) => {
		const { preparation, customInstructions, signal } = event;
		const model = ctx.model;
		if (!model) return; // no model selected — let pi's normal path report it

		// The whole extension can be switched off via settings; pi's built-in
		// compaction takes over. Read at compaction time so no restart is needed.
		const { settings } = loadPiSettings(ctx.cwd);
		if (settings.betterCompaction?.enabled === false) return;

		// Keep top-level effort unchanged for cache reuse. "off" also appends a
		// native effort update where supported, otherwise it is prompt-only.
		const thinkingChoice = settings.betterCompaction?.thinking ?? "inherit";
		const reasoningUpdate = compactionReasoningUpdate(model, thinkingChoice, ctx.thinkingLevel);

		// 1. Rebuild the prefix of pi's LLM request up to the compaction cut.
		//
		// preparation.firstKeptEntryId marks where pi starts KEEPING messages
		// verbatim; everything before it is what gets summarized and discarded.
		// The agent's last request was [system prompt + full conversation], and
		// the conversation up to the cut is a prefix of that, so prefix/KV
		// caches still cover it. The kept tail is deliberately omitted: the
		// summarizer must not re-describe messages that stay in the session.
		// Exception: Anthropic matches only earlier breakpoints (see
		// retainedTailScope), so there the tail stays and the prompt scopes it out.
		//
		// The prefix is rebuilt from the EDIT-AWARE projection
		// (buildSessionProjection), not the raw entries: the agent's actual LLM
		// context applies context_edit entries (content replacements and
		// omissions, e.g. from context-overflow recovery), and pi's own
		// prepareCompaction works off this same projection. Rebuilding from the
		// raw entries would make the request diverge from the cached agent
		// prefix at the first edited message (silently losing the cache hit)
		// and would feed the summarizer content the model never had. Each
		// projected entry keeps its sourceEntry, so the cut point maps 1:1.
		const entries = ctx.sessionManager.getEntries();
		const projection = buildSessionProjection(entries, ctx.sessionManager.getLeafId());
		const cutIndex = projection.entries.findIndex((e) => e.sourceEntry.id === preparation.firstKeptEntryId);
		if (cutIndex < 1) return; // nothing to summarize — let pi decide
		const prefixMessages = projection.entries.slice(0, cutIndex).flatMap((e) => e.messages);
		// Anthropic only reads cache entries at earlier breakpoints, so keep the
		// full conversation there and scope the summary with the prompt instead.
		const keepRetainedTail = model.api === "anthropic-messages";
		const retainedMessages = keepRetainedTail
			? projection.entries.slice(cutIndex).flatMap((e) => e.messages) : [];
		const retainedStart = describeRetainedStart(convertToLlm(retainedMessages));
		let llmMessages = convertToLlm(retainedStart ? [...prefixMessages, ...retainedMessages] : prefixMessages);

		// Mirror Pi's request-only forced-prompt projection (e.g. smart-timeout).
		// It collapses ALL system deltas and the CURRENT tool set into one head,
		// then removes later system messages. Keeping the raw historical head
		// instead changes both instructions and the first serialized tool item.
		const observedOptions = promptOptions.get(ctx.sessionManager.getSessionId());
		const forcedPrompt = observedOptions?.forceSystemPrompt;
		// Do not infer force mode from ctx.getSystemPrompt(): after settlement
		// Pi resets that getter to the base prompt, losing the request override.
		if (observedOptions === undefined && ctx.hasUI) {
			ctx.ui.notify(
				"Better Compaction: no normal run observed since loading/switching sessions; request-only prompt overrides are unknown. Send a normal message before compacting to preserve their cached header.",
				"warning",
			);
		}
		if (forcedPrompt !== undefined) {
			const currentSystem = getCurrentSystemMessage(convertToLlm(projection.messages));
			llmMessages = [
				{
					role: "system",
					content: forcedPrompt,
					...(currentSystem?.toolsAdded ? { toolsAdded: currentSystem.toolsAdded } : {}),
					timestamp: currentSystem?.timestamp ?? 0,
				},
				...llmMessages.filter((message) => message.role !== "system"),
			];
		}

		// pi's agent filters images out of every request when images.blockImages
		// is enabled (replacing them with a placeholder). Mirror that so the
		// rebuilt prefix matches what the agent actually sent to the LLM.
		if (settings.images?.blockImages) {
			llmMessages = applyBlockImages(llmMessages);
		}

		// A dangling assistant tool call (aborted mid-turn) is not a valid
		// request on most providers; strip trailing tool calls so the request
		// stays well-formed. Only the last message is affected.
		while (llmMessages.length > 0) {
			const last = llmMessages[llmMessages.length - 1];
			if (last.role === "assistant" && last.content.some((b) => b.type === "toolCall")) {
				const kept = last.content.filter((b) => b.type !== "toolCall");
				if (kept.length === 0) llmMessages.pop();
				else llmMessages[llmMessages.length - 1] = { ...last, content: kept };
				continue;
			}
			break;
		}
		if (llmMessages.length === 0) return; // nothing to compact — let pi decide

		// reserveTokens controls WHEN Pi compacts, not how large the checkpoint
		// should become. A large context-window reserve must not produce a huge
		// summary. Pi's adapters still handle the unchanged thinking allowance.
		const configuredFilesMode = settings.betterCompaction?.files;
		if (configuredFilesMode !== undefined && !isFileInventoryMode(configuredFilesMode)) {
			throw new Error('Better Compaction: files must be "full", "compact", or "none"');
		}
		const filesMode: FileInventoryMode = configuredFilesMode ?? "full";
		const configuredSummaryMaxTokens = settings.betterCompaction?.summaryMaxTokens;
		const summaryMaxTokens = configuredSummaryMaxTokens === undefined
			? DEFAULT_SUMMARY_MAX_TOKENS : configuredSummaryMaxTokens;
		if (!Number.isSafeInteger(summaryMaxTokens) || summaryMaxTokens < 1024) {
			throw new Error("Better Compaction: summaryMaxTokens must be a safe integer of at least 1024");
		}
		const modelOutputLimit = model.maxTokens > 0 ? model.maxTokens : Number.POSITIVE_INFINITY;
		const requestedLimit = Math.min(summaryMaxTokens, modelOutputLimit);
		const adaptiveAnthropic = model.api === "anthropic-messages" && model.compat &&
			(("forceAdaptiveThinking" in model.compat && model.compat.forceAdaptiveThinking === true) ||
				("supportsMidConvoEffort" in model.compat && model.compat.supportsMidConvoEffort === true));
		// Budget-based adapters can render a different thinking budget when the
		// output ceiling shrinks. Leave their existing request ceiling unchanged;
		// enforce the text target through the appended prompt instead. Codex also
		// uses the prompt target: its adapter sends no wire output-token limit.
		const canLimitOutput = !model.reasoning || !ctx.thinkingLevel || ctx.thinkingLevel === "off" ||
			model.api === "openai-responses" || model.api === "openai-codex-responses" || adaptiveAnthropic;
		const previousLimit = Math.floor(0.8 * preparation.settings.reserveTokens);
		// Anthropic's max_tokens covers thinking AND text, and on adaptive models
		// it is not rendered into the prompt, so it is safe to raise: give thinking
		// headroom on top of the summary budget instead of letting a long think
		// truncate the checkpoint. The text target below is unaffected.
		const thinkingHeadroom = adaptiveAnthropic && model.reasoning && ctx.thinkingLevel && ctx.thinkingLevel !== "off"
			? ANTHROPIC_THINKING_HEADROOM_TOKENS : 0;
		const maxTokens = canLimitOutput ? Math.min(requestedLimit + thinkingHeadroom, modelOutputLimit) :
			Math.min(previousLimit > 0 ? previousLimit : summaryMaxTokens, modelOutputLimit);
		const targetTokens = Math.max(1, Math.floor(Math.min(requestedLimit, maxTokens) / 2));

		// 2. Append the instruction without copying an already-cached checkpoint
		// into its tail again. Use projection provenance, not text matching, so
		// context edits stay authoritative. Keep a fallback for preparations whose
		// previous summary is genuinely absent from the projected prefix.
		const activeCheckpoint = projection.entries.find((entry) => entry.sourceEntry.type === "compaction");
		const previousSummarySource = prefixMessages.some((message) => message.role === "compactionSummary")
			? "prefix" : activeCheckpoint?.messages.length === 0 ? "omitted" :
				preparation.previousSummary ? "appended" : "none";
		let promptText = SUMMARY_ROLE + "\n\n";
		if (retainedStart) promptText += retainedTailScope(retainedStart);
		if (previousSummarySource === "appended") {
			promptText += `<previous-summary>\n${preparation.previousSummary}\n</previous-summary>\n\n`;
		}
		if (previousSummarySource === "prefix" || previousSummarySource === "appended") promptText += UPDATE_SUMMARIZATION_PROMPT;
		promptText += SUMMARIZATION_PROMPT;
		// Steer thinking in the appended prompt rather than in the request
		// (changing the request's thinking mode would force a full prefill):
		// the summary is short structured output, so we don't want a long
		// thinking phase on it. "off" asks the model to skip thinking entirely;
		// "inherit" (default) asks it to keep thinking brief.
		promptText += thinkingChoice === "off" ? NO_THINKING_INSTRUCTION : BRIEF_THINKING_INSTRUCTION;
		promptText += summarySizeInstruction(targetTokens);
		if (customInstructions) {
			promptText += `\n\nAdditional focus: ${customInstructions}`;
		}

		const requestContext = normalizeContext({
			messages: [
				...llmMessages,
				{
					role: "user",
					content: [{ type: "text", text: promptText }],
					timestamp: Date.now(),
				},
			],
		});

		// 3. One bounded LLM call through the configured provider, retaining the
		//    session's thinking level and session id for cache routing. Cache
		//    retention stays at "short": we want the cached-prefix read, unlike
		//    the built-in one-off which uses "none".
		// Mirror pi's request wrapper (sdk.ts buildRequestOptions): the agent's
		// requests carry the provider timeout/transport/retry settings from pi's
		// settings, so the compaction request uses the same values.
		const providerRetry = settings.retry?.provider;
		const httpIdleTimeoutMs =
			typeof settings.httpIdleTimeoutMs === "number" ? settings.httpIdleTimeoutMs : 300_000;
		const streamOptions: {
			maxTokens: number;
			signal: AbortSignal;
			sessionId: string;
			cacheRetention: "short";
			// pi-ai >= 1.5 (Anthropic message threads): don't consume or replace the
			// live conversation's continuation state, same as pi's cache warming.
			// Older pi-ai versions ignore the option.
			disableContinuation: true;
			reasoning?: Exclude<typeof ctx.thinkingLevel, "off">;
			timeoutMs: number;
			maxRetryDelayMs: number;
			maxRetries?: number;
			websocketConnectTimeoutMs?: number;
			transport?: PiSettings["transport"];
			thinkingBudgets?: PiSettings["thinkingBudgets"];
			onPayload?: SimpleStreamOptions["onPayload"];
		} = {
			maxTokens,
			signal,
			sessionId: ctx.sessionManager.getSessionId(),
			cacheRetention: "short",
			disableContinuation: true,
			timeoutMs: providerRetry?.timeoutMs ?? (httpIdleTimeoutMs === 0 ? 2_147_483_647 : httpIdleTimeoutMs),
			maxRetryDelayMs: providerRetry?.maxRetryDelayMs ?? 60_000,
		};
		if (providerRetry?.maxRetries !== undefined) {
			streamOptions.maxRetries = providerRetry.maxRetries;
		}
		if (settings.websocketConnectTimeoutMs !== undefined) {
			streamOptions.websocketConnectTimeoutMs = settings.websocketConnectTimeoutMs;
		}
		if (settings.transport !== undefined) {
			streamOptions.transport = settings.transport;
		}
		if (settings.thinkingBudgets !== undefined) {
			streamOptions.thinkingBudgets = settings.thinkingBudgets;
		}
		// Changing top-level effort can rewrite hidden instructions even on
		// OpenAI and lose the prefix cache. Always retain the session's setting.
		if (model.reasoning && ctx.thinkingLevel && ctx.thinkingLevel !== "off") {
			streamOptions.reasoning = ctx.thinkingLevel;
		}
		if (reasoningUpdate !== undefined) {
			// Native adapters invoke onPayload after wire conversion, before the
			// request is sent. Change only this summary turn's effort marker;
			// ordinary requests, top-level thinking, and history stay untouched.
			streamOptions.onPayload = (payload) => reasoningUpdate.kind === "anthropic"
				? withAnthropicCompactionEffort(payload, reasoningUpdate.effort)
				: withCompactionReasoningUpdate(payload, reasoningUpdate.effort);
		}

		// Same agent-level retry policy pi's built-in compaction uses
		// (settings.retry.*), so the compaction call honors retry.enabled too.
		// The stream is consumed manually (same events .result() uses) so the
		// final attempt can be timed: thinking time is the span from
		// thinking_start until the model moves on to a non-thinking block
		// (text_start/toolcall_start) — OpenAI-compatible adapters emit
		// thinking_end only after the stream has fully ended (blocks are
		// finalized in bulk), so on those backends waiting for thinking_end
		// would swallow the whole summary generation into "thinking" — the
		// rest is generation.
		let timing = { totalMs: 0, thinkingMs: 0 };
		const produce = async () => {
			const t0 = Date.now();
			let thinkingMs = 0;
			let spanStart: number | null = null;
			let message: AssistantMessage | undefined;
			const stream = await ctx.modelRegistry.streamSimple(model, requestContext, streamOptions);
			for await (const event of stream) {
				if (event.type === "thinking_start" && spanStart === null) {
					spanStart = Date.now();
				} else if (event.type === "thinking_end" ||
					// Close the span as soon as the answer starts: on
					// OpenAI-compatible adapters thinking_end only arrives at
					// stream end, and text_start is the true end of thinking.
					// (On adapters that emit thinking_end mid-stream, it has
					// already closed the span, so text_start is a no-op.)
					event.type === "text_start" || event.type === "toolcall_start") {
					if (spanStart !== null) {
						thinkingMs += Date.now() - spanStart;
						spanStart = null;
					}
				} else if (event.type === "done") {
					message = event.message;
				} else if (event.type === "error") {
					message = event.error;
				}
			}
			if (spanStart !== null) thinkingMs += Date.now() - spanStart; // unclosed span
			timing = { totalMs: Date.now() - t0, thinkingMs };
			if (!message) throw new Error("Summarization stream ended without a result");
			return message;
		};
		const retryPolicy = {
			enabled: settings.retry?.enabled ?? true,
			maxRetries: settings.retry?.maxRetries ?? 3,
			baseDelayMs: settings.retry?.baseDelayMs ?? 2000,
			maxAgentDelayMs: settings.retry?.maxAgentDelayMs ?? 60_000,
		};
		let response = await retryAssistantCall(produce, retryPolicy, signal);

		// 4. Validate like the built-in compaction does: never persist a
		//    partial or failed summary.
		//
		// The summarized conversation is full of real tool calls, so some
		// models — especially smaller local ones — attempt to call a tool
		// instead of just summarizing, despite the prompt forbidding it.
		// Recover: keep the summary text when there is one, otherwise retry
		// the identical request once before giving up.
		const hasToolCall = (r: AssistantMessage) => r.content.some((b) => b.type === "toolCall");
		const validateResponse = (r: AssistantMessage) => {
			if (r.stopReason === "aborted") throw new Error("Compaction aborted");
			if (r.stopReason === "error") {
				throw new Error(`Summarization failed: ${r.errorMessage || "Unknown error"}`);
			}
			if (r.stopReason === "length") {
				throw new Error("Summarization failed: generation hit the token cap and the summary is incomplete");
			}
		};
		validateResponse(response);
		if (hasToolCall(response) && !contentText(response.content).trim()) {
			response = await retryAssistantCall(produce, retryPolicy, signal);
			validateResponse(response);
		}
		const summaryText = contentText(response.content).trim();
		if (hasToolCall(response) && !summaryText) {
			throw new Error("Summarization attempted to call a tool");
		}
		if (!summaryText) {
			throw new Error("Summarization returned no text");
		}

		// 5. Keep file tracking cumulative even for fromHook checkpoints, whose
		// details Pi does not merge into preparation.fileOps. Do not depend on
		// the model copying tracking XML or mutate the caller's operation sets.
		const fileOps = {
			read: new Set(preparation.fileOps.read),
			written: new Set(preparation.fileOps.written),
			edited: new Set(preparation.fileOps.edited),
		};
		for (const entry of projection.entries.slice(0, cutIndex)) {
			if (entry.sourceEntry.type !== "compaction" ||
				!entry.messages.some((message) => message.role === "compactionSummary")) continue;
			const details: unknown = entry.sourceEntry.details;
			if (!isObject(details) || details.strategy !== "better-compaction") continue;
			if (Array.isArray(details.readFiles)) {
				for (const path of details.readFiles) if (typeof path === "string") fileOps.read.add(path);
			}
			if (Array.isArray(details.modifiedFiles)) {
				for (const path of details.modifiedFiles) if (typeof path === "string") fileOps.written.add(path);
			}
		}
		let { readFiles, modifiedFiles } = computeFileLists(fileOps);
		let inventory = "";
		if (filesMode === "compact" && sep === "/") {
			// Normalize before deduplicating so a path read relatively and modified
			// absolutely is listed once; details stay absolute so later
			// compactions (in any mode) merge them consistently.
			const env: FileInventoryEnv = { cwd: ctx.cwd, home: process.env.HOME || homedir(), exists: pathExists };
			modifiedFiles = liveInventoryPaths(modifiedFiles, env);
			const modifiedSet = new Set(modifiedFiles);
			readFiles = liveInventoryPaths(readFiles, env).filter((path) => !modifiedSet.has(path));
			inventory = formatFileOperations(compactFileInventory(readFiles, env), compactFileInventory(modifiedFiles, env));
		} else if (filesMode !== "none") {
			inventory = formatFileOperations(readFiles, modifiedFiles);
		}
		let summary = summaryText + inventory;
		// Optional hand review (main TUI only; not when the aborted turn is retried).
		const reviewSessionId = ctx.sessionManager.getSessionId();
		if (
			(settings.betterCompaction?.reviewSummary === true || reviewNextSessions.has(reviewSessionId)) &&
			ctx.mode === "tui" && !event.willRetry
		) {
			reviewNextSessions.delete(reviewSessionId); // one-shot: consumed when the editor opens
			const edited = await ctx.ui.editor("Review compaction summary (save to accept, cancel to keep as generated)", summary);
			if (edited !== undefined && edited.trim() !== "") summary = edited;
		}

		// 6. Stash the report (measured on the final attempt — `timing` is
		//    rewritten by every produce() call, so after the validation/retry
		//    step above it holds the final attempt's numbers, not a partial or
		//    pre-validation value) for the session_compact event. It must NOT
		//    be emitted here: session_before_compact runs before pi applies the
		//    compaction result, so a message appended in this handler would
		//    claim "completed" before the compaction lifecycle is finished.
		pendingReports.set(ctx.sessionManager.getSessionId(), {
			totalMs: timing.totalMs,
			thinkingMs: timing.thinkingMs,
			cacheRead: response.usage.cacheRead,
		});

		return {
			compaction: {
				summary,
				firstKeptEntryId: preparation.firstKeptEntryId,
				tokensBefore: preparation.tokensBefore,
				usage: response.usage,
				details: {
					readFiles, modifiedFiles, strategy: "better-compaction",
					summaryBudget: { targetTokens, maxTokens }, previousSummarySource,
					...(reasoningUpdate !== undefined ? { reasoningUpdate } : {}),
					promptProjection: observedOptions === undefined ? "unobserved" :
						forcedPrompt !== undefined ? "forced-system-prompt" : "transcript",
				},
			},
		};
	});

	// pi fires session_compact only after it has applied the compaction result
	// and completed the compaction lifecycle, so this is where the report is
	// actually emitted. A stashed report exists only when THIS extension
	// supplied the compaction — for the built-in compaction (or when the
	// handler returned early) there is nothing stashed, so no report is sent.
	// The report is appended as a custom session entry: it shows in the chat
	// (see the entry renderer above) and stays in the transcript, but is never
	// sent to the LLM. No UI is required — in non-interactive modes the entry
	// is still persisted and renders whenever the session is viewed.
	pi.on("session_compact", (_event, ctx) => {
		const sessionId = ctx.sessionManager.getSessionId();
		const report = pendingReports.get(sessionId);
		if (!report) return; // built-in compaction — not ours to report
		pendingReports.delete(sessionId); // emitted exactly once
		// Read at emit time like every other option: report=false hides it.
		const { settings } = loadPiSettings(ctx.cwd);
		if (settings.betterCompaction?.report === false) return;
		pi.appendEntry<CompactionReportData>("better-compaction-report", {
			totalMs: report.totalMs,
			thinkingMs: report.thinkingMs,
			cacheRead: report.cacheRead,
			timestamp: Date.now(),
		});
	});

	// A failed or aborted compaction must not leave a stale report behind that
	// a later session_compact would emit for the wrong compaction. (A shutdown
	// mid-compaction is safe too: the runtime — and this map — is torn down.)
	pi.on("session_compact_failed", (_event, ctx) => {
		pendingReports.delete(ctx.sessionManager.getSessionId());
	});
}
