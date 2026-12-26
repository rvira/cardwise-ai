"use client";

import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type Mode = "hybrid" | "mmr" | "agent";

interface CardOption {
  id: string;
  label: string;
}

interface SourceItem {
  title?: string;
  card_id?: string;
  page?: number | string;
  source?: string;
  url?: string;
  excerpt?: string;
  snippet?: string;
  score?: number;
}

interface ToolTraceItem {
  tool?: string;
  name?: string;
  input?: unknown;
  args?: unknown;
  output?: unknown;
  result?: unknown;
  duration_ms?: number;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  mode?: Mode;
  cardId?: string;
  sources?: SourceItem[];
  toolTrace?: ToolTraceItem[];
  error?: {
    title: string;
    detail: string;
  };
  isStreaming?: boolean;
}

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const MODE_OPTIONS: { value: Mode; label: string; hint: string }[] = [
  { value: "hybrid", label: "Hybrid", hint: "Dense + keyword search" },
  { value: "mmr", label: "MMR", hint: "Diverse top passages" },
  { value: "agent", label: "Agent", hint: "Multi-step tool use" },
];

const CARD_OPTIONS: CardOption[] = [
  { id: "all", label: "All cards" },
  { id: "sbi_simplyclick", label: "SBI SimplyCLICK" },
  { id: "axis_ace", label: "Axis ACE" },
  { id: "hdfc_millennia", label: "HDFC Millennia" },
];

const STARTER_PROMPTS = [
  "Compare annual fees and waiver thresholds across all three cards.",
  "Which card gives the best return on utility bill payments?",
  "What are the lounge access rules for HDFC Millennia?",
];

function formatTraceValue(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function normalizeSources(raw: unknown): SourceItem[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item) => {
      if (typeof item === "string") {
        return { title: item };
      }
      if (item && typeof item === "object") {
        return item as SourceItem;
      }
      return null;
    })
    .filter((item): item is SourceItem => item !== null);
}

function normalizeToolTrace(raw: unknown): ToolTraceItem[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item) => {
      if (typeof item === "string") {
        return { tool: "step", output: item };
      }
      if (item && typeof item === "object") {
        return item as ToolTraceItem;
      }
      return null;
    })
    .filter((item): item is ToolTraceItem => item !== null);
}

export default function CardWisePage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("hybrid");
  const [cardId, setCardId] = useState("all");
  const [isLoading, setIsLoading] = useState(false);

  const assistantRefs = useRef<Record<string, HTMLElement | null>>({});
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const lastTargetIdRef = useRef<string | null>(null);

  useEffect(() => {
    const targetId = lastTargetIdRef.current;
    if (!targetId) return;
    const el = assistantRefs.current[targetId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [messages.length, isLoading]);

  async function submitQuestion(rawQuestion: string) {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isLoading) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
      mode,
      cardId,
    };

    const assistantId = `a-${Date.now() + 1}`;
    lastTargetIdRef.current = assistantId;
    const placeholderMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      mode,
      cardId,
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, placeholderMsg]);
    setQuestion("");
    setIsLoading(true);

    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    const payload = {
      question: trimmed,
      mode,
      card_id: cardId === "all" ? null : cardId,
    };

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 90000);

    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream, text/plain",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok) {
        let serverDetail = `The API responded with HTTP ${response.status}.`;
        try {
          const text = await response.text();
          if (text) {
            try {
              const parsed = JSON.parse(text);
              serverDetail = parsed.detail || parsed.error || serverDetail;
            } catch {
              serverDetail = text.slice(0, 240);
            }
          }
        } catch {
          // ignore body read errors
        }

        const isWaking =
          response.status === 502 ||
          response.status === 503 ||
          response.status === 504;

        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  isStreaming: false,
                  error: {
                    title: isWaking
                      ? "Backend is starting or unavailable"
                      : "Could not complete request",
                    detail: serverDetail || (isWaking
                      ? "The server looks like it is starting up. Wait a few seconds and try again."
                      : "Please try again."),
                  },
                }
              : m
          )
        );
        return;
      }

      const contentType = response.headers.get("content-type") || "";

      if (contentType.includes("application/json")) {
        const data = await response.json();
        const answer =
          typeof data.answer === "string"
            ? data.answer
            : typeof data.response === "string"
            ? data.response
            : typeof data.content === "string"
            ? data.content
            : "";

        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: answer || "No answer text returned by the backend.",
                  sources: normalizeSources(data.sources ?? data.citations),
                  toolTrace: normalizeToolTrace(
                    data.tool_trace ?? data.toolTrace ?? data.trace
                  ),
                  isStreaming: false,
                }
              : m
          )
        );
      } else if (response.body) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let accumulated = "";
        let sources: SourceItem[] = [];
        let toolTrace: ToolTraceItem[] = [];
        let buffer = "";

        const applyUpdate = (done: boolean) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: accumulated,
                    sources: sources.length ? sources : undefined,
                    toolTrace: toolTrace.length ? toolTrace : undefined,
                    isStreaming: !done,
                  }
                : m
            )
          );
        };

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          const chunk = decoder.decode(value, { stream: true });

          if (contentType.includes("text/event-stream")) {
            buffer += chunk;
            const lines = buffer.split("\n");
            buffer = lines.pop() ?? "";
            for (const line of lines) {
              const trimmedLine = line.trim();
              if (!trimmedLine.startsWith("data:")) continue;
              const dataStr = trimmedLine.slice(5).trim();
              if (!dataStr || dataStr === "[DONE]") continue;
              try {
                const evt = JSON.parse(dataStr);
                if (typeof evt.token === "string") accumulated += evt.token;
                else if (typeof evt.delta === "string") accumulated += evt.delta;
                else if (typeof evt.answer === "string")
                  accumulated = evt.answer;
                if (evt.sources || evt.citations) {
                  sources = normalizeSources(evt.sources ?? evt.citations);
                }
                if (evt.tool_trace || evt.toolTrace || evt.trace) {
                  toolTrace = normalizeToolTrace(
                    evt.tool_trace ?? evt.toolTrace ?? evt.trace
                  );
                }
              } catch {
                accumulated += dataStr;
              }
            }
          } else {
            accumulated += chunk;
          }
          applyUpdate(false);
        }

        if (!accumulated.trim()) {
          accumulated = "No answer text returned by the backend.";
        }
        applyUpdate(true);
      } else {
        const text = await response.text();
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: text || "No answer text returned by the backend.",
                  isStreaming: false,
                }
              : m
          )
        );
      }
    } catch (err) {
      const isTimeout = err instanceof DOMException && err.name === "AbortError";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                isStreaming: false,
                error: {
                  title: isTimeout
                    ? "Request timed out"
                    : "Backend unreachable",
                  detail: isTimeout
                    ? "The server took too long to respond. Please try again in a moment."
                    : "Could not reach the backend API. Please try again in a moment.",
                },
              }
            : m
        )
      );
    } finally {
      window.clearTimeout(timeoutId);
      setIsLoading(false);
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitQuestion(question);
    }
  }

  function handleInputResize(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setQuestion(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  function handleRetry(messageId: string) {
    const idx = messages.findIndex((m) => m.id === messageId);
    if (idx > 0 && messages[idx - 1].role === "user") {
      const prevQuestion = messages[idx - 1].content;
      setMessages((prev) => prev.filter((m) => m.id !== messageId));
      void submitQuestion(prevQuestion);
    }
  }

  const activeCardLabel =
    CARD_OPTIONS.find((c) => c.id === cardId)?.label ?? "All cards";

  return (
    <div className="flex min-h-screen flex-col lg:flex-row">
      {/* Left sidebar */}
      <aside className="flex w-full shrink-0 flex-col gap-6 border-b border-stone-200 bg-white p-5 lg:sticky lg:top-0 lg:h-screen lg:w-64 lg:border-b-0 lg:border-r">
        <div>
          <span className="text-base font-semibold tracking-tight text-stone-900">
            CardWise
          </span>
          <p className="mt-1 text-xs leading-relaxed text-stone-500">
            Credit card terms &amp; rewards assistant
          </p>
        </div>

        <div className="flex flex-col gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-stone-500">
            Mode
          </span>
          <div
            role="group"
            aria-label="Retrieval mode"
            className="flex flex-col gap-1"
          >
            {MODE_OPTIONS.map((opt) => {
              const active = mode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setMode(opt.value)}
                  className={`flex flex-col items-start rounded-md border px-3 py-2 text-left transition-colors ${
                    active
                      ? "border-stone-900 bg-stone-900 text-stone-50"
                      : "border-stone-200 bg-white text-stone-700 hover:border-stone-300 hover:bg-stone-50"
                  }`}
                >
                  <span className="text-xs font-medium">{opt.label}</span>
                  <span
                    className={`text-[11px] ${
                      active ? "text-stone-300" : "text-stone-500"
                    }`}
                  >
                    {opt.hint}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex flex-col gap-2">
          <label
            className="text-[11px] font-semibold uppercase tracking-wider text-stone-500"
            htmlFor="card-filter"
          >
            Card filter
          </label>
          <select
            id="card-filter"
            value={cardId}
            onChange={(e) => setCardId(e.target.value)}
            className="rounded-md border border-stone-200 bg-white px-2.5 py-2 text-xs font-medium text-stone-700 hover:border-stone-300"
          >
            {CARD_OPTIONS.map((card) => (
              <option key={card.id} value={card.id}>
                {card.label}
              </option>
            ))}
          </select>
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            onClick={() => setMessages([])}
            className="mt-auto rounded-md border border-stone-200 px-3 py-2 text-xs font-medium text-stone-600 transition-colors hover:border-stone-300 hover:bg-stone-50 hover:text-stone-900"
          >
            Clear chat
          </button>
        )}
      </aside>

      {/* Main conversation column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 py-6 sm:px-6">
          {messages.length === 0 ? (
            <div className="my-auto flex flex-col gap-6 py-10">
              <div className="max-w-xl space-y-2">
                <h1 className="text-2xl font-semibold tracking-tight text-stone-900 sm:text-3xl">
                  Ask about card fees, rewards, and exclusions.
                </h1>
                <p className="text-sm leading-relaxed text-stone-600">
                  Answers are grounded in official policy documents with cited
                  sources. Pick <strong className="font-medium text-stone-800">Hybrid</strong>,{" "}
                  <strong className="font-medium text-stone-800">MMR</strong>, or{" "}
                  <strong className="font-medium text-stone-800">Agent</strong>{" "}
                  mode in the sidebar, or narrow the scope to a single card.
                </p>
              </div>

            <div className="grid gap-2 sm:grid-cols-3">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => void submitQuestion(prompt)}
                  className="rounded-lg border border-stone-200 bg-white p-3.5 text-left text-xs leading-relaxed text-stone-700 transition-colors hover:border-stone-400 hover:text-stone-900"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-6 pb-6">
            {messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-2xl rounded-lg border border-stone-200 bg-stone-900 px-4 py-2.5 text-sm leading-relaxed text-stone-50">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              return (
                <article
                  key={msg.id}
                  ref={(el) => {
                    assistantRefs.current[msg.id] = el;
                  }}
                  className="scroll-mt-6 rounded-lg border border-stone-200 bg-white p-4 sm:p-5"
                >
                  <div className="mb-2 flex items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wider text-stone-500">
                    <span>CardWise · {msg.mode ?? mode}</span>
                    {msg.cardId && msg.cardId !== "all" && (
                      <span>
                        {CARD_OPTIONS.find((c) => c.id === msg.cardId)?.label ??
                          msg.cardId}
                      </span>
                    )}
                  </div>

                  {msg.error ? (
                    <div
                      role="alert"
                      className="rounded-md border border-amber-200 bg-amber-50/70 p-3.5 text-sm text-amber-950"
                    >
                      <p className="font-medium">{msg.error.title}</p>
                      <p className="mt-1 text-xs leading-relaxed text-amber-900/90">
                        {msg.error.detail}
                      </p>
                      <button
                        type="button"
                        onClick={() => handleRetry(msg.id)}
                        className="mt-3 rounded border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-950 transition-colors hover:bg-amber-100"
                      >
                        Retry
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="space-y-3 text-sm leading-relaxed text-stone-800">
                        {msg.content ? (
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            components={{
                              h1: ({ children }) => (
                                <h1 className="text-base font-semibold text-stone-900">
                                  {children}
                                </h1>
                              ),
                              h2: ({ children }) => (
                                <h2 className="pt-1 text-sm font-semibold text-stone-900">
                                  {children}
                                </h2>
                              ),
                              h3: ({ children }) => (
                                <h3 className="pt-1 text-sm font-semibold text-stone-900">
                                  {children}
                                </h3>
                              ),
                              p: ({ children }) => (
                                <p className="leading-relaxed text-stone-800">
                                  {children}
                                </p>
                              ),
                              ul: ({ children }) => (
                                <ul className="list-disc space-y-1 pl-5 text-stone-800">
                                  {children}
                                </ul>
                              ),
                              ol: ({ children }) => (
                                <ol className="list-decimal space-y-1 pl-5 text-stone-800">
                                  {children}
                                </ol>
                              ),
                              li: ({ children }) => (
                                <li className="leading-relaxed">{children}</li>
                              ),
                              strong: ({ children }) => (
                                <strong className="font-semibold text-stone-900">
                                  {children}
                                </strong>
                              ),
                              em: ({ children }) => (
                                <em className="italic text-stone-700">
                                  {children}
                                </em>
                              ),
                              code: ({ children }) => (
                                <code className="rounded bg-stone-100 px-1 py-0.5 font-mono text-xs text-stone-800">
                                  {children}
                                </code>
                              ),
                              blockquote: ({ children }) => (
                                <blockquote className="border-l-2 border-stone-300 pl-3 text-stone-600">
                                  {children}
                                </blockquote>
                              ),
                              table: ({ children }) => (
                                <div className="overflow-x-auto rounded-md border border-stone-200">
                                  <table className="w-full border-collapse text-left text-xs">
                                    {children}
                                  </table>
                                </div>
                              ),
                              thead: ({ children }) => (
                                <thead className="border-b border-stone-200 bg-stone-50 text-stone-700">
                                  {children}
                                </thead>
                              ),
                              th: ({ children }) => (
                                <th className="px-3 py-2 font-semibold">
                                  {children}
                                </th>
                              ),
                              td: ({ children }) => (
                                <td className="border-t border-stone-100 px-3 py-2 align-top text-stone-700">
                                  {React.Children.map(children, (child) => {
                                    if (typeof child !== "string") return child;
                                    const parts = child.split(/<br\s*\/?>/gi);
                                    if (parts.length === 1) return child;
                                    return parts.map((part, i) => (
                                      <React.Fragment key={i}>
                                        {i > 0 && <br />}
                                        {part}
                                      </React.Fragment>
                                    ));
                                  })}
                                </td>
                              ),
                            }}
                          >
                            {msg.content}
                          </ReactMarkdown>
                        ) : msg.isStreaming ? (
                          <span className="text-stone-500">Thinking…</span>
                        ) : null}
                        {msg.isStreaming && msg.content && (
                          <span
                            aria-hidden="true"
                            className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-stone-400 align-middle"
                          />
                        )}
                      </div>

                      {msg.sources && msg.sources.length > 0 && (
                        <section
                          aria-label="Cited sources"
                          className="mt-4 border-t border-stone-100 pt-3"
                        >
                          <h2 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-stone-500">
                            Sources ({msg.sources.length})
                          </h2>
                          <ul className="space-y-2">
                            {msg.sources.map((src, idx) => {
                              const label =
                                src.title ||
                                src.source ||
                                src.card_id ||
                                `Source ${idx + 1}`;
                              const snippet = src.excerpt || src.snippet;
                              return (
                                <li
                                  key={`${msg.id}-src-${idx}`}
                                  className="rounded border border-stone-200/80 bg-stone-50 px-3 py-2 text-xs text-stone-700"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <span className="font-medium text-stone-900">
                                      [{idx + 1}] {label}
                                    </span>
                                    <span className="font-mono text-[11px] text-stone-500">
                                      {[
                                        src.card_id,
                                        src.page !== undefined &&
                                        src.page !== null &&
                                        src.page !== ""
                                          ? `p. ${src.page}`
                                          : null,
                                        typeof src.score === "number"
                                          ? `score ${src.score.toFixed(2)}`
                                          : null,
                                      ]
                                        .filter(Boolean)
                                        .join(" · ")}
                                    </span>
                                  </div>
                                  {snippet && (
                                    <p className="mt-1 line-clamp-3 leading-relaxed text-stone-600">
                                      {snippet}
                                    </p>
                                  )}
                                  {src.url && (
                                    <a
                                      href={src.url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="mt-1 inline-block text-[11px] font-medium text-stone-700 underline decoration-stone-300 underline-offset-2 hover:text-stone-900"
                                    >
                                      Open reference
                                    </a>
                                  )}
                                </li>
                              );
                            })}
                          </ul>
                        </section>
                      )}

                      {msg.toolTrace && msg.toolTrace.length > 0 && (
                        <details className="mt-4 rounded border border-stone-200 bg-stone-50 text-xs">
                          <summary className="cursor-pointer select-none px-3 py-2 font-medium text-stone-700 hover:text-stone-900">
                            Tool call trace ({msg.toolTrace.length}{" "}
                            {msg.toolTrace.length === 1 ? "step" : "steps"})
                          </summary>
                          <ol className="divide-y divide-stone-200 border-t border-stone-200">
                            {msg.toolTrace.map((step, idx) => {
                              const toolName =
                                step.tool || step.name || `Step ${idx + 1}`;
                              const inputVal = step.input ?? step.args;
                              const outputVal = step.output ?? step.result;
                              return (
                                <li key={`${msg.id}-trace-${idx}`} className="p-3">
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="font-mono font-medium text-stone-900">
                                      {idx + 1}. {toolName}
                                    </span>
                                    {typeof step.duration_ms === "number" && (
                                      <span className="font-mono text-[11px] text-stone-500">
                                        {step.duration_ms} ms
                                      </span>
                                    )}
                                  </div>
                                  {inputVal !== undefined && (
                                    <pre className="mt-2 overflow-x-auto rounded bg-white p-2 font-mono text-[11px] leading-relaxed text-stone-700">
                                      {formatTraceValue(inputVal)}
                                    </pre>
                                  )}
                                  {outputVal !== undefined && (
                                    <pre className="mt-2 max-h-48 overflow-auto rounded border border-stone-200/70 bg-white p-2 font-mono text-[11px] leading-relaxed text-stone-600">
                                      {formatTraceValue(outputVal)}
                                    </pre>
                                  )}
                                </li>
                              );
                            })}
                          </ol>
                        </details>
                      )}
                    </>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </main>

      {/* Composer */}
      <footer className="sticky bottom-0 border-t border-stone-200 bg-stone-50/95 backdrop-blur">
        <form
          onSubmit={handleSubmit}
          className="mx-auto flex w-full max-w-4xl flex-col gap-2 px-4 py-3 sm:px-6"
        >
          <div className="flex items-end gap-2 rounded-lg border border-stone-300 bg-white px-3 py-2 focus-within:border-stone-500">
            <label className="sr-only" htmlFor="question-input">
              Ask a question about credit cards
            </label>
            <textarea
              id="question-input"
              ref={textareaRef}
              rows={1}
              value={question}
              onChange={handleInputResize}
              onKeyDown={handleKeyDown}
              placeholder={`Ask about ${activeCardLabel.toLowerCase()}…`}
              className="max-h-40 flex-1 resize-none bg-transparent text-sm leading-relaxed text-stone-900 placeholder:text-stone-400 focus:outline-none"
              disabled={isLoading}
            />
            <button
              type="submit"
              disabled={isLoading || !question.trim()}
              className="rounded-md bg-stone-900 px-3.5 py-1.5 text-xs font-medium text-stone-50 transition-colors hover:bg-stone-800 disabled:cursor-not-allowed disabled:bg-stone-300 disabled:text-stone-500"
            >
              {isLoading ? "Sending…" : "Send"}
            </button>
          </div>
          <p className="text-[11px] text-stone-500">
            Press Enter to send, Shift+Enter for a new line
          </p>
        </form>
      </footer>
      </div>
    </div>
  );
}
