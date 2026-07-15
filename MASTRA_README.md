# Mastra AI — A Beginner-to-Senior Guide (and how it maps to the Agent-Memory paper)

> A plain-English, deeply explained guide to **Mastra**, the open-source TypeScript framework for building AI agents — and how it is the *practical, buildable* counterpart to the research paper **"Are We Ready For An Agent-Native Memory System?"** (see [`README.md`](./README.md) in this folder).
>
> Official site: https://mastra.ai · GitHub: https://github.com/mastra-ai/mastra · License: Apache 2.0 (free & open source)

---

## 0. How to read this document

Same two-layer style as the paper guide:
- **Plain-English first** — assumes you know nothing.
- **🧠 "Senior-level nuance"** callouts — the deeper point a 20-year engineer will probe.

**The one-sentence summary to memorize:**
> *The paper is the **theory** (it evaluates and classifies memory architectures). Mastra is the **practice** (a real TypeScript framework you build agents with) — and its memory system is built from the exact same 4 modules the paper describes.*

**Table of contents**

1. [What is Mastra? (the basics)](#1-what-is-mastra)
2. [Why frameworks like Mastra exist](#2-why-frameworks-like-mastra-exist)
3. [Mastra's core building blocks](#3-mastras-core-building-blocks)
4. [⭐ Mastra's memory system in depth](#4--mastras-memory-system-in-depth)
5. [⭐ Mapping Mastra onto the paper's 4-module framework](#5--mapping-mastra-onto-the-papers-4-module-framework)
6. [Using the paper's findings to configure Mastra well](#6-using-the-papers-findings-to-configure-mastra-well)
7. [How to actually use Mastra (hands-on)](#7-how-to-actually-use-mastra)
8. [Use cases](#8-use-cases)
9. [Mastra vs other frameworks](#9-mastra-vs-other-frameworks)
10. [Strengths & honest limitations](#10-strengths--honest-limitations)
11. [What to understand & conclusions to draw](#11-what-to-understand--conclusions-to-draw)
12. [Glossary (Mastra-specific)](#12-glossary-mastra-specific)
13. [⭐ Questions your seniors may ask (with answers)](#13-questions-your-seniors-may-ask)

---

## 1. What is Mastra?

**Mastra is an open-source framework for building AI agents in TypeScript.** A "framework" is a ready-made toolkit that handles the repetitive plumbing so you can focus on your app's logic. Instead of wiring up an LLM, memory, tools, and retrieval by hand, Mastra gives you those as building blocks.

| Fact | Detail |
|---|---|
| **What it is** | TypeScript framework for AI agents & AI-powered apps |
| **Language / stack** | TypeScript; works with Node.js, Next.js, React; can run standalone (Hono server) |
| **License** | Open source, **Apache 2.0** (free) |
| **Made by** | The **Gatsby team** — founders Sam Bhagwat, Abhi Aiyer, Shane Thomas (Y Combinator startup, ~$13M seed). *Not* Anthropic or OpenAI. |
| **Deploys to** | Vercel, Netlify, Cloudflare, or any Node.js host |

> 🧠 **Nuance — why TypeScript matters here.** Most AI-agent frameworks (LangChain, LlamaIndex, CrewAI) are Python-first. Mastra targets the huge population of *web/JavaScript* developers, so agents live in the same codebase as your web app. That's its main strategic bet: "AI agents for the TypeScript ecosystem."

---

## 2. Why frameworks like Mastra exist

Recall from the paper guide: an **LLM** alone is stateless — it forgets everything after each request, and it can't take actions. To turn an LLM into a useful **agent**, you need to add several capabilities *around* it:

```
        Raw LLM (forgets, can't act)
                  │
   ┌──────────────┼─────────────────────────────┐
   │  add:  memory │ tools │ retrieval │ control  │   ← this is what a framework provides
   └──────────────┼─────────────────────────────┘
                  ▼
        Useful Agent (remembers, acts, reasons over many steps)
```

Building all of that yourself is slow and error-prone. Mastra packages it: **Agents, Tools, Workflows, Memory, RAG, and Evals** — each a well-defined block you configure rather than build from scratch.

---

## 3. Mastra's core building blocks

```mermaid
flowchart TB
    subgraph Mastra["A Mastra Application"]
        AG["<b>Agent</b><br/>LLM + instructions + tools<br/>reasons &amp; iterates to an answer"]
        TOOL["<b>Tools</b><br/>custom functions the agent<br/>can call (APIs, DB, code)"]
        WF["<b>Workflows</b><br/>graph of fixed steps:<br/>.then() .branch() .parallel()"]
        MEM["<b>Memory</b><br/>history + working memory<br/>+ semantic recall"]
        RAG["<b>RAG</b><br/>retrieve from your<br/>documents/knowledge base"]
        EVAL["<b>Evals / Scorers</b><br/>test &amp; grade agent output"]
    end
    AG --> TOOL
    AG --> MEM
    AG --> RAG
    WF --> AG
    EVAL -. "measures" .-> AG
```

| Block | What it does | Plain-English analogy |
|---|---|---|
| **Agent** | An LLM with instructions + tools + memory that reasons toward a goal and iterates until done | The "employee" who thinks and acts |
| **Tools** | Custom functions the agent can call (defined with `createTool()`, typed via Zod) | The employee's "hands" — call an API, query a DB, run code |
| **Workflows** | A graph engine for *predetermined* multi-step processes (`.then()`, `.branch()`, `.parallel()`, human-in-the-loop) | A fixed "checklist/flowchart" when you don't want the LLM improvising |
| **Memory** | Persistent recall across turns/sessions (the focus of this guide) | The employee's "long-term memory" |
| **RAG** | Retrieve relevant chunks from *your* documents to ground answers | Giving the employee a reference manual to look things up |
| **Evals / Scorers** | Automated testing of agent quality (rule-based & model-graded) | QA / performance review |

> 🧠 **Nuance — Agent vs Workflow.** This is a design choice worth stating: use an **Agent** for open-ended tasks where the LLM decides the path; use a **Workflow** when the steps are known and you need determinism/control. Real apps mix both (a workflow that calls agents at certain steps). This mirrors the paper's point that agent workloads are *heterogeneous*.

---

## 4. ⭐ Mastra's memory system in depth

This is the part that directly parallels the paper. Mastra offers **four kinds of memory**, which you switch on/off and tune. Memory is **disabled by default** (each recall adds latency), so you opt in.

```
 Every incoming message flows through these layers:

 ┌─────────────────────────────────────────────────────────────────────┐
 │ 1. MESSAGE HISTORY   → the last N raw messages (lastMessages: 20)     │
 │ 2. WORKING MEMORY    → structured "always-known" facts (name, prefs)  │
 │ 3. SEMANTIC RECALL   → vector-search older messages by MEANING (topK) │
 │ 4. OBSERVATIONAL MEM → background agents compress old chat into a     │
 │                        dense "observation log" to shrink the context  │
 └─────────────────────────────────────────────────────────────────────┘
              │
              ▼  (assembled, trimmed by Memory Processors if too big)
       Context sent to the LLM
```

### 4.1 Message History
The simplest: keep the last **N** messages verbatim. Config: `lastMessages: 20`. This is short-term, in-context memory.

### 4.2 Working Memory — the "always-known facts"
A persistent **scratchpad** of structured user info the agent keeps "in mind" at all times (name, location, preferences, goals). Two ways to define it:
- **Markdown template** (default) — a free-form profile block; uses *replace semantics* (agent rewrites the whole block on update).
  ```
  # User Profile
  - Name:
  - Location:
  - Preferences:
  ```
- **Structured schema** (Zod/JSON Schema) — type-safe fields; uses *merge semantics* (only changed fields update; supports deep merge and explicit deletions).

**Updated** by the agent calling a built-in `updateWorkingMemory` tool, or set programmatically when a thread starts, or made `readOnly`.

> This is the paper's **"Heterogeneous Composite / structured representation."** Because it's *overwritten in place*, working memory is how you keep a fact **currently valid** — directly addressing the paper's RQ3 problem of stale facts.

### 4.3 Semantic Recall — RAG for memory
When recent history isn't enough, Mastra searches a **vector database** for past messages that are *semantically similar* to the new one. Workflow:
1. **Query** — embed the incoming message, search the vector DB.
2. **Respond** — feed the retrieved messages to the LLM alongside current context.
3. **Store** — embed all new messages and save them for future recall.

Key config:
- `topK` — how many similar messages to retrieve (e.g. 3).
- `messageRange` — how many neighboring messages to include around each hit (context window).
- `scope` — search within this thread or across all of a user's threads.
- `filter` — metadata filters (`$eq`, `$in`, `$gt`, `$and`, `$or`).

Supports **17 vector stores** (Postgres/pgvector, Pinecone, Qdrant, Chroma, LibSQL, LanceDB, Elasticsearch, Cloudflare Vectorize, …) and multiple embedders (OpenAI `text-embedding-3-small/large`, Google `gemini-embedding-001`, or local **FastEmbed**).

> This is the paper's **"Semantic Dense Retrieval (KNN)"** — and it inherits that method's known weakness: the paper (RQ2) shows similarity search **degrades as evidence gets older / more temporally distant.** Good to know *before* a senior points it out.

### 4.4 Observational Memory — automatic consolidation
Recommended for long conversations. **Background agents** continuously compress older raw messages into a **dense observation log**, replacing raw history so the context window stays small while long-term memory is preserved.

> This is the paper's **"LLM-Driven Semantic Consolidation"** (Maintenance module). The paper's **Finding 9** warns: *conservative* consolidation is the best default — so don't compress too aggressively.

### 4.5 Memory Processors — trimming to fit
If assembled memory exceeds the model's context limit, **processors** filter/trim/prioritize so the most relevant content survives. This is the paper's **capacity-driven eviction**.

### 4.6 Scoping: `resource` vs `thread`
Every memory call takes two IDs:
- **`resource`** = the *user/entity* → memory that follows them across all conversations (**long-term**).
- **`thread`** = a single *conversation* → isolated per chat (**short-term**).

> This is *literally* the paper's **temporal axis** (short-term session memory vs long-term cross-session memory) from Section 4 of the paper guide.

---

## 5. ⭐ Mapping Mastra onto the paper's 4-module framework

The single most useful thing to show a reviewer — it proves you understand *both* the theory and a real implementation.

```mermaid
flowchart LR
    subgraph P["PAPER: 4 modules"]
        R["R — Representation<br/>&amp; Storage"]
        S["S — Extraction"]
        Q["Q — Retrieval<br/>&amp; Routing"]
        U["U — Maintenance"]
    end
    subgraph M["MASTRA: features"]
        M1["Storage provider (LibSQL/Postgres)<br/>+ Working Memory (structured)"]
        M2["Observational Memory<br/>(compress raw → observations)"]
        M3["Semantic Recall (vector KNN)<br/>+ recent Message History"]
        M4["Observational Memory compaction<br/>+ Memory Processors (trim)"]
    end
    R --- M1
    S --- M2
    Q --- M3
    U --- M4
```

| Paper module | Paper's strategy names | Mastra feature | Notes |
|---|---|---|---|
| **R — Representation & Storage** | Token-level sequence; Heterogeneous composite; single/multi-engine storage | **Message History** (token seq) + **Working Memory** (structured composite) + **Storage provider** (LibSQL default, 17 vector stores) | Working memory = the structured/composite form |
| **S — Extraction** | Raw concat; schema-free; schema-constrained | **Observational Memory** (schema-free semantic compression); Working-memory **schema** (schema-constrained) | Background agents distill chat into observations |
| **Q — Retrieval & Routing** | Native attention; **semantic dense (KNN)**; graph traversal; agentic; hybrid | **Semantic Recall** (dense KNN) + recent **history** (native) + metadata **filter** (a light hybrid) | No native graph traversal — this is a gap vs Zep/Cognee |
| **U — Maintenance** | Multi-versioning; eviction; **consolidation**; parametric | **Observational Memory** (consolidation) + **Memory Processors** (eviction) + Working-memory overwrite (update) | Working-memory overwrite ≈ the "current valid state" idea |

**Which family is Mastra?** In the paper's taxonomy, Mastra is a **"Multi-Paradigm Hybrid" memory system** (same family as A-MEM, MemOS, MemoryOS): it combines recent history + structured working memory + vector recall + background consolidation. It is **not** a pure knowledge-graph system.

---

## 6. Using the paper's findings to configure Mastra well

This is where studying the paper turns into engineering decisions:

| Paper finding (see README.md) | Concrete Mastra action |
|---|---|
| **F6 — keep raw content, don't over-compress** | Keep a healthy `lastMessages`; don't let observational memory summarize everything away |
| **F9 — conservative consolidation is the best default** | Tune observational memory to compress *gently*; avoid over-aggressive summarization |
| **F2 — retrieval is "evidence completion," not top-1** | Raise `topK` and `messageRange` so recall gathers scattered evidence, not one hit |
| **RQ2/RQ3 — similarity search decays for old/changed facts** | Put *must-be-current* facts (name, plan, preferences) in **Working Memory** (overwritten), not semantic recall (searched) |
| **F5 — localized maintenance is cheap; global is costly** | Prefer thread-scoped compaction; watch latency; enable heavy memory only where needed |
| **RQ1 — match structure to the workload bottleneck** | Turn *on only the memory types your use case needs* — Mastra lets you enable/disable each |
| **F8 — balanced hybrid + light planning; skip extra reflection** | Use semantic recall + metadata filter; don't over-engineer extra reasoning layers |

> 🧠 **Nuance — Mastra even swaps memory per request.** You can hand different `Memory` instances based on runtime context (user tier, environment, feature flag) — e.g. richer recall for premium users. That's a practical expression of the paper's "no single config fits all; align to the workload."

---

## 7. How to actually use Mastra

### 7.1 Install
```bash
npm install @mastra/core @mastra/memory @mastra/libsql
```

### 7.2 An agent with all four memory types
```typescript
import { Agent } from "@mastra/core/agent";
import { Memory } from "@mastra/memory";
import { LibSQLStore, LibSQLVector } from "@mastra/libsql";
import { openai } from "@ai-sdk/openai";

const memory = new Memory({
  storage: new LibSQLStore({ url: "file:./memory.db" }),   // R: where memory lives
  vector: new LibSQLVector({ url: "file:./memory.db" }),   // R: vector index for recall
  embedder: openai.embedding("text-embedding-3-small"),    // S: turns text into vectors
  options: {
    lastMessages: 20,                                      // R+Q: recent raw history
    workingMemory: {                                       // R: structured "always-known" facts
      enabled: true,
      scope: "resource",
      template: `# User Profile\n- Name:\n- Preferences:\n- Goals:`,
    },
    semanticRecall: {                                      // Q: vector search over old messages
      topK: 3,
      messageRange: 2,
      scope: "resource",
    },
    // observationalMemory: true,                          // S+U: auto-compress long history
  },
});

const agent = new Agent({
  name: "assistant",
  instructions: "You are a helpful personal assistant. Remember the user's preferences.",
  model: openai("gpt-4o"),
  memory,
});

// resource = the user (long-term), thread = one conversation (short-term)
const res = await agent.generate("Remind me what food I like — I told you last week.", {
  memory: { resource: "user-123", thread: "chat-456" },
});
console.log(res.text);
```

### 7.3 Adding a tool (the agent's "hands")
```typescript
import { createTool } from "@mastra/core/tools";
import { z } from "zod";

const weatherTool = createTool({
  id: "get-weather",
  description: "Get current weather for a city",
  inputSchema: z.object({ city: z.string() }),
  execute: async ({ context }) => {
    // call a real weather API here
    return { tempC: 22, city: context.city };
  },
});
// then: new Agent({ ..., tools: { weatherTool } })
```

> ⚠️ **Gotcha the docs stress:** tools MUST be created with `createTool()`. Plain object "tools" silently fail to execute.

---

## 8. Use cases

| Use case | Which Mastra memory does the work | Paper connection |
|---|---|---|
| **Customer support bot** — remembers plan tier, past tickets, preferences | Working memory (facts) + semantic recall (past chats), `resource`-scoped | RQ1 conversational QA; hybrid systems win |
| **Personal assistant / companion** — remembers name, diet, goals | Working memory (structured schema) | RQ3 "current valid state" |
| **Coding copilot** — recalls project conventions & earlier decisions | Semantic recall over past sessions + working memory | RQ4 long-horizon |
| **Long research agent** — accumulates findings over many steps | Observational memory (consolidation) + semantic recall | RQ4 stability, F9 consolidation |
| **Multi-step workflow automation** — must recall intermediate state | Message history + Workflows for control | DB-Bench / procedural memory |
| **Multi-tenant SaaS** — per-user isolated memory | `resource`/`thread` scoping + metadata `filter` | Temporal axis; workload alignment |

---

## 9. Mastra vs other frameworks

A senior may ask "why Mastra and not X?" Honest positioning:

| Framework | Language | Niche |
|---|---|---|
| **Mastra** | **TypeScript** | JS/web devs; agents next to your web app; batteries-included memory/RAG/evals |
| LangChain / LangGraph | Python (JS port exists) | The most mature/largest ecosystem; can be heavy |
| LlamaIndex | Python (JS port) | RAG/data-indexing focus |
| CrewAI / AutoGen | Python | Multi-agent orchestration |
| Vercel AI SDK | TypeScript | Lower-level LLM/UI plumbing (Mastra builds on the AI SDK's model interface) |

> Mastra's differentiator is **"TypeScript-native + integrated memory/workflows/evals in one framework,"** not that it invents new memory science. The *science* is what your paper covers.

---

## 10. Strengths & honest limitations

**Strengths**
- Batteries-included: memory, tools, workflows, RAG, evals in one place.
- TypeScript-native — fits web codebases; strong typing via Zod.
- Pluggable everything: 17+ vector stores, multiple embedders, many deploy targets.
- Memory is genuinely a first-class citizen (rare among frameworks).

**Limitations (be ready to name these)**
- **No native knowledge-graph / temporal-graph memory.** Semantic recall is vector-similarity based — so it inherits the paper's RQ2/RQ3 weakness on *old* and *changed* facts. (You mitigate with Working Memory, but it's not the same as Zep/Cognee's temporal graph.)
- **Younger & smaller ecosystem** than LangChain; APIs evolve (there's already a v0.x vs current split).
- **Memory adds latency** (embedding + vector query) — off by default for a reason; you pay per recall (the paper's RQ5 cost point).
- **TypeScript-only** — not for Python-first teams.
- Like *every* system in the paper: **no single config is best for all workloads** — you must tune it.

---

## 11. What to understand & conclusions to draw

If asked *"what's the big-picture takeaway connecting Mastra and the paper?"*:

1. **Theory ↔ practice.** The paper *classifies and evaluates* memory architectures; Mastra is a *working framework* built from the same 4 modules (R/S/Q/U). Studying one makes you better at the other.
2. **Mastra is a "Multi-Paradigm Hybrid"** in the paper's taxonomy — history + structured working memory + vector recall + background consolidation.
3. **Mastra's design choices are exactly the trade-offs the paper measures** — e.g. its semantic recall is dense KNN, which the paper shows weakens on distant/changed evidence; Mastra answers that with Working Memory for current facts.
4. **The paper's findings are Mastra's tuning guide** — keep content raw-ish, consolidate conservatively, retrieve broadly, keep maintenance local, and *enable only the memory your workload needs*.
5. **Neither claims a silver bullet.** The paper's verdict ("we're not fully ready for an agent-native memory system") and Mastra's honest limits agree: memory design is about **matching structure to your workload's bottleneck** — and Mastra is a practical place to make that choice via config.

---

## 12. Glossary (Mastra-specific)

| Term | Meaning |
|---|---|
| **Agent** | An LLM + instructions + tools + memory that reasons and iterates to a result. |
| **Tool** | A typed function (`createTool()`) the agent can call to act (API, DB, code). |
| **Workflow** | A graph of predetermined steps (`.then()/.branch()/.parallel()`) for deterministic processes. |
| **Memory** | Mastra's system for persistent recall across turns/sessions. |
| **Message History** | The last N raw messages kept in context (`lastMessages`). |
| **Working Memory** | Persistent structured "always-known" facts about a user (template or Zod schema). |
| **Semantic Recall** | RAG-style vector search over past messages by meaning (`topK`, `messageRange`). |
| **Observational Memory** | Background agents compressing old messages into a dense observation log. |
| **Memory Processors** | Components that trim/filter memory to fit the context window. |
| **resource** | The user/entity ID — long-term, cross-conversation memory scope. |
| **thread** | A single conversation ID — short-term, isolated memory scope. |
| **Embedder** | Model that turns text into vectors (OpenAI, Gemini, or local FastEmbed). |
| **Vector store** | DB for similarity search (LibSQL, Postgres, Pinecone, Qdrant, …). |
| **Zod** | TypeScript schema library used to type tool inputs & memory schemas. |
| **RAG** | Retrieval-Augmented Generation — grounding answers in retrieved documents. |
| **Evals / Scorers** | Automated grading of agent output (rule-based & model-graded). |

---

## 13. Questions your seniors may ask

**Q: What is Mastra in one sentence?**
> An open-source, TypeScript framework (by the Gatsby team) for building AI agents — with agents, tools, workflows, memory, RAG, and evals built in.

**Q: How does it relate to the memory paper we read?**
> The paper is the theory that decomposes memory into 4 modules (Representation, Extraction, Retrieval, Maintenance) and evaluates systems; Mastra is a real framework whose memory is built from those same 4 modules. Mastra falls in the paper's "Multi-Paradigm Hybrid" family.

**Q: What memory types does Mastra offer?**
> Message history (recent raw), working memory (structured always-known facts), semantic recall (vector search of old messages), and observational memory (background consolidation) — plus memory processors for trimming.

**Q: How does Mastra handle a fact that *changes* (the paper's RQ3)?**
> Best via **Working Memory**, which is overwritten in place (merge/replace semantics), keeping the current valid state. Its semantic recall is similarity-based and, like the paper warns, weaker at distinguishing stale vs updated facts — so current facts belong in working memory, not recall.

**Q: What's Mastra's biggest weakness vs Zep/Cognee?**
> No native temporal knowledge graph. Its retrieval is dense vector KNN + metadata filters, which the paper shows degrades on old/scattered evidence. Great for conversational QA; not ideal where deep relational/temporal reasoning dominates.

**Q: When would you use a Workflow instead of an Agent?**
> When the steps are known and you want determinism/control; use an Agent for open-ended tasks where the LLM decides the path. Real apps combine both.

**Q: Does memory cost anything?**
> Yes — semantic recall adds latency (embedding + vector query), which is why it's off by default. This is the paper's RQ5 cost/latency trade-off in practice.

**Q: Why TypeScript?**
> To serve web/JavaScript developers so agents live in the same stack as their app — versus the mostly Python competition (LangChain, LlamaIndex, CrewAI).

**Q: Is it production-ready / who's behind it?**
> Open source (Apache 2.0), built by the Gatsby founders, YC-backed with ~$13M seed. Younger ecosystem than LangChain and evolving APIs, so pin versions and watch for changes.

---

### Sources
- Mastra official site — https://mastra.ai
- Memory overview — https://mastra.ai/docs/memory/overview
- Working memory — https://mastra.ai/docs/memory/working-memory
- Semantic recall — https://mastra.ai/docs/memory/semantic-recall
- Agents overview — https://mastra.ai/docs/agents/overview
- Agent memory article — https://mastra.ai/articles/agent-memory
- GitHub — https://github.com/mastra-ai/mastra
- Founders / background (YC) — https://www.ycombinator.com/companies/mastra

*Companion document to [`README.md`](./README.md) (the paper study guide). For exact, current Mastra API details, always check the official docs — the framework evolves.*
