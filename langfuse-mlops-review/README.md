# Langfuse: A Practical MLOps Review

## 1. Executive summary

Langfuse is an open-source (MIT-licensed) LLM engineering platform for observing, evaluating and improving applications built on large language models, such as chatbots, retrieval-augmented generation (RAG) systems and agents. It records each request as a trace of nested steps (retrieval, prompts, model calls, tool calls) with their inputs, outputs, latency, token usage and cost. On top of these traces it adds evaluations (LLM-as-a-judge, user feedback, human annotation), datasets for regression testing, and versioned prompt management. Teams can use the managed Langfuse Cloud or self-host it with Docker or Kubernetes [1, 2]. Its main value is making non-deterministic LLM behaviour visible and measurable, so teams can debug failures, control cost and ship changes with evidence. It suits AI engineers, ML and platform teams, and product teams running LLM features in production.

## 2. Problem and MLOps role

Classic software and ML have mature tooling: unit tests, an accuracy metric, monitoring dashboards. LLM applications break these assumptions:

- **Open-ended, non-deterministic output:** the same input can give different answers, judged on free text rather than a label.
- **Many steps behind one answer:** retrieval, several model calls, tools and guardrails; when the answer is wrong, the failing step is not obvious.
- **Hidden cost and latency:** every model call costs tokens and time, which add up quickly in agents.
- **Unversioned prompts:** prompts change behaviour as much as code, but often live as scattered strings.
- **Silent drift:** behaviour changes when the provider updates a model, the documents change, or users ask new kinds of questions.

Standard logging sees requests and errors, but not the prompt, the retrieved context or whether the answer was correct. Langfuse fills this gap as an observability and evaluation layer for LLM applications. It runs alongside the application and sends data in the background, outside the path of model calls.

| Lifecycle stage | How Langfuse supports it |
|---|---|
| Development and experimentation | Traces of every run; a playground to try prompts and models |
| Evaluation | Datasets of test inputs and expected outputs; experiments scored by LLM-as-a-judge, code or human annotation |
| Deployment | Versioned prompts with labels such as `production`, fetched at runtime, so a prompt can be changed or rolled back without redeploying |
| Monitoring | Dashboards for cost, latency, tokens and quality scores, by user, session, model or release |
| Feedback and improvement | User feedback on traces; failing production traces added to datasets as regression tests |
| Governance | An audit trail of each answer; self-hosting for data control; masking of sensitive data; access control |

Langfuse does not train, orchestrate or serve models. It complements MLflow, Airflow and the serving stack by covering the LLM-specific part of the lifecycle.

## 3. How it works in practice

**Architecture.** The application sends data through the Langfuse SDK (Python or TypeScript, built on OpenTelemetry) or a ready-made integration for OpenAI, LangChain, LlamaIndex, CrewAI and others. The SDK batches it and sends it in the background to the Langfuse server, which stores it and serves the web UI and API. The server is available as Langfuse Cloud or self-hosted: web and worker containers with PostgreSQL, ClickHouse, Redis and S3-compatible storage [2].

```mermaid
flowchart LR
    app["LLM application<br/>with Langfuse SDK"] -- "traces, async" --> server["Langfuse server<br/>Cloud or self-hosted"]
    server --> ui["Web UI and API:<br/>traces, dashboards"]
    ui --> evals["Evaluations: LLM-as-a-judge,<br/>annotation, user feedback"]
    evals -- "scores" --> server
    server -- "versioned prompts" --> app
```

**Data model.** A *trace* is one request. It contains nested *observations*: spans for steps, *generations* for model calls (model, tokens, cost), and types such as agent, tool, retriever and guardrail. *Sessions* group traces (a conversation or an evaluation run), and *scores* attach quality judgements.

**Basic workflow:** (1) create a project and put its API keys in the app's environment; (2) turn on a framework integration and add observations for custom steps; (3) inspect traces in the UI; (4) build a dataset and score experiments on it; (5) manage prompts in Langfuse and monitor production on dashboards.

**Code example,** simplified from my Homework 4 agentic RAG assistant (CrewAI, ChromaDB, OpenAI). Two OpenInference instrumentors [9] capture agents, tools and OpenAI calls automatically; the code adds a root trace per question and a retrieval observation:

```python
import os
from langfuse import Langfuse, propagate_attributes
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor

langfuse = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    base_url="https://us.cloud.langfuse.com",
    release="0.1.0")
CrewAIInstrumentor().instrument()   # agents, tasks and tools as spans
OpenAIInstrumentor().instrument()   # model calls as generations, with tokens and cost

def answer(question: str, session_id: str):
    with propagate_attributes(session_id=session_id, trace_name="rag-question", tags=["agentic-rag"]):
        with langfuse.start_as_current_observation(
            name="rag-question", as_type="agent", input={"question": question}
        ) as root:
            # in the real app this step runs inside the retriever agent's search tool
            with langfuse.start_as_current_observation(
                name="retrieve", as_type="retriever", input={"query": question, "top_k": 6}
            ) as obs:
                chunks = knowledge_base.query(question, top_k=6)
                obs.update(output=[c.summary() for c in chunks])
            result = crew.kickoff(inputs={"question": question})
            root.update(output=result.pydantic)
    langfuse.flush()  # send buffered data before a short-lived process exits
```

**Result in the UI.** One real trace from that project: on the left, the tree of crew, agents, tool, `retrieve` step, embedding and `citation-guardrail`; on the right, the selected `gpt-4o-mini` generation (2.51 s, about 2k tokens, $0.000265) with the exact prompt. The whole request took 4.85 s and about 3k tokens.

![A Langfuse trace of one question in the Homework 4 agentic RAG assistant](images/langfuse-trace.png)

## 4. Strengths and limitations

**Strengths**

- **Open source and self-hostable:** MIT-licensed core, so data can stay on the team's infrastructure without lock-in.
- **Framework-agnostic:** built on OpenTelemetry, it works with LangChain, LlamaIndex, CrewAI or plain code; changing framework does not mean changing tools.
- **One place for the LLM lifecycle:** traces, scores, datasets and prompt versions are linked, so a bad score leads straight to its trace and prompt.
- **Cost and latency per step:** shows exactly which agent or call is slow or expensive.
- **Automation-friendly:** API and SDKs support CI experiments and trace export, as used for my Homework 4 evaluation report.
- **Widely adopted:** ClickHouse acquired Langfuse in January 2026 and reports 20k+ GitHub stars and use at 19 of the Fortune 50 (vendor figures) [5, 6].

**Limitations and trade-offs**

- **Self-hosting is real infrastructure work:** four data services to run, upgrade, back up and scale.
- **Instrumentation takes thought:** custom steps need code, and traces get noisy without naming conventions.
- **It measures quality but does not define it:** evaluators must be checked against human judgement; LLM-as-a-judge adds cost and bias.
- **Not a full operations monitor:** it does not replace Prometheus, Grafana or Datadog for infrastructure and alerting.
- **Fast-moving:** SDK major versions have changed the API, and the roadmap now depends on ClickHouse.

**Prerequisites:** API keys for Langfuse Cloud, or Docker/Kubernetes skills to self-host, and a team agreement on what to trace and how to score quality.

**Operational risks:** prompts and outputs may contain personal data or secrets (mask fields, pick the EU or US region or self-host, set retention); short-lived scripts lose data unless they call `flush()`; tracing failures must not break the app (in Homework 4 the app falls back to a no-op tracer); and cloud cost grows with traffic, so busy systems may need sampling.

## 5. Practical example

**Use case: choosing a configuration for an agentic RAG assistant.** In Homework 4 [10] I built a knowledge assistant that answers questions from uploaded documents with citations. Every question became a Langfuse trace, and each evaluation run over an 8-question test set was grouped as one Langfuse session, so quality metrics from my evaluation script could be read next to the latency, tokens and cost that Langfuse recorded. I compared four configurations:

| Run (8 questions) | Model | Top-k | Status accuracy | Citation correctness | Median latency | Cost per run |
|---|---|---|---|---|---|---|
| Baseline | gpt-4o-mini | 4 | 0.88 | 0.71 | 3.96 s | $0.0021 |
| Larger model | gpt-4.1 | 4 | 1.00 | 0.76 | 3.01 s | $0.0392 |
| Mid-size model | gpt-4.1-mini | 4 | 1.00 | 0.76 | 3.47 s | $0.0079 |
| More context | gpt-4o-mini | 6 | 1.00 | 0.88 | 4.06 s | $0.0032 |

Retrieving six chunks instead of four with the small model gave the best citation correctness at about one twelfth of the cost of gpt-4.1, for about 0.1 s more latency, so I made `TOP_K=6` the default. The traces made such changes easy to inspect: for example, one multi-part question came back only `partial` with four chunks and fully answered with six, and its trace shows exactly which chunks the agents saw in each run. With only 8 questions the numbers are indicative, but the decision was based on evidence rather than guesswork.

**Comparison with LangSmith.** LangSmith is the observability and evaluation platform made by the company behind LangChain, and one of Langfuse's main competitors. Feature sets are now similar; the main differences are licence, hosting and framework focus [4, 8]:

| | Langfuse | LangSmith |
|---|---|---|
| Licence | Open source (MIT core) | Proprietary platform; open-source client SDKs |
| Self-hosting | Free, with Docker Compose or Kubernetes; a few enterprise features need a licence | Enterprise plan only |
| Framework focus | Framework-agnostic (OpenTelemetry) | Deepest with LangChain and LangGraph; other code via SDK or OpenTelemetry |
| Core features | Tracing, datasets, experiments, LLM-as-a-judge, annotation, prompt management, playground | Same core set, plus tight links to LangGraph development and deployment tools |
| Pricing (cloud) | Free tier, then paid plans that scale with usage | Developer $0 (1 seat), Plus $39 per seat per month, Enterprise custom |

**How each connects to a LangChain app.** LangSmith is built into LangChain, so tracing is switched on with environment variables and no code changes. Langfuse needs one callback handler passed to the chain or LangGraph graph [3, 7]:

```bash
# LangSmith: LangChain traces every run automatically
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<key>
```

```python
# Langfuse: keys come from LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL
from langfuse.langchain import CallbackHandler
answer = chain.invoke({"question": q}, config={"callbacks": [CallbackHandler()]})
```

Both then show the same kind of nested trace of chain steps, retriever calls and model calls. The decision is therefore mostly organisational: a team fully committed to LangChain and LangGraph that is comfortable with a SaaS product gets the smoothest experience from LangSmith. A team that mixes frameworks (my Homework 4 used CrewAI, not LangChain), must keep data on its own servers, or wants to avoid per-seat pricing is better served by Langfuse.

## 6. Conclusion

I would recommend Langfuse to any team that runs LLM features beyond a prototype, such as RAG systems, agents or chatbots, and needs to explain why an answer was wrong, what it cost and whether a change improved quality. It is especially strong when data must stay on the team's own infrastructure, when several frameworks are in use, or when budget rules out per-seat pricing. For an AI engineer, it also teaches skills that transfer to any similar tool: tracing, evaluation datasets and LLM-as-a-judge.

I would not recommend it for classic ML without LLMs, where MLflow and standard monitoring are a better fit; for a team fully standardised on LangChain and LangGraph that prefers a managed product, where LangSmith is smoother; or for a small team that would self-host it without the capacity to operate four data services, which should start on Langfuse Cloud instead.

## References

1. Langfuse documentation, Langfuse, <https://langfuse.com/docs>, accessed December 5, 2026
2. Self-hosting Langfuse, Langfuse, <https://langfuse.com/self-hosting>, accessed December 5, 2026
3. LangChain and LangGraph integration, Langfuse, <https://langfuse.com/integrations/frameworks/langchain>, accessed December 5, 2026
4. Langfuse vs. LangSmith (vendor comparison), Langfuse, <https://langfuse.com/compare/langsmith>, accessed December 5, 2026
5. ClickHouse welcomes Langfuse, ClickHouse, <https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability>, accessed December 5, 2026
6. ClickHouse buys Langfuse as data platforms race to own the AI feedback loop, InfoWorld, <https://www.infoworld.com/article/4118621/clickhouse-buys-langfuse-as-data-platforms-race-to-own-the-ai-feedback-loop.html>, accessed December 5, 2026
7. Trace with LangChain, LangChain (LangSmith documentation), <https://docs.langchain.com/langsmith/trace-with-langchain>, accessed December 5, 2026
8. LangSmith pricing, LangChain, <https://www.langchain.com/pricing>, accessed December 5, 2026
9. OpenInference instrumentation, Arize AI, <https://github.com/Arize-ai/openinference>, accessed December 5, 2026
10. Agentic RAG knowledge assistant (Homework 4), the author, [agentic-rag-mlops](../agentic-rag-mlops/) in this repository: source of the code example, trace screenshot and evaluation results

## Disclosure

I used Claude Code (Anthropic) to help structure the report, draft text, and find and summarise sources. I chose the topic, provided the Homework 4 project and results, reviewed and edited the text, and take responsibility for its accuracy.
