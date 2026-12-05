# Langfuse: A Practical MLOps Review

## 1. Executive summary

Langfuse is an open-source (MIT-licensed) LLM engineering platform for observing, evaluating and improving applications built on large language models, such as chatbots, retrieval-augmented generation (RAG) systems and agents. It records each request as a trace of nested steps (retrieval, prompts, model calls, tool calls) with their inputs, outputs, latency, token usage and cost. On top of these traces it adds evaluations (LLM-as-a-judge, user feedback, human annotation), datasets for regression testing, and versioned prompt management. Teams can use the managed Langfuse Cloud or self-host it with Docker or Kubernetes. Its main value is making non-deterministic LLM behaviour visible and measurable, so teams can debug failures, control cost and ship changes with evidence. It suits AI engineers, ML and platform teams, and product teams running LLM features in production.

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

**Architecture.** The application sends data through the Langfuse SDK (Python or TypeScript, built on OpenTelemetry) or a ready-made integration for OpenAI, LangChain, LlamaIndex, CrewAI and others. The SDK batches it and sends it in the background to the Langfuse server, which stores it and serves the web UI and API. The server is available as Langfuse Cloud or self-hosted: web and worker containers with PostgreSQL, ClickHouse, Redis and S3-compatible storage.

```mermaid
flowchart LR
    subgraph App["LLM application"]
        code["App code: RAG, agents, tools"]
        sdk["Langfuse SDK and integrations"]
        code --> sdk
    end
    subgraph LF["Langfuse server: Cloud or self-hosted"]
        api["Ingestion API"]
        store[("PostgreSQL, ClickHouse, object storage")]
        ui["Web UI and public API"]
        api --> store --> ui
    end
    sdk -- "traces, async" --> api
    ui -- "versioned prompts" --> code
    ui --> eval["Evaluations: LLM-as-a-judge, annotation, user feedback"]
    eval -- "scores" --> store
```

**Data model.** A *trace* is one request. It contains nested *observations*: spans for steps, *generations* for model calls (model, tokens, cost), and types such as agent, tool, retriever and guardrail. *Sessions* group traces (a conversation or an evaluation run), and *scores* attach quality judgements.

**Basic workflow:** (1) create a project and put its API keys in the app's environment; (2) turn on a framework integration and add observations for custom steps; (3) inspect traces in the UI; (4) build a dataset and score experiments on it; (5) manage prompts in Langfuse and monitor production on dashboards.

**Code example,** simplified from my Homework 4 agentic RAG assistant (CrewAI, ChromaDB, OpenAI). Two OpenInference instrumentors capture agents, tools and OpenAI calls automatically; the code adds a root trace per question and a retrieval observation:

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

**Limitations and trade-offs**

- **Self-hosting is real infrastructure work:** four data services to run, upgrade, back up and scale.
- **Instrumentation takes thought:** custom steps need code, and traces get noisy without naming conventions.
- **It measures quality but does not define it:** evaluators must be checked against human judgement; LLM-as-a-judge adds cost and bias.
- **Not a full operations monitor:** it does not replace Prometheus, Grafana or Datadog for infrastructure and alerting.
- **Fast-moving:** SDK major versions have changed the API, and the roadmap now sits with ClickHouse.

**Prerequisites:** API keys for Langfuse Cloud, or Docker/Kubernetes skills to self-host, and a team agreement on what to trace and how to score quality.

**Operational risks:** prompts and outputs may contain personal data or secrets (mask fields, pick the EU or US region or self-host, set retention); short-lived scripts lose data unless they call `flush()`; tracing failures must not break the app (in Homework 4 the app falls back to a no-op tracer); and cloud cost grows with traffic, so busy systems may need sampling.

## 5. Practical example

<!-- TODO: agentic RAG use case from Homework 4; comparison with LangSmith (LangChain's platform). -->

## 6. Conclusion

<!-- TODO: when to recommend it and when not. -->

## References

<!-- TODO: [Source title], [author or organization], [link], [access date] -->

## Disclosure

<!-- TODO: AI assistance statement. -->
