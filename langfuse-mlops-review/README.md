# Langfuse: A Practical MLOps Review

## 1. Executive summary

Langfuse is an open-source (MIT-licensed) LLM engineering platform for observing, evaluating and improving applications built on large language models, such as chatbots, retrieval-augmented generation (RAG) systems and agents. It records each request as a trace of nested steps (retrieval, prompts, model calls, tool calls) with their inputs, outputs, latency, token usage and cost. On top of these traces it adds evaluations (LLM-as-a-judge, user feedback, human annotation), datasets for regression testing, and versioned prompt management. Teams can use the managed Langfuse Cloud or self-host it with Docker or Kubernetes. Its main value is making non-deterministic LLM behaviour visible and measurable, so teams can debug failures, control cost and ship changes with evidence. It suits AI engineers, ML and platform teams, and product teams running LLM features in production.

## 2. Problem and MLOps role

Classic software and classic ML have mature tooling: unit tests, a single accuracy metric, and monitoring dashboards. LLM applications break several of these assumptions:

- **Non-deterministic, open-ended output.** The same input can produce different answers, and quality is judged on free text rather than a single correct label.
- **Many steps behind one answer.** A RAG or agent request can pass through query rewriting, retrieval, several model calls, tool calls and guardrails. When the final answer is wrong, it is not obvious which step failed.
- **Hidden cost and latency.** Every model call costs tokens and adds delay, and these add up quickly in multi-step agents.
- **Prompts are code without version control.** Prompts change behaviour as much as code does, but they often live as strings scattered across the codebase.
- **Silent drift.** Behaviour can change when the provider updates a model, the document collection changes, or users start asking new kinds of questions.

Standard logging and application monitoring tools see HTTP requests and errors, but not the prompt, the retrieved context, or whether the answer was correct. Langfuse fills this gap as an observability and evaluation layer built specifically for LLM applications. It runs alongside the application: the SDK sends data in the background, so it does not sit in the path of model calls.

| Lifecycle stage | How Langfuse supports it |
|---|---|
| Development and experimentation | Traces of every run while building; a playground to try prompts and models; side-by-side comparison of prompt versions |
| Evaluation | Datasets of test inputs with expected outputs; experiment runs over a dataset; scores from LLM-as-a-judge, custom code or human annotation queues |
| Deployment | Versioned prompts with labels such as `production` and `staging`, fetched at runtime, so a prompt can be changed or rolled back without redeploying code |
| Monitoring | Production traces and dashboards for cost, latency, token usage and quality scores, filterable by user, session, model or release |
| Feedback and improvement | User feedback attached to traces; failing production traces added to datasets so they become regression tests |
| Governance | An audit trail of each answer (input, retrieved context, model, output); self-hosting keeps data on the team's own infrastructure; masking of sensitive data; access control |

Langfuse does not train models, run data pipelines or serve models. It complements tools such as MLflow (experiment tracking and model registry), Airflow (orchestration) and the team's serving stack, and covers the LLM-specific part of the lifecycle that those tools were not designed for.

## 3. How it works in practice

**Architecture.** An application sends trace data through the Langfuse SDK (Python or JavaScript/TypeScript, built on OpenTelemetry) or through a ready-made integration for frameworks such as OpenAI, LangChain, LlamaIndex or CrewAI. The SDK batches the data and sends it in the background to the Langfuse server, which stores it and serves the web UI and an API. Teams use Langfuse Cloud or self-host the same open-source server; a self-hosted deployment runs a web container and a worker container with PostgreSQL, ClickHouse, Redis and S3-compatible object storage.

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

**Data model.** A *trace* is one request, such as one user question. It contains nested *observations*: spans for steps, *generations* for model calls (with model name, tokens and cost), and specialised types such as agent, tool, retriever, embedding and guardrail. Traces can be grouped into *sessions* (one conversation or one evaluation run), and *scores* attach quality judgements to a trace or observation.

**Basic workflow.**

1. Create a project in Langfuse and copy its public and secret API keys into the application's environment.
2. Instrument the application: turn on a framework integration and add custom observations for the steps it does not see.
3. Run the application and open traces in the UI to inspect inputs, outputs, latency, tokens and cost of each step.
4. Build a dataset of test questions and run experiments on it; score the results with LLM-as-a-judge, code checks or human review.
5. Move prompts into Langfuse prompt management, and monitor production quality, cost and latency on dashboards.

**Code example.** The following is simplified from my Homework 4 project, an agentic RAG assistant built with CrewAI, ChromaDB and OpenAI. Two OpenInference instrumentors capture every agent, tool and OpenAI call automatically, and the code adds a root trace for each question and a custom observation for the retrieval step:

```python
import os
from langfuse import Langfuse, propagate_attributes
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor

langfuse = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    base_url="https://us.cloud.langfuse.com",
    release="0.1.0",
)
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

**Result in the UI.** The screenshot below shows one real trace from that project. The left panel is the trace tree: the root `rag-question`, the CrewAI crew, the Knowledge Retriever agent with its `search_knowledge_base` tool, the `retrieve` step and its embedding call, the Answer Writer and Verifier agent, and the `citation-guardrail` check. The right panel shows the selected `gpt-4o-mini` generation: 2.51 s, about 2k tokens, $0.000265, and the exact prompt the agent received. The whole request took 4.85 s and about 3k tokens.

![A Langfuse trace of one question in the Homework 4 agentic RAG assistant](images/langfuse-trace.png)

## 4. Strengths and limitations

**Strengths**

- **Open source and self-hostable.** The core is MIT-licensed, so a team can keep all prompts and outputs on its own infrastructure and avoid vendor lock-in. Langfuse Cloud is there for teams that do not want to run it.
- **Framework-agnostic.** Because the SDK is built on OpenTelemetry, Langfuse works with LangChain, LlamaIndex, CrewAI, the OpenAI SDK and plain Python code alike. A team can change framework without changing its observability tool.
- **One place for the LLM lifecycle.** Traces, evaluation scores, datasets and prompt versions are linked together, so a bad score leads straight to the trace and the prompt version that caused it.
- **Cost and latency per step.** Token usage and cost are calculated for each model call, which shows exactly which agent or step is slow or expensive.
- **Automation-friendly.** The public API and SDKs let teams run dataset experiments in CI and export traces, as I did for the Homework 4 evaluation report.

**Limitations and trade-offs**

- **Self-hosting is real infrastructure work.** A production deployment needs PostgreSQL, ClickHouse, Redis and object storage, plus upgrades, backups and scaling.
- **Instrumentation takes thought.** Integrations capture a lot automatically, but custom steps (retrieval, guardrails) need code, and traces get noisy without naming conventions.
- **It measures quality but does not define it.** Evaluators must be designed and checked against human judgement, and LLM-as-a-judge adds cost and its own biases.
- **Not a full operations monitor.** It does not replace infrastructure monitoring and alerting tools such as Prometheus, Grafana or Datadog.
- **A fast-moving product.** SDK major versions have changed the API (the v3 SDK was rewritten on OpenTelemetry), and the roadmap now sits with ClickHouse after the January 2026 acquisition.

**Prerequisites:** API keys and network access to Langfuse Cloud, or Docker or Kubernetes skills to self-host; and a team agreement on what to trace, which metadata to attach (user, session, release) and how to score quality.

**Operational risks**

- **Sensitive data in traces.** Prompts and outputs can contain personal data or secrets. Teams should mask sensitive fields, choose the data region (EU or US cloud) or self-host, and set retention rules.
- **Lost data in short-lived processes.** The SDK sends data in the background, so scripts and serverless functions must call `flush()` before exiting.
- **Observability must never break the app.** In Homework 4, the app falls back to a no-op tracer when Langfuse keys are missing or rejected, so users still get answers.
- **Volume and cost.** Cloud pricing grows with the number of traced events; high-traffic systems may need sampling.

## 5. Practical example

<!-- TODO: agentic RAG use case from Homework 4; comparison with LangSmith (LangChain's platform). -->

## 6. Conclusion

<!-- TODO: when to recommend it and when not. -->

## References

<!-- TODO: [Source title], [author or organization], [link], [access date] -->

## Disclosure

<!-- TODO: AI assistance statement. -->
