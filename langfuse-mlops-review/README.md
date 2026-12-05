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

<!-- TODO: basic workflow, architecture diagram, code snippet, trace screenshot. -->

## 4. Strengths and limitations

<!-- TODO: advantages, trade-offs, prerequisites, operational risks. -->

## 5. Practical example

<!-- TODO: agentic RAG use case from Homework 4; comparison with LangSmith (LangChain's platform). -->

## 6. Conclusion

<!-- TODO: when to recommend it and when not. -->

## References

<!-- TODO: [Source title], [author or organization], [link], [access date] -->

## Disclosure

<!-- TODO: AI assistance statement. -->
