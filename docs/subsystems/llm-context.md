# Model requests and context

A model needs the character’s immediate situation and relevant memories.
Context preparation fits those inputs into the serving window and reserves room for output.

```mermaid
flowchart LR
    A["Records and instructions"] --> B["Workflow renderer"]
    B --> C["Measured turns and evidence selection"]
    C --> D["Chat client"]
    D --> E["Response and usage receipt"]
    E --> F["Workflow parses the result"]
```

The workflow owns evidence selection and meaning. The model session supplies the
serving limits. The transport encodes the prepared turns and sends them.
For ordinary PM model calls, `pm.llm.workflow_sessions.agent_context`
takes the smaller of the resolved per-slot window and **65,536 tokens**.
The ceiling covers input, protocol and completion together. A workflow can
choose a smaller window. Native pm-coder sessions keep the configured serving
window for their initial task, tool turns and compaction. Embeddings have their
own endpoint capacity.

The renderer first reserves the response and applies the configured input
fraction (80% by default). Tool schemas, protocol tokens and correction space
reduce what remains for instructions and evidence. A mandatory prompt that
exceeds this allowance fails before inference. The ceiling leaves room for
complex tasks. [Public dialogue](public-dialogue.md#complete-prompt-fitting)
uses much smaller allowances for ordinary conversation.

- [Model session][pm.llm.session.ModelSession]
- [Chat transport][pm.llm.activation.ChatClient]
- [Renderer input and output][pm.context_render.prompt.RenderedPrompt]
- [Context planning](context-planning.md)
- [Input triage and the prompt compiler](prompt-compiler.md)
- [Prompt logs](prompt-log.md)
