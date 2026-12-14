# Inspect model prompts

Open the character database with the memory inspector and select **Model requests**. Each row contains the request JSON and the latest completed provider response for one request hash. Image references resolve to bytes in the same database.

PM's HTTP client writes the request before sending it. A row with no completion means PM has yet to store a successful response. An immediate repeat in the same conversation requests a new completion and replaces the previous one on success. A later matching request can replay the saved completion when replay is enabled.

When SQLite is busy, the client waits and retries the local write. If the provider has already replied, PM keeps the response in memory during the wait. Lock contention alone never resends the model request.

Native pm-coder sessions manage their own transcripts and tool receipts on disk.

- [HTTP client][pm.llm.http_client.JsonClient]
- [Execution timeline](timeline.md)
