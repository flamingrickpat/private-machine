# Images in records

## Summary

A record can contain images.
The record text holds a tag, `[image:<id>]`, at the position of the image.
Record metadata carries the image, its provenance and an optional written description.
SQLite stores the bytes once per content ID in `media`.
In a prompt, the tag becomes the real image or its alt text.
The real image is the normal case. The alt text is the fallback.
Memory can search the pixels and the surrounding words separately.

Parent: [experienced memory](experienced-memory.md).
Related: [web chat](web-chat.md), [character import and reconsolidation](character-import.md), [Minecraft actor](minecraft-actor.md), and [Python chat and agent context](llm-context.md).
Code: [`pm.records.media`][], [`pm.llm.multimodal`][], and [`pm.memory.media_alt`][].

## Record shape

[`attach_images`][pm.records.media.attach_images] writes a [`RecordMedia`][pm.records.media.RecordMedia] document into `metadata["media"]`.
It returns the tags. The caller appends them to the content, one per line ([`with_tags`][pm.records.media.with_tags]).
[`record_media`][pm.records.media.record_media] is the typed read. Other code does not read the raw key.

```yaml
content: "what is this?\n[image:img-c9e20a953f976a81]"
metadata:
  media:
    schema_id: pm.record-media.v1
    images:
      - id: img-c9e20a953f976a81
        media_type: image/webp
        data_b64: "<base64 of the decoded bytes>"
        sha256: "<SHA-256 of the decoded bytes>"
        size_bytes: 4782
        width: 268
        height: 260
        alt_text: "A grey cat ..."
        alt_text_source: model        # model, user, or tool
        provenance:
          source: user_upload         # user_upload, tool, or import
          run_id: ""
          artifact_path: spoingus.webp
          server: ""                  # MCP server of a tool image
          tool: ""                    # MCP tool of a tool image
          created_at: "2026-10-19T07:19:30+00:00"
```

[`image_from_bytes`][pm.records.media.image_from_bytes] creates a [`RecordImage`][pm.records.media.RecordImage]:

- The magic bytes set the MIME type: PNG, JPEG, WebP, or GIF. A supplied type that disagrees raises `ValueError`.
- It computes the digest and the size of the decoded bytes.
- It reads the width and height from the file header, without an image library. An unusual header gives `None`.
- Data above `MEDIA_MAX_IMAGE_BYTES` and data that is not an image raise `ValueError`.

## The tag and its resolution

The image id is content addressed: `img-` and the first 16 hex digits of the SHA-256.
The same bytes therefore have the same id in every record.
A tag needs no record id, so it travels unchanged through every renderer: the story prefix, dialogue transcripts, shard tails, and summaries.

The application installs one media lookup per process ([`install_media_lookup`][pm.records.media.install_media_lookup]).
`build_app` installs a [`MediaLibrary`][pm.memory.media_alt.MediaLibrary] over its memory store and its stage model.
[`MemoryStore.find_image`][pm.memory.store.MemoryStore.find_image] returns the image from the newest accepted record that holds the id.
A tag that no record holds reads `[image: unavailable]`.
The web chat rejects user text that contains a tag, so a user cannot point at the image of another record.

## Alt text

[`complete_alt_text`][pm.memory.media_alt.complete_alt_text] asks the multimodal model for each image without alt text.
The call shows the image itself, through the normal chat client.
The prompt (`pm/memory/media_alt.yaml`) is unconscious and neutral: "Describe what the image shows", in one or two sentences, with the readable text of the image at the end.
Empty, too long (`ALT_TEXT_MAX_CHARS`), or tagged output gets a repair turn.
Provider errors repeat the call. After `ALT_TEXT_ATTEMPTS` calls, the last error propagates.

[`MemoryStore.annotate_alt_text`][pm.memory.store.MemoryStore.annotate_alt_text] stores the result with `alt_text_source="model"` in every record that holds the image, and saves the checkpoint.
The alt text is derived data, like an embedding, so the record revision stays the same.
Open write batches stay valid. A later replacement from an older view keeps the newer alt text (`merge_alt_text` in `commit`).

### Where it runs

Ordinary text embedding can ask the installed media lookup to complete a missing description.
[`embedding_text`][pm.memory.embeddings.embedding_text] substitutes descriptions for tags.
A live camera record uses its direction or a neutral label for the text vector.
It can enter memory without waiting for a model to describe it.

## Finding a picture from words

The configured encoder must accept both text and pictures in one vector space.
On first use of a profile, PM checks text quality and sends two different color swatches to check image support.
The original picture stays in memory. An embedding request uses a preview up to 1,024 pixels on its longer edge.
`media_embeddings` stores a separate FP16 vector per encoder profile and content ID.
Each occurrence retains its own clock, scope and record ID, even when two occurrences share a vector.

The companion indexes committed pictures in the background. Restarting discovers any missing vectors.
The latest eligible body picture can already appear while its embedding is pending.
Historical search uses the reply planner's existing text query and measures cosine similarity against the permitted pictures.
The planner ranks up to 48 candidates for average-linkage clustering. It scores cuts of the cosine distance matrix by silhouette.
When the current picture and the best historical match are farther apart than a typical pair, the cut must keep them separate.
Recall keeps one picture per group. A reserved view already represents its group.
Two distinct reserved views survive even when they belong to the same group.

## Prompt encoding

The renderer resolves tags **before** it measures a prompt. `resolve_turns` in [`pm.llm.multimodal`][] places each chosen picture in a user turn.
A tag in the assistant transcript refers back to the picture in the preceding user turn.
A repeated reference to the same image costs no extra pixels.
If there is no suitable user turn, the image stays a written description.
The final [`encode_messages`][pm.llm.multimodal.encode_messages] step rejects unresolved tags.

### Story and Assistant allowances

Each writer fits its actual turns with `ImageBudget` in `pm/context_render/images.py`.
It reserves space for the [cycle and writer views](#visual-observations), then fits current uploads and other evidence.
Current uploads share the allowance so that a large first picture leaves room for the others.
The whole request can include up to eight distinct pictures.
Story normally shares five percent of its input allowance across up to four tool pictures.
The unused space remains available to text. When the partner supplies pictures, Story prioritizes them and uses the larger upload allowance.
That allowance and the Assistant allowance are the smaller of 4,096 tokens and a quarter of the input after reserves.
Assistant accepts up to two additional tool pictures alongside its reserved views.

Pillow keeps the aspect ratio and limits the longer edge to 768 pixels.
The writer can try 512, 384 and 256 pixels when context is tight.
It uses the dimensions of the displayed bytes. Each started 28 by 28 pixel patch costs one estimated token, with a minimum of 100 tokens per picture.
The normal 1.5 safety factor applies to both text and pictures.

| Stored dimensions | Largest displayed dimensions | Estimated visual tokens with margin |
| --- | --- | ---: |
| 640 by 480 | 640 by 480 | 621 |
| 1920 by 1080 | 768 by 432 | 672 |
| 3840 by 2160 | 768 by 432 | 672 |
| 3840 by 2160 in a tight prompt | 256 by 144 | 150 |

The bytes accepted by memory stay unchanged. A prompt preview has its own digest and a link to the stored image.
If an optional picture cannot fit even at the smallest size, the writer receives a labeled written description when one is available.
The two reserved views may exceed the usual visual share by the cost of their smallest previews.
The writer trims optional text and checks the actual attachments before sending. If required content alone exceeds the input ceiling, fitting fails.
The system instruction changes with the actual attachments on each call, including after a tool returns.
With pictures the speaker can describe visible details. With text alone the speaker can report descriptions and memories without claiming direct sight.
The claim reviewer receives the displayed bytes and written fallback evidence. A review cannot silently replace a preview with a full-size original.

### Agent sessions

pm-coder sessions (agent codelets, the Minecraft actor) send their prompts through the pm-coder model client, not through `ChatClient`.
The agent-codelet prompt therefore replaces each tag with its alt text (`codelet_agent.prompt_text`).
pm-coder has its own image path: its `read` tool attaches image files, and MCP tool results can return image blocks.
It keeps the newest images with its own watermark rule (`IMAGE_HIGH_WATER` 32, `IMAGE_LOW_WATER` 8).
That history is separate from record prompts, so the two rules do not interact.

## Memory consolidation

Reconsolidation (summaries, facts, narratives) renders every tag as alt text, never as an image.
[`feature_line`][pm.memory.reconsolidation.story.feature_line] resolves tags through `store.find_image`.
`reconsolidate` first runs `complete_alt_text` for every image in the story features, so no "no description yet" enters memory.
A user's cat photo then reads: `Jesse says: "what is this? [image: A grey cat ...]"`.
The artifact workflow `memory_consolidation` creates records from run files and calls no model. Its image tags get alt text when the records are embedded.

## Web chat images

The composer has an attach button, paste from the clipboard, and drag-and-drop.
Each image shows a preview chip with a remove button. A message can hold up to six images and no text.
The browser sends a proportional PNG preview for files over 5 MiB. The stored image in that case is the upload preview.
`POST /api/messages` carries the images as [`PostImage`][pm.app.web_chat.PostImage] (`media_type`, `data_b64`, `name`).
`UserInputProxy.submit(text, speaker=..., images=[...])` attaches them to the Dialogue feature and appends the tags.
See [web chat](web-chat.md) for the history and media routes.

## Visual observations

A body can supply a `BodyEpisodeRecord` or a world-event feature with ordinary record media.
The producer attaches the image, puts the tag next to its caption and records when the observation was made.
The speaker needs no knowledge of the producer's service or file format.
A camera connected to a robot and an uploaded picture use the same tag resolver.

A completed task pins a record from its own run, instruction revision, execution epoch and scope.
At main intake, every workspace shard receives the same `latest_screenshot` reference from the cycle's own memory snapshot.
It holds a record ID, revision and image ID. Ordinary attention can still select other pictures.
The [capture selector][pm.memory.observations.latest_screenshot] compares original tool pictures from
both direct camera checks and workflow observations in the connected session. A later task report
can describe the same picture without moving its capture time forward.
A fast turn refreshes the conversation while preserving the previous main cycle's picture.
The main story prefix includes the cycle preview. Fast choice and routing add the latest distinct preview from their own snapshot.
These previews use a 384-pixel maximum edge and carry the original capture time.
At writer preparation the fast path checks the live camera again. Only the additional authorized camera record can extend the choice's evidence this way.
The writer checks the session and scope, keeps both distinct frames and shows identical pixels once. Retries reuse this selection.

`BODY_ACTIVE_MINUTES` in `pm/shard_constants.py` reserves pictures for 60 world minutes after the last visible body activity in the connected session.
At five times normal speed that is 12 real minutes.
`BODY_VISION_MINUTES` limits present-tense claims to five world minutes. A change of viewpoint ends that permission sooner.
For example, after a turn the writer can still describe a tree seen in the cycle picture without claiming the tree is in front of the camera now.
An older frame can still answer a question through semantic retrieval.
Older callers without a visual plan can use a selected record or a matching view from the preceding 24 hours.
Story places the picture in a dated user turn with the source record ID. A later report cannot renew the time of a capture.
A still establishes what was visible then. Motion requires additional evidence.

A live observation service is optional. Its read-only tool returns the proposed knoxel privately.
The writer can use its tags immediately. Publication stores the latest successful observation with the utterance and publishes only the speech.
A companion with no connected body can still discuss uploaded pictures and eligible memories.

The [Minecraft actor](minecraft-actor.md) is one producer. It records camera receipts in its tool journal.
The managed workflow publishes each authorized capture through `pm/runs/visual_observation.py` during the task.
The publisher checks the run, file path, hash and dispatch authority.
Final consolidation can attach older archived pictures that were never published during execution.
Dialogue only reads ordinary memory records.

## Limits

- One process holds one media lookup. A second `build_app` in the same process replaces it.
- `find_image` scans the records that hold media. It runs only for tags, but a store with many images makes it slower.
- A consumer that needs a missing description can incur an additional model call.
- The local estimate depends on resolution. Provider usage after inference is authoritative.
- Audio and video are not record media yet.
