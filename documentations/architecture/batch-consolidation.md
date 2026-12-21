# Vistui Batch Consolidation System

## Context

Raw messages alone are not ideal long-term memory. The batch consolidation system processes older messages during idle periods and distills them into three structured memory objects:

- **Events** — summaries of contiguous message sequences within a Chat.
- **Topics** — titled, additive running summaries of recurring themes across non-contiguous messages in a ChatGroup: the body only grows (earlier lines stay, new ones are appended); the title can be reworded.
- **Facts** — small snippets of the current state of one thing about the user or world in a ChatGroup (no history: a changed truth fully replaces the fact; two conflicting facts never coexist).

The system is intentionally lazy: it does not need to run after every message. Modern chat context windows handle recent history; Vistui handles long-term memory.

Only the **salience pipeline** is still a standalone batch stage. Embeddings are now computed **synchronously** when a message, event, topic, or fact is created or edited, before the database commit, so there is no separate embedding stage. Salience scoring still runs in batches because it uses the heavier decision model.

## Goals

1. Ensure every message has an embedding and a salience score.
2. Consolidate older messages into richer, more compact memory.
3. Run only during inactivity to avoid interfering with interactive chat.
4. Support pause/resume and graceful shutdown at almost any point.
5. Resume automatically after a server restart without losing work.

## Non-goals

- Real-time memory updates.
- Replaying the whole history after an edit or a deletion: the affected memory is rebuilt
  from the messages that remain, not re-derived from scratch.
- Cross-ChatGroup consolidation.

## Timing and triggers

- The worker starts after `batch_inactivity_seconds` of no message activity (default 1 hour).
- Any new message pauses the worker gracefully: the current LLM sub-task is allowed to finish, but no new sub-task is started.
- A manual trigger endpoint is available for testing (`POST /admin/batch/trigger`).

## Worker design

- **Single worker.** Only one consolidation process runs at a time to avoid LLM rate limits and keep the design simple.
- **In-process scheduler.** APScheduler is embedded in the FastAPI application, using a Postgres `SQLAlchemyJobStore`.
- **Graceful stop.** The worker checks a `should_stop` flag between sub-tasks. If set, it stops before the next step.
- **Resume on restart.** Processing state is persisted in the database. On startup, the scheduler loads pending work and continues.

## Processing state machine

The salience stage is queued by the message column itself — a NULL
`salience_score` is a waiting marker. `embedding` is never a batch-stage marker
anymore: it is written synchronously when the text is written. It can only be
NULL after a failed synchronous embedding call (the transaction rolls back, so the
object is not committed) or immediately after `/admin/reembed` starts, because the
endpoint recomputes all embeddings synchronously before returning. The admin
queue-depth count still treats a NULL `embedding` as backlog for visibility.

A failed round rolls back, the `salience_score` column stays NULL, and the next
round retries for free. The `processing_state` JSONB only carries the LLM
consolidation flags plus retry metadata:

```json
{
  "event": "waiting | processing | done | failed",
  "topic": "waiting | processing | done | failed",
  "fact": "waiting | processing | done | failed",
  "retry_count": 0,
  "last_failure_at": null
}
```

Memory objects carry an independent invalidation marker: `stale_at` on events, topics and
facts. It is set in the same transaction as the write that invalidated the object — deleting a
message, or editing its `full_text` — and cleared by the regeneration stage once the object is
rebuilt. Stale objects are excluded from search, candidate pools and the memory-salience queue.

Rules:

- `salience` runs for all messages, including protected messages.
- A chatgroup with `use_salience` false opts out of salience scoring: its
  messages keep `salience_score = NULL` permanently (nothing is fabricated) and the
  selection query excludes them.
- `event`, `topic`, and `fact` only run for messages outside the protected window (`protected_message_count` most recent messages in a Chat — the protected messages are never added to facts, events or topics). The window size is configured per chatgroup via its config; deployments change the default with the `VISTUI_PROTECTED_MESSAGE_COUNT` setting (10).
- The most recent messages are excluded from consolidation to avoid complications from edits, rerolls, and deletions.
- Older messages are processed first.
- Each pipeline can fail independently; a failed message keeps its waiting flag and
  is retried by later rounds.
- A processing step that exceeds `processing_timeout_seconds` is marked `failed`.
- Any message PATCH carrying `full_text` bumps `edited_at` — the column records when
  the text was last written and is set at creation too. When the new text actually
  differs from the stored one, `salience_score` and the consolidation flags are
  requeued; the new embedding is computed synchronously. `/admin/reembed` (after an
  embedding-model switch) recomputes every embedding synchronously and returns the
  counts of messages/events/topics/facts that were re-embedded.

## Consolidation pipelines

### Salience pipeline

**Scope:** batch (up to `VISTUI_BATCH_SALIENCE_LIMIT` messages per round, 5 by default).

Salience is scored by the **decision model** (an Ollama System One model such as
`d3:4b`, see [llm-provider.md](llm-provider.md)), not by a chat completion:

1. Select the oldest messages with `salience_score IS NULL`
   (up to `VISTUI_BATCH_SALIENCE_LIMIT` per round, 5 by default, oldest first). Chatgroups
   with `use_salience` false are excluded by the query itself: their NULL score is
   permanent and would otherwise clog the queue forever.
2. For each message, one `decide()` call (element per element, like the other batch
   stages): the state carries the chatgroup description plus the single message
   (role, text), and one `score` question named `salience` is asked against the
   chatgroup's `salience_rubric` (2-10 ordered levels, lowest first; 5-level default:
   trivial → critical) with the chatgroup's `salience` instruction template.
3. Normalize the probability-weighted rubric index to `[0, 1]` (divide by the number
   of rubric levels minus one) and store it as `salience_score`.

ChatGroups with `use_salience` false opt out: their messages keep
`salience_score = NULL` (nothing is fabricated), and the search formula passes the
neutral salience (1.0) for them. A failed round rolls back — the column stays NULL and
the next round retries for free.

Events, Topics, and Facts with `salience_score = null` are scored the same way by the
**memory salience stage**: one `decide()` call per object, with the object's
`full_text` as the state entry (up to `VISTUI_BATCH_MEMORY_SALIENCE_LIMIT` objects per
round per model, 32 by default). Objects of opted-out chatgroups keep their NULL score.

### Event pipeline

**Scope:** per Chat.

Events are built incrementally, one message at a time — the model decides the
boundaries, there is no fixed block size:

1. Select the oldest messages with `event = waiting` outside the protected window
   (up to `VISTUI_BATCH_EVENT_MESSAGE_LIMIT` per round, 10 by default).
2. For each message, load the Chat's last event (greatest `end_at`).
3. A Chat without events opens a new event directly — no LLM call is spent on the
   boundary question.
4. Otherwise one `decide()` call against the decision model (task `event_boundary`):
   the state carries the chatgroup description, the last event (summary, time range),
   and the message (role, text, created_at); one `choice` question named `boundary` is
   asked with the chatgroup's `event_boundary` instructions and
   `event_boundary_criteria` (extend / new / mixed by default). The highest-probability
   criterion wins.
5. Apply the decision:
   - **new** — create a new event from the message alone (embedding computed
     synchronously; salience queued for the batch salience stage).
   - **extend** — the message joins the last event: its summary is rebuilt from the
     full member list through the `event_summary` prompt, the time range grows,
     `edited_at` is bumped, the event is re-embedded synchronously, and its
     `salience_score` is cleared for regeneration.
   - **mixed** — the message spans the boundary: it concludes the last event (rewritten
     including it, like extend) and opens the next one; the message is linked to both.
6. Link the message to every event it belongs to, mark it `event = done`.

Summaries are always rebuilt from the event's full member message list — never from
the previous summary — so they cannot drift from the sources. Event spans are
unbounded: an event grows as long as the boundary decisions say "extend", and a
round may create many events or none at all.

### Topic pipeline

**Scope:** per ChatGroup.

The topic pipeline uses one LLM call per message.

A topic is a short title followed by the additive running summary of one recurring theme:
updates return the complete new text — the body only grows (earlier lines kept, new ones
appended; the title can be reworded) — so the theme's evolution stays visible inside it.

1. Select the oldest unprocessed message (`topic = waiting`) outside the protected window.
2. Search existing Topics in the ChatGroup by embedding similarity (the same retrieval ranking logic as interactive retrieval). If the message is not embedded yet, no existing topics are offered and the LLM can only create new ones.
3. Send the message and the top matching topics to the `topic_candidate` LLM prompt. The
   rendered prompt introduces both participants by name (chatgroup config
   `user_name`/`assistant_name`, generic fallbacks when unset) and attributes the new
   message to its speaker (`Name (role)`).
4. The LLM returns a list of actions: create a new topic, update an existing topic with its
   complete new text (the body only grows: earlier lines kept, new ones appended; the title
   can be reworded), or skip a topic.

Apply each action:

- **create** — create the Topic, compute its embedding synchronously, link the current
  message to it, and leave `salience_score` as `null` for the salience stage.
- **update** — rewrite the topic text in place, re-embed it synchronously, link the
  current message to it, and clear `salience_score` to `null`.
- **skip** — do nothing.

Mark the message as `topic = done`.

### Fact pipeline

**Scope:** per ChatGroup.

The fact pipeline uses one LLM call per message. A fact is a short title followed by a small
body describing the current state of one thing. The body holds no history — when the truth
changes it is fully replaced (the title can be reworded), and two conflicting facts never
coexist (earlier states remain visible in events and topics). Protected messages are never
added to facts until they age out of the window. A fact itself is never protected from
updates: once the updating message is outside the window, the fact can be rewritten in place.

1. Select the oldest unprocessed message (`fact = waiting`) outside the protected window.
2. Search existing Facts in the ChatGroup by embedding similarity.
3. Send the message and the top matching facts to the `fact_candidate` LLM prompt. The
   rendered prompt introduces both participants by name and attributes the new message to
   its speaker (`Name (role)`), like the topic candidate prompt.
4. The LLM returns a list of actions: create a new fact, update an existing fact with its
   replacement text (the new current state), or skip a fact.

Apply each action:

- **create** — create the Fact, compute its embedding synchronously, link the current
  message to it, and leave `salience_score` as `null` for the salience stage.
- **update** — rewrite the fact text in place, re-embed it synchronously, link the
  current message to it, and clear `salience_score` to `null`.
- **skip** — do nothing.

Mark the message as `fact = done`.

A fact is rewritten in place when the underlying truth changes (e.g., "Mom is sick" → "Mom is on vacation").

### Memory regeneration pipeline

**Scope:** batch, across events, topics and facts.

Deleting a message (any message, not only the newest) or changing its `full_text` invalidates
the memory built from it: an event summary, a topic body or a fact may mention content that no
longer exists or no longer matches the source. The write marks every linked object stale (see
[data-model.md](data-model.md)); this stage rebuilds them from the messages that remain.

1. Select the oldest stale objects of each kind — up to `VISTUI_BATCH_REGENERATION_LIMIT` events,
   then topics, then facts per round (5 by default), one object per transaction.
2. Rebuild the text from the current rows (never from the stale text):

   - **event** — the `event_summary` prompt over all its remaining linked messages. An event
     whose last supporting message is gone is deleted.
   - **topic** — the `topic_rebuild` prompt over all its remaining linked messages, which keeps
     the title and the lines those messages still support and drops the rest. A topic with no
     remaining message, or whose text nothing supports any more, is deleted.
   - **fact** — the `fact_rebuild` prompt over the 3 most recent remaining linked messages (a
     fact states the current truth, so only the latest evidence matters). The model may answer
     `delete` when they no longer support the fact, as is a fact with no remaining message.

3. Rewrite the text, bump `edited_at`, recompute the embedding synchronously, clear
   `salience_score` for the salience stage, and clear `stale_at` — all in the same transaction.
   A failure rolls the transaction back, so the object stays stale and later rounds retry it for
   free.

The `event` pipeline still repairs a stale last event when it extends it: `_rewrite_event`
rebuilds the summary from the full member list and clears the marker. Stale topics and facts are
not offered as candidate pools, so an edited message never appends to outdated text.

## Topic consolidation job

**Scope:** per Topic, in its own transaction and on its own schedule.

The additive-only topic rule lets a recurring theme grow indefinitely. A separate job
(own scheduler job `topic_consolidation_round`, own interval
`VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS`) keeps the corpus narrow: it runs outside
the batch worker rounds, so the slow repair prompts never delay message consolidation.

A topic is eligible when both thresholds are **strictly exceeded**:

- linked messages > `VISTUI_TOPIC_TRIM_LINK_THRESHOLD` (default 20), and
- body lines > `VISTUI_TOPIC_TRIM_LINE_THRESHOLD` (default 20).

Each round takes the oldest `VISTUI_TOPIC_CONSOLIDATION_LIMIT` eligible topics with
`consolidated = FALSE` and processes one topic per transaction. The decision model
picks one action (`topic_consolidation_decision` prompt, chatgroup-customizable
wording). The decision and split-check prompts only ever show a head sample of the
topics (first lines plus a count of the omitted ones) — the exact sizes travel as
numbers — so a small-context decision model never receives a full body:

- **skip** — the topic is fine as it is. Mark the pass complete.
- **trim** — the `topic_trim` prompt rewrites the body keeping only the high-signal
  lines (the only place a topic body shrinks). The embedding is recomputed
  synchronously, the salience is scored synchronously, the links stay untouched, and
  the pass is marked complete.
- **split** — the `topic_split` prompt (speaker attribution applies: participant
  names, message list with ids and `Name (role)` speakers) proposes narrower topics,
  each with the ids of the linked messages that support it. Fewer than two proposals are a skip.
  Each proposal is embedded and checked against the nearest live topics of the same
  ChatGroup (`topic_split_check` prompt, `same_as_N` criteria map to the candidates
  by distance, `distinct` otherwise): a match appends only the genuinely new body
  lines to the matched topic (title kept, duplicate lines dropped, salience cleared
  for the lazy stage) and moves the links there; `distinct` creates a new topic with
  the valid links. Message ids that are not linked to the split original (or not
  parseable UUIDs) are dropped, not failed. The original is then archived: marked
  consolidated, soft-deleted (`deleted_at`), embedding and salience cleared, links
  removed — the row stays for auditable history, but leaves the live corpus. Retired
  topics are excluded from every read path: pipeline candidate pools, salience
  scoring, search results and the API (retrieve, listings).

A completed pass sets `consolidated = TRUE` and `consolidated_at`. The flag is a
requeue marker: the topic pipelines and the topic API reset it to `FALSE` on an
update (rewritten text or new link) when the topic crosses both thresholds again, so
later rounds revisit it.

`merge_topics` is a repair tool outside the automatic pipeline (`POST
/admin/topics/merge`): it merges two topics of one ChatGroup into a single new topic
(LLM-merged body, synchronous embedding, every link moved to it, `start_at` = the
earlier of the two) and soft-deletes both sources.

## Work scheduling

The worker operates in rounds:

1. Run the memory regeneration stage once: rebuild up to
   `VISTUI_BATCH_REGENERATION_LIMIT` stale events, topics and facts of each kind, so the salience
   stages below see fresh text.
2. Run the salience batch stage once, in its own transaction: message salience (up to
   `VISTUI_BATCH_SALIENCE_LIMIT`), then memory-object salience (up to
   `VISTUI_BATCH_MEMORY_SALIENCE_LIMIT` objects). These select on the `salience_score IS
   NULL` column; there is no embedding stage anymore.
3. Then run the consolidation pipelines in order: `event` (up to
   `VISTUI_BATCH_EVENT_MESSAGE_LIMIT` messages), `topic`
   (`VISTUI_BATCH_TOPIC_MESSAGE_LIMIT`), `fact` (`VISTUI_BATCH_FACT_MESSAGE_LIMIT`).
   Every stage processes its oldest waiting messages one by one, each message in its
   own transaction. All these limits are configurable through the `VISTUI_BATCH_*`
   environment variables (`backend/settings.py`).
4. Commit results and state changes after each sub-task.
5. Check `should_stop`. If true, exit the round.
6. Repeat.

This design ensures that:

- Work is fine-grained and resumable.
- A server restart loses at most the in-flight LLM call.
- A graceful stop can occur between any two sub-tasks.
- A message enters event/topic/fact processing as soon as it is outside the protected
  window, regardless of where the embedding and salience stages are.
- The worker is message-oriented, not ChatGroup-oriented.

## Idempotency and retries

- A sub-task is considered complete only after the database commit. Each message is
  its own sub-task, so a failure never rolls back the messages already handled in
  the same round.
- If a message's LLM or decision call fails or returns a malformed answer, the message
  keeps its `waiting` flag — later rounds retry it for free — with the failure recorded
  on it (`retry_count`, `last_failure_at`) and counted in the admin status
  (`recent_failures`).
- A stage-level crash with no single message to attribute marks the round's anchor
  message `failed` as a safety net; its embedding/salience counterparts stay NULL and
  retry for free.

## Interaction with message edits and deletions

- Deleting any message splices the `prev_message_id` chain (the following messages point to the
  deleted one's predecessor) and marks the event/topic/fact it was linked to stale.
- A `PATCH` that changes `full_text` recomputes the embedding and clears the salience. A message
  with no linked memory yet has its event/topic/fact flags reset to `waiting`, so the new text is
  consolidated from scratch; a message already folded into memory keeps its flags done, and the
  linked memory is marked stale instead (reprocessing it would duplicate it in events, topics and
  facts).
- The next batch round rebuilds the stale objects from the current messages. Stale topics and
  facts are not offered as candidate pools, so the edit never appends to outdated text.
- Messages inside the protected window normally have no linked memory yet, so editing or deleting
  one only requeues it; if it was consolidated earlier (the window moved past it and back), its
  memory is marked stale like any other.

## Failure handling

| Scenario | Behavior |
|----------|----------|
| LLM call fails or returns malformed JSON | The message keeps its `waiting` flag with the failure recorded (`retry_count`, `last_failure_at`); the round continues with the next message, later rounds retry it. |
| Decision call fails or returns a malformed answer | Same: message stays `waiting`, retried next round. |
| Event rewrite invalidation | Like topic/fact updates: `edited_at` bumped, `embedding` and `salience_score` cleared, the memory stages regenerate them. |
| Message deleted or edited after consolidation | The linked events/topics/facts are marked stale; the regeneration stage rebuilds them from the remaining messages, or removes those left without a source. |
| Regeneration LLM call fails | The transaction rolls back: the object stays stale and the next round retries it for free. |
| Embedding fails during create/update | The whole transaction fails; the object is not committed. The caller receives the error. |
| Salience fails after LLM succeeds | Save the consolidated object without salience, mark `failed`, retry salience later. |
| New message arrives | Worker finishes current sub-task, then pauses. |

## Admin observability

Two endpoints provide insight:

```
POST /admin/batch/trigger
GET  /admin/batch/status
```

Status response:

```json
{
  "running": true,
  "current_chatgroup_id": "uuid-or-null",
  "current_pipeline": "fact",
  "current_message_id": "uuid-or-null",
  "queue_depth": 42,
  "recent_failures": 3,
  "topics": "topics|34 (consolidated 12)"
}
```

## Performance and cost considerations

- Serial processing avoids rate limits but limits throughput.
- LLM calls dominate cost and latency.
- Embeddings are computed synchronously on every create/update, so they add
  latency to the write path; the trade-off is that retrieval never waits for a
  separate embedding batch and search results are always vector-ready.
- Salience for consolidated objects is computed lazily by the salience batch stage.
- The protected window reduces churn and wasted LLM calls from edits.

## Open questions

- Should the event pipeline be scoped to Chat or to ChatGroup?
- Should failed pipelines send alerts or only appear in logs?
- Should there be a reaper job to clean up dangling links from deleted messages?

## Changelog

- 2026-12-21: Any message can be deleted, and editing any message's `full_text` no longer
  leaves stale memory behind. Deleting a message splices the `prev_message_id` chain and marks the
  events/topics/facts it supported stale; editing its `full_text` does the same. A new memory
  regeneration stage rebuilds stale events from all remaining members (`event_summary`), topics
  from all remaining members (`topic_rebuild`), and facts from the 3 most recent remaining members
  (`fact_rebuild`), removing an object left without a source. Stale memory is hidden from search,
  candidate pools and salience until rebuilt. New per-round setting:
  `VISTUI_BATCH_REGENERATION_LIMIT` (5).
- 2026-12-21: Speaker labels are role-aware: the chat prompts attribute each message as
  `Name (role)` (`system` for system messages), and the `salience` and
  `event_boundary` decision states carry the message's `speaker` next to its `role`.
- 2026-11-22 (issue 007): Events are built by a streaming pipeline: for each waiting
  message a decision-model call (`event_boundary`) answers the boundary question
  extend/new/mixed against the chat's last event, and summaries are always rebuilt
  from the event's full member list (`event_summary`). Event spans are unbounded, an
  extended/concluded event is invalidated like topic/fact updates, and the fixed
  `VISTUI_BATCH_EVENT_BLOCK_SIZE` blocks are gone. The consolidation stages
  event/topic/fact now process several messages per round
  (`VISTUI_BATCH_EVENT/TOPIC/FACT_MESSAGE_LIMIT`, 10/5/5), each message in its own
  transaction: a failed message keeps its waiting flag — later rounds retry it for
  free — and the round continues.
- 2026-11-21 (corrections): Consolidation eligibility is the protected window only —
  embedding and salience are enrichment stages, not prerequisites (the topic and fact
  candidate lookups simply offer no similar objects until the message is embedded).
  The salience queue is `salience_score IS NULL` alone. `use_salience` is a plain
  boolean. `edited_at` records when the text was last written on messages, events,
  topics and facts: set at creation, bumped on every `full_text` write.
- 2026-11-21: The embedding and salience stages are queued by the message columns
  themselves (`embedding IS NULL`, `salience_score IS NULL`),
  exactly like memory objects: the corresponding `processing_state` keys are gone
  (migration `0004` strips them from existing rows), failed rounds roll back and
  retry for free, the salience opt-out is enforced in the selection SQL (a permanent
  NULL score never clogs the queue), and the consolidation gate is a column
  condition (embedded + salience scored or opted out).
- 2026-11-15: Corrected the same-day revision: protected messages are never added to
  facts either — the fact pipeline is window-gated like event and topic, and the
  update-deferral mechanism was removed. The protected window size is now
  configurable at the deployment level: `VISTUI_PROTECTED_MESSAGE_COUNT` (default 10)
  backs the `ChatGroupConfig.protected_message_count` default and the fallback for
  config rows predating the key; the integration test now runs with the configured
  default instead of a hardcoded window of 5.
- 2026-11-15: Batch stage round limits are configurable through the `VISTUI_BATCH_*`
  settings and the salience default dropped to 5 per round (user decision; was 10).
  Facts no longer respect the protected window (user decision): fact extraction runs
  on any embedded, salience-done message, but an update of an existing fact is
  deferred until the updating message ages out of the window.
  [Corrected the same day: see the newer entry above — facts are window-gated again.]
- 2026-07-11: Initial batch consolidation design derived from `startingpoint.md` and discussion.
- 2026-07-11: Applied feedback: added embedding/salience as prerequisite batch pipelines, sequential per-message event→topic→fact ordering, event LLM can return multiple events, `fact_candidate` can create new facts, `fact_update` only updates existing facts.
- 2026-11-22: Removed the separate `topic_update` and `fact_update` prompts; `topic_candidate` and `fact_candidate` now directly return create/update/skip actions, so consolidation applies updates in a single LLM call per message.
- 2026-11-22: The topic/fact prompts now encode the split between the two memory types — topics are titled, additive running summaries (updates return the complete new text: the body only grows, the title can be reworded), facts are titled current-state snippets (updates fully replace the body, conflicting facts never coexist).
- 2026-11-22: Statements are attributed to their author: the chatgroup config gained `user_name`/`assistant_name` (display names of the two participants, generic fallbacks), the candidate prompts name both participants and attribute each message to its speaker, and event summary member lists name each message's speaker.
- 2026-11-22: Embeddings are now computed synchronously when messages, events, topics, or facts are created or edited. The standalone `embed_messages` and `embed_memory_objects` batch stages are removed; only the salience stages remain as batch work. The `VISTUI_BATCH_EMBEDDING_LIMIT` and `VISTUI_BATCH_MEMORY_EMBEDDING_LIMIT` settings are gone.

- 2026-11-15: Salience scoring switched from batched `decide()` calls (one call per
  chatgroup, chunked at 5 questions) to element-per-element scoring (one call per
  message / memory object, state = chatgroup description + the single element) —
  simpler, and a 10-message round drops from ~4 min to ~90s with `d3:4b`.
- 2026-11-15: Salience is now scored by the decision model (`d3:4b` via System One): `decide()` calls with a 5-level rubric for messages and memory objects, opted-out chatgroups keep `salience_score` NULL with neutral salience at search time, and the documented embedding+salience-done gate for consolidation is enforced in the queries.
  [Corrected 2026-11-21: the gate is gone — eligibility is the protected window only.]
- 2026-12-13: Added the topic consolidation job (Phase 8): overgrown topics (linked
  messages and body lines both strictly above their thresholds, `consolidated = FALSE`)
  are trimmed, split or skipped by a dedicated scheduler job independent of the batch
  round. Splits check each proposal against the nearest live topics first (additive
  merge into a match, new topic when distinct); the split original and merge-tool
  sources are soft-deleted (`deleted_at`), never removed — and excluded from every
  read path (pipeline candidates, salience scoring, search, API). `consolidated` is a
  requeue marker: message-pipeline and API updates reset it when the topic re-crosses
  the thresholds. `POST /admin/topics/merge` merges two topics as a repair tool.
