# Vistui Phase 8: Topic consolidation batch job

## Problem

The additive-only topic rule causes some recurring themes to grow indefinitely.
Current demo sample shows one topic with 33 linked messages and a body of 40+
lines. The topic is still thematically coherent but no longer *narrow*: it swallows
multiple sub-themes (creator relationship, communication style, trust, the Poppy
connection, etc.) that should be separate topics.

We want a dedicated background job that periodically re-examines large topics and
keeps the corpus narrow by trimming, splitting, or merging them.

## Goal

Keep the topic corpus narrow and readable without human intervention. The job is
conservative: only acts when a topic is clearly overgrown, and every change is
auditable.

## Constraints

- Do not block the main event/topic/fact pipelines.
- Do not run inside a message-processing transaction.
- Every produced topic remains a titled, additive running summary.
- Speaker attribution rules from Phase 6 still apply.
- Pipeline-level deduplication is still undesired; prompts enforce "one theme,
  one topic".

## Trigger criteria (configurable)

A topic becomes eligible when **both** are true:

- `linked_message_count > VISTUI_TOPIC_TRIM_LINK_THRESHOLD` (default 20)
- `body_line_count > VISTUI_TRIM_LINE_THRESHOLD` (default 20)

The job processes one eligible topic per round, oldest first, and only topics
where `consolidated = FALSE`.

## New DB columns

```sql
ALTER TABLE topic ADD COLUMN consolidated BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE topic ADD COLUMN consolidated_at TIMESTAMPTZ NULL;
```

`consolidated` is set to `TRUE` when the job finishes a complete pass on the
topic. If the topic later grows past thresholds again, an update hook resets it
to `FALSE` so it re-enters the queue.

## The sequential prompt pipeline

For each eligible topic, the job runs prompts in strict order. Only one action
is chosen; the split branch itself runs additional prompts before committing.

### Step 1: `topic_consolidation_decision`

Decision-model choice question. State = topic full text + linked-message count +
line count. Criteria:

- `split`: the topic clearly contains two or more distinct narrow themes that
  should be separate topics.
- `trim`: some lines are low-signal filler, redundant, or off-theme and should be
  removed, but the topic itself is still one theme.
- `skip`: the topic is fine; leave it alone.

Resolution: argmax of probabilities. Ties → `skip`.

### Step 2a (if decision = trim): `topic_trim`

Chat-model generation prompt. Input: the full topic text. Instruction: return the
topic with the same title (possibly reworded) and only high-signal lines kept.
Lines removed should be filler, redundant, or no longer representative of the
theme.

Output:

```json
{"summary": "Title:\n- line 1\n- line 2\n..."}
```

Implementation:

- Replace `topic.full_text` with the returned summary.
- Bump `edited_at`.
- Recompute `embedding` and `salience_score` synchronously.
- Set `consolidated = TRUE` and `consolidated_at = now()`.
- Linked messages stay linked.

### Step 2b (if decision = split): `topic_split`

Chat-model generation prompt. Input:

- original topic title + full text
- list of linked messages (id, speaker, full_text)

Instruction: split this topic into 2+ narrower topics, one per distinct
sub-theme. For each new topic, return the full text and the subset of message ids
that support it.

Output:

```json
{
  "topics": [
    {"summary": "Title A:\n- ...", "message_ids": ["uuid", ...]},
    {"summary": "Title B:\n- ...", "message_ids": ["uuid", ...]}
  ]
}
```

If fewer than 2 topics are returned, treat the action as `skip`, set
`consolidated = TRUE`, and stop.

### Step 3 (only if split): `topic_split_check`

For each topic proposed by the split prompt, run a decision-model check against
the 5 closest existing topics by embedding.

State = proposed topic text + 5 candidate topic texts.
Choice question criteria:

- `same_as_1` ... `same_as_5`: the proposed topic is the same theme as candidate
  N.
- `distinct`: it is genuinely new.

Resolution:

- If `same_as_N` wins, do **not** create a new topic. Instead, link the proposed
  topic's message ids to the existing candidate topic and update the candidate's
  body additively with the new lines.
- If `distinct` wins, insert the new topic and link the message ids to it.

After all proposed topics are resolved:

- Mark the original topic as `consolidated = TRUE` and clear its `embedding` /
  `salience_score` and soft delete.
- Validate every returned message id: it must exist and have been linked to the
  original topic. Drop invalid ids rather than fail the whole round.

### Step 4 (standalone repair): `topic_merge`

A generation prompt used outside the main consolidation flow. Triggered manually
or by a future near-duplicate detector. Input: two topic full texts. Instruction:
produce a single merged topic that combines both additive bodies without
duplication, under the best title.

Output:

```json
{"summary": "Merged title:\n- ..."}
```

Implementation:

- Create new topic with merged text.
- Move all links from both source topics to the merged topic.
- Mark source topics as soft-deleted (never hard-delete).

This prompt is **not** part of the automatic sequential pipeline; it is a
repair tool for explicit merge requests.

## New batch module: `backend.batch.topic_consolidation`

### `TopicConsolidationPipeline`

`run_round(provider, limit=1)` processes one eligible topic per round:

1. Select oldest unconsolidated topic above thresholds.
2. Fetch linked messages.
3. Call `topic_consolidation_decision`.
4. If `skip` → set `consolidated = TRUE` and done.
5. If `trim` → call `topic_trim` → update topic → set `consolidated = TRUE`.
6. If `split` → call `topic_split` → for each proposed topic, call
   `topic_split_check` against 5 nearest existing topics → insert or merge →
   finally set original `consolidated = TRUE`.

## Worker integration

Add a separate APScheduler job in `scheduler.py`, independent of the main batch
round:

```python
VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS = 600  # 10 minutes
```

This keeps the slow split/trim logic from delaying message consolidation.

## Settings additions

```python
VISTUI_TOPIC_TRIM_LINK_THRESHOLD: int = 20
VISTUI_TOPIC_TRIM_LINE_THRESHOLD: int = 20
VISTUI_TOPIC_CONSOLIDATION_LIMIT: int = 1       # topics per round
VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS: int = 600
```

## Observability

Expose in the admin status endpoint:

```
topics|34 (consolidated 12)
```

## Risks and mitigations

| Risk | Mitigation |
|------|-----------|
| Split prompt hallucinates message ids | Validate ids against the original topic's links; drop invalid ones. |
| Split deletes important history | Never hard-delete; archive or keep original row with links cleared. |
| Trim removes too much | Conservative default; require decision confidence above threshold. |
| Competes with main pipelines for LLM calls | Separate interval and low per-round limit. |
| Topic re-grows after consolidation | Reset `consolidated = FALSE` on update if thresholds re-crossed. |

## Suggested first slice

1. Migration: add `consolidated` / `consolidated_at` columns.
2. Add default prompts to `backend.llm.prompts` and `ChatGroupPrompts`.
3. Implement `TopicConsolidationPipeline.run_round()` with only `skip` and
   `trim` first.
4. Add scheduler job, settings, and status reporting.
5. Once trim is stable, implement `split` + `topic_split_check` +
   `topic_merge` as a single sequential branch.
6. Expose `topic_merge` as a standalone admin/repair tool as well.

## Open questions

- Should a consolidated topic still accept new messages from the normal topic
  pipeline? Yes, but doing so resets `consolidated = FALSE` if thresholds are
  met again.
- Should the job run on topics with no links? No.
- Should split be allowed to produce just one topic? No; treat as `skip`.
