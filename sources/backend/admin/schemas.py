import uuid

from pydantic import BaseModel, ConfigDict


class SeedDemoResponse(BaseModel):
    chatgroup_id: uuid.UUID | None
    chat_id: uuid.UUID | None
    message_count: int


class TriggerBatchResponse(BaseModel):
    status: str


class TopicMergeRequest(BaseModel):
    """Body of the merge repair tool: two topics of one chatgroup to merge."""

    topic_a_id: uuid.UUID
    topic_b_id: uuid.UUID


class TopicMergeResponse(BaseModel):
    """Result of the merge: the merged topic's id, its text and its link count."""

    summary: str
    merged_topic_id: uuid.UUID
    messages_linked: int


class ReembedResponse(BaseModel):
    messages: int
    events: int
    topics: int
    facts: int


class BatchStatusResponse(BaseModel):
    running: bool
    current_pipeline: str | None
    current_message_id: uuid.UUID | None
    current_chatgroup_id: uuid.UUID | None
    queue_depth: int
    recent_failures: int
    topics: str

    model_config = ConfigDict(from_attributes=True)
