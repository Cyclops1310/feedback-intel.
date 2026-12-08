import torch
from torch import nn
from transformers import AutoModel


class MultiTaskModel(nn.Module):
    """Shared encoder, mean-pooled, with a multi-label topic head and a 3-way sentiment head."""

    def __init__(self, base_model: str, num_topics: int, num_sentiment: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.topic_head = nn.Linear(hidden, num_topics)
        self.sentiment_head = nn.Linear(hidden, num_sentiment)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Mean-pool over real tokens: more stable than [CLS] for small, non-NSP-trained encoders.
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        pooled = self.dropout(pooled)
        return self.topic_head(pooled), self.sentiment_head(pooled)


def multitask_loss(
    topic_logits: torch.Tensor,
    sent_logits: torch.Tensor,
    topic_y: torch.Tensor,
    sent_y: torch.Tensor,
    has_topic: torch.Tensor,
    has_sent: torch.Tensor,
    lam: float = 1.0,
) -> torch.Tensor:
    """loss = mask_t * BCE(topic) + lam * mask_s * CE(sentiment), averaged over examples that carry each label."""
    bce = nn.functional.binary_cross_entropy_with_logits(topic_logits, topic_y, reduction="none").mean(1)
    ce = nn.functional.cross_entropy(sent_logits, sent_y.clamp(min=0), reduction="none")
    t = (bce * has_topic).sum() / has_topic.sum().clamp(min=1)
    s = (ce * has_sent).sum() / has_sent.sum().clamp(min=1)
    return t + lam * s
