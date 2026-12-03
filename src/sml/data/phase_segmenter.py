"""Pure-stdlib deliberation/answer phase segmenter with lazy torch token masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["PhaseSegmenter", "PhaseSpan"]


@dataclass
class PhaseSpan:
    """Result of segmenting one text into deliberation and answer phases."""

    deliberation_text: str
    answer_text: str
    has_deliberation: bool
    is_balanced: bool
    open_count: int
    close_count: int
    malformed: bool

    @property
    def deliberation_span(self) -> str:
        """Alias for :attr:`deliberation_text`."""
        return self.deliberation_text

    @property
    def surface_answer_span(self) -> str:
        """Alias for :attr:`answer_text`."""
        return self.answer_text


@dataclass
class PhaseSegmenter:
    """Segments raw model output into deliberation and answer phases."""

    deliberation_start: str = "<think>"
    deliberation_end: str = "</think>"
    deliberation_start_id: int | None = None
    deliberation_end_id: int | None = None
    format_name: str = "think"

    @classmethod
    def for_format(cls, fmt: str = "think") -> PhaseSegmenter:
        """Build a segmenter for a known chat/reasoning template."""
        key = fmt.lower().strip()
        specs = {
            "think": ("<think>", "</think>"),
            "reasoning": ("<reasoning>", "</reasoning>"),
            "harmony": ("<|channel|>analysis<|message|>", "<|end|>"),
        }
        if key not in specs:
            supported = ", ".join(sorted(specs))
            raise ValueError(f"Unsupported phase format {fmt!r}; supported: {supported}")
        start, end = specs[key]
        return cls(deliberation_start=start, deliberation_end=end, format_name=key)

    def segment_text(self, text: str) -> PhaseSpan:
        """Split ``text`` into deliberation and answer phases."""
        first_open_idx = text.find(self.deliberation_start)
        if first_open_idx != -1:
            end_len = len(self.deliberation_end)
            first_close = text.find(self.deliberation_end, first_open_idx)
            second_close = (
                text.find(self.deliberation_end, first_close + end_len) if first_close != -1 else -1
            )
            if (
                second_close != -1
                and text.find(self.deliberation_end, second_close + end_len) == -1
                and text.find(
                    self.deliberation_start, first_open_idx + len(self.deliberation_start)
                )
                == -1
            ):
                between = text[first_close + end_len : second_close]
                if "\n\n" in between:
                    text = text[:first_close] + text[first_close + end_len :]

        open_count = 0
        close_count = 0
        depth = 0
        structure_ok = True
        delib_spans: list[str] = []
        answer_parts: list[str] = []
        i = 0
        n = len(text)
        content_start: int | None = None

        while i < n:
            if depth == 0:
                open_idx = text.find(self.deliberation_start, i)
                close_idx = text.find(self.deliberation_end, i)
                if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
                    structure_ok = False
                    close_count += 1
                    answer_parts.append(text[i:close_idx])
                    i = close_idx + len(self.deliberation_end)
                    continue
                if open_idx == -1:
                    break
                open_count += 1
                answer_parts.append(text[i:open_idx])
                depth += 1
                i = open_idx + len(self.deliberation_start)
                content_start = i
            else:
                close_idx = text.find(self.deliberation_end, i)
                if close_idx == -1:
                    structure_ok = False
                    delib_spans.append(text[content_start:] if content_start is not None else "")
                    i = n
                    content_start = None
                    break
                open_idx = text.find(self.deliberation_start, i)
                if open_idx != -1 and open_idx < close_idx:
                    structure_ok = False
                    open_count += 1
                    depth += 1
                    i = open_idx + len(self.deliberation_start)
                    continue
                close_count += 1
                delib_spans.append(
                    text[content_start:close_idx] if content_start is not None else ""
                )
                i = close_idx + len(self.deliberation_end)
                depth -= 1
                content_start = None

        if depth == 0 and content_start is None:
            answer_parts.append(text[i:])

        is_balanced = structure_ok and open_count == close_count and depth == 0
        deliberation_text = "\n".join(span for span in delib_spans if span != "")
        answer_text = "".join(answer_parts)
        return PhaseSpan(
            deliberation_text=deliberation_text,
            answer_text=answer_text,
            has_deliberation=open_count > 0,
            is_balanced=is_balanced,
            open_count=open_count,
            close_count=close_count,
            malformed=not is_balanced,
        )

    def get_deliberation_tag_token_ids(self, tokenizer: Any = None) -> list[int]:
        """Return token ids for the deliberation open/close tags."""
        ids: list[int] = []
        if self.deliberation_start_id is not None:
            ids.append(int(self.deliberation_start_id))
        if self.deliberation_end_id is not None:
            ids.append(int(self.deliberation_end_id))
        if ids:
            return ids
        if tokenizer is None:
            return []
        for tag in (self.deliberation_start, self.deliberation_end):
            try:
                encoded = tokenizer.encode(tag, add_special_tokens=False)
            except TypeError:
                encoded = tokenizer.encode(tag)
            ids.extend(int(t) for t in encoded)
        return ids

    def _resolve_tag_id_sequences(self, tokenizer: Any = None) -> tuple[list[int], list[int]]:
        """Resolve (start_seq, end_seq) token-id subsequences for masking."""
        start_seq: list[int] = []
        end_seq: list[int] = []

        def _encode(tag: str) -> list[int]:
            try:
                encoded = tokenizer.encode(tag, add_special_tokens=False)
            except TypeError:
                encoded = tokenizer.encode(tag)
            return [int(t) for t in encoded]

        if self.deliberation_start_id is not None:
            start_seq = [int(self.deliberation_start_id)]
        elif tokenizer is not None:
            start_seq = _encode(self.deliberation_start)
        if self.deliberation_end_id is not None:
            end_seq = [int(self.deliberation_end_id)]
        elif tokenizer is not None:
            end_seq = _encode(self.deliberation_end)
        return start_seq, end_seq

    def compute_phase_masks(
        self,
        input_ids: torch.Tensor,
        tokenizer: Any = None,
        *,
        texts: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token deliberation and answer masks of shape (B, T)."""
        import torch

        ids = input_ids if input_ids.dim() > 1 else input_ids.unsqueeze(0)
        squeeze_back = input_ids.dim() == 1
        batch_size, seq_len = int(ids.shape[0]), int(ids.shape[1])
        device = ids.device

        deliberation_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
        answer_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        if seq_len == 0:
            if squeeze_back:
                return deliberation_mask.squeeze(0), answer_mask.squeeze(0)
            return deliberation_mask, answer_mask

        start_seq, end_seq = self._resolve_tag_id_sequences(tokenizer)
        if start_seq and end_seq:
            start_t = torch.tensor(start_seq, dtype=torch.long, device=device)
            end_t = torch.tensor(end_seq, dtype=torch.long, device=device)
            start_len, end_len = len(start_seq), len(end_seq)
            for b in range(batch_size):
                row = ids[b]
                i = 0
                while i <= seq_len - start_len:
                    match_start = -1
                    for j in range(i, seq_len - start_len + 1):
                        if bool((row[j : j + start_len] == start_t).all()):
                            match_start = j
                            break
                    if match_start == -1:
                        break
                    end_match = -1
                    for j in range(match_start + start_len, seq_len - end_len + 1):
                        if bool((row[j : j + end_len] == end_t).all()):
                            end_match = j
                            break
                    if end_match == -1:
                        deliberation_mask[b, match_start:] = True
                        answer_mask[b, match_start:] = False
                        break
                    span_end = end_match + end_len
                    deliberation_mask[b, match_start:span_end] = True
                    answer_mask[b, match_start:span_end] = False
                    i = span_end
        elif texts is not None:
            for b in range(min(batch_size, len(texts))):
                span = self.segment_text(texts[b])
                total_chars = len(span.deliberation_text) + len(span.answer_text)
                if not span.has_deliberation or total_chars <= 0:
                    continue
                ratio = len(span.deliberation_text) / total_chars
                k = int(round(ratio * seq_len))
                k = max(0, min(seq_len, k))
                if k > 0:
                    deliberation_mask[b, :k] = True
                    answer_mask[b, :k] = False

        if squeeze_back:
            return deliberation_mask.squeeze(0), answer_mask.squeeze(0)
        return deliberation_mask, answer_mask
