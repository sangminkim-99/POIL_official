"""
Spatial-distance diverse beam search for Rex-Omni.

Vijayakumar et al. (AAAI 2018) penalize, at each decoding step, the per-step
score of a token if a beam in an earlier group already chose that exact token
at this step. The penalty is *token-equality*-based.

For object-detection VLMs like Rex-Omni, the meaningful diversity is on the
*decoded geometry*, not on token equality: two beams emitting `<x0=696>` and
`<x0=698>` are spatially identical to within a pixel, yet token-equality
treats them as fully diverse. Conversely, a beam at `<x0=100>` and another at
`<x0=900>` are deeply different objects but each counts as one token.

This module replaces the token-equality kernel with a **Gaussian over
spatial distance**, evaluated at the coordinate-token positions inside the
`<|box_start|> <x0> <y0> <x1> <y1> <|box_end|>` block. State across decoding
steps is maintained inside the processor instance so partial bboxes can be
reconstructed for all beams (current group's beams via `input_ids`, earlier
groups' beams via `current_tokens` accumulated across calls).

Plug into HF generate() via the `logits_processor` kwarg. HF's
`LogitsProcessorList` dispatches the special diverse-beam signature
`(input_ids, scores, current_tokens, beam_group_idx)` to any processor whose
`__call__` declares those parameters.

Reset state between separate inference calls via `processor.reset()`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import torch
from transformers import LogitsProcessor


_COORD_RE = re.compile(r"^<(\d{1,3})>$")


def build_rex_omni_coord_lookup(tokenizer) -> Dict[int, int]:
    """Return {token_id: integer coord value 0..999} for Rex-Omni's coord
    tokens (`<0>` .. `<999>`)."""
    out: Dict[int, int] = {}
    # vocab can be a {tok_str: id} or {id: tok_str} dict depending on
    # tokenizer. We support both.
    vocab = tokenizer.get_vocab()
    for tok_str, tok_id in vocab.items():
        m = _COORD_RE.match(tok_str)
        if m:
            v = int(m.group(1))
            if 0 <= v <= 999:
                out[int(tok_id)] = v
    return out


def find_special_token_id(tokenizer, literal: str) -> Optional[int]:
    """Find a token id for an exact-string literal like `<|box_start|>`."""
    ids = tokenizer.encode(literal, add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


class SpatialDiversityLogitsProcessor(LogitsProcessor):
    """Diverse beam search with a Gaussian-over-distance penalty.

    Args
    ----
    num_beams, num_beam_groups : standard HF DBS parameters. We assume the
        beams are laid out as `[g0_b0, g0_b1, …, g0_bK, g1_b0, …, gG_bK]`
        where K = num_beams // num_beam_groups.
    box_start_token_id, box_end_token_id : ids of `<|box_start|>` and
        `<|box_end|>`. We only apply the penalty between them, at the 4
        coord positions x0/y0/x1/y1.
    coord_token_to_value : {token_id → 0..999} for the coord vocab tokens.
    diversity_lambda : penalty strength λ.
    diversity_sigma : Gaussian bandwidth σ, in **coord-bin units** (0..999).
        The penalty for a 2D distance d is `λ · exp(−d² / 2σ²)` accumulated
        from each earlier-group beam's already-decoded partial bbox.
    """

    def __init__(
        self,
        num_beams: int,
        num_beam_groups: int,
        box_start_token_id: int,
        box_end_token_id: int,
        coord_token_to_value: Dict[int, int],
        diversity_lambda: float = 2.0,
        diversity_sigma: float = 80.0,
    ):
        super().__init__()
        if num_beams % num_beam_groups != 0:
            raise ValueError("num_beams must be a multiple of num_beam_groups")
        self.num_beams = int(num_beams)
        self.num_beam_groups = int(num_beam_groups)
        self.beams_per_group = num_beams // num_beam_groups
        self.box_start = int(box_start_token_id)
        self.box_end = int(box_end_token_id)
        self.id_to_v = dict(coord_token_to_value)
        self.diversity_lambda = float(diversity_lambda)
        self.diversity_sigma = float(diversity_sigma)
        # Pre-build (k,) tensor mapping coord-token-id → value, used to look
        # up "what value would I be picking" for each candidate token in the
        # vocab. Tokens that aren't coord tokens get value -1 and are skipped.
        # Filled lazily inside __call__ on the right device.
        self._coord_tensor_value: Optional[torch.Tensor] = None
        self._coord_tensor_mask: Optional[torch.Tensor] = None
        # State across __call__ invocations within a single generate() run.
        # beam_history[b] is the list of coord values that beam b has emitted
        # so far in its current bbox block (reset on every `<|box_start|>`).
        self.beam_history: List[List[int]] = [[] for _ in range(num_beams)]
        # Tracks whether each beam is currently inside a `<|box_start|>...
        # <|box_end|>` block.
        self.in_bbox: List[bool] = [False] * num_beams
        # Last seq_len at which we observed each beam's last token. The
        # processor is called G times per decoding step (once per group);
        # without this we'd observe each earlier-group beam G-1 redundant
        # times and `beam_history` would acquire duplicate coord entries.
        # Tracks the HIGHEST token-position we've observed for each beam.
        # Our own-group beams are observed at position (seq_len-1) — the
        # already-committed previous-step token from input_ids[:, -1]. Earlier
        # groups' beams are observed at position seq_len — the THIS-step
        # token from current_tokens (those groups have just committed it).
        # Using the position (not seq_len) prevents the own-group update at
        # position L-1 from masking out the earlier-group update at position L.
        self._observed_at_position: List[int] = [-1] * num_beams
        # Track the previous step's `input_ids` size so we can detect when
        # the generator has restarted (and reset state).
        self._last_seq_len: Optional[int] = None

    # ------------------------------------------------------------------
    # Public state hygiene
    # ------------------------------------------------------------------

    def reset(self):
        """Clear all stateful tracking. Call between independent generate()
        invocations."""
        self.beam_history = [[] for _ in range(self.num_beams)]
        self.in_bbox = [False] * self.num_beams
        self._observed_at_position = [-1] * self.num_beams
        self._last_seq_len = None

    # ------------------------------------------------------------------
    # Internal: lazy vocab-side coord tensors
    # ------------------------------------------------------------------

    def _ensure_vocab_tensors(self, vocab_size: int, device: torch.device):
        if self._coord_tensor_value is not None and \
                self._coord_tensor_value.size(0) == vocab_size:
            return
        v = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
        m = torch.zeros((vocab_size,), dtype=torch.bool, device=device)
        for tok_id, val in self.id_to_v.items():
            if 0 <= tok_id < vocab_size:
                v[tok_id] = val
                m[tok_id] = True
        self._coord_tensor_value = v
        self._coord_tensor_mask = m

    # ------------------------------------------------------------------
    # Internal: update per-beam decoded state from observed tokens
    # ------------------------------------------------------------------

    def _update_beam_state(self, global_beam_idx: int, last_token_id: int):
        """Advance the per-beam state by one observed token."""
        if last_token_id == self.box_start:
            self.in_bbox[global_beam_idx] = True
            self.beam_history[global_beam_idx] = []
            return
        if last_token_id == self.box_end:
            self.in_bbox[global_beam_idx] = False
            return
        if not self.in_bbox[global_beam_idx]:
            return
        v = self.id_to_v.get(int(last_token_id))
        if v is None:
            # Non-coord token inside the bbox block (shouldn't happen but
            # be defensive: just keep position counter as-is).
            return
        if len(self.beam_history[global_beam_idx]) < 4:
            self.beam_history[global_beam_idx].append(int(v))
        if len(self.beam_history[global_beam_idx]) >= 4:
            # We've consumed all 4 coords; remain "in_bbox" until we see
            # box_end, but the position-4 history won't grow further.
            pass

    # ------------------------------------------------------------------
    # HF-DBS-compatible signature
    # ------------------------------------------------------------------

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        current_tokens: torch.LongTensor,
        beam_group_idx: int,
    ) -> torch.FloatTensor:
        """
        Args
        ----
        input_ids : (group_size, seq_len_so_far) — history for THIS group's
            beams (includes the immediately-previous token).
        scores : (group_size, vocab_size) — logits for the upcoming token.
            We add a penalty in-place and return.
        current_tokens : (total_num_beams,) — the token each beam picked at
            *this* step. For beams in earlier groups (idx < beam_group_idx *
            beams_per_group) it is finalised; for our group and later it
            holds whatever HF put there (we don't use it). Used to advance
            our state for earlier groups in-place.
        beam_group_idx : index of the current group (0 = first group, which
            never receives a penalty).
        """
        # Detect restart of a fresh generate() and lazily reset state.
        seq_len = int(input_ids.size(1))
        if self._last_seq_len is None or seq_len <= 1:
            # Likely a new inference. Reset state but keep config.
            self.reset()
            self._last_seq_len = seq_len
        elif seq_len < self._last_seq_len:
            # Generated sequence got shorter → definitely a new run.
            self.reset()
            self._last_seq_len = seq_len
        else:
            self._last_seq_len = seq_len

        # Step 1: advance state for OUR group's beams from input_ids' last
        # column. This is the previously-committed token at position seq_len-1.
        own_pos = seq_len - 1
        for local_b in range(input_ids.size(0)):
            global_b = beam_group_idx * self.beams_per_group + local_b
            if self._observed_at_position[global_b] >= own_pos:
                continue
            last_tok = int(input_ids[local_b, -1].item())
            self._update_beam_state(global_b, last_tok)
            self._observed_at_position[global_b] = own_pos

        # Step 2: advance state for OTHER (earlier) groups' beams using
        # current_tokens — those groups have just committed their token at
        # position seq_len during this same step, before we were called.
        earlier_pos = seq_len
        for g in range(beam_group_idx):
            base = g * self.beams_per_group
            for b in range(base, base + self.beams_per_group):
                if self._observed_at_position[b] >= earlier_pos:
                    continue
                tok = int(current_tokens[b].item())
                if tok < 0:
                    continue
                self._update_beam_state(b, tok)
                self._observed_at_position[b] = earlier_pos

        # Step 3: figure out which of OUR beams are about to emit a coord
        # token (i.e., they're in_bbox and have emitted < 4 coords so far).
        if beam_group_idx == 0:
            # First group has no earlier-group state to penalize against.
            return scores

        device = scores.device
        vocab_size = scores.size(1)
        self._ensure_vocab_tensors(vocab_size, device)
        coord_vals = self._coord_tensor_value     # (V,) long
        coord_mask = self._coord_tensor_mask      # (V,) bool

        for local_b in range(input_ids.size(0)):
            global_b = beam_group_idx * self.beams_per_group + local_b
            if not self.in_bbox[global_b]:
                continue
            our_hist = self.beam_history[global_b]
            coord_pos = len(our_hist)             # 0..3
            if coord_pos >= 4:
                continue
            # Accumulated squared-distance prefix from earlier coord
            # positions for each earlier-group beam.
            penalty = torch.zeros(vocab_size, device=device, dtype=scores.dtype)
            for g in range(beam_group_idx):
                base = g * self.beams_per_group
                for b in range(base, base + self.beams_per_group):
                    their_hist = self.beam_history[b]
                    if not self.in_bbox[b] and len(their_hist) == 0:
                        # That beam never entered an active bbox block.
                        continue
                    if len(their_hist) <= coord_pos:
                        # They haven't decoded this position yet (shouldn't
                        # happen if everyone's at the same step, but be
                        # defensive).
                        continue
                    # Squared distance prefix from coords [0 .. coord_pos-1]
                    prev_d2 = sum(
                        (our_hist[k] - their_hist[k]) ** 2
                        for k in range(coord_pos)
                    )
                    their_v_at_pos = their_hist[coord_pos]
                    # For every coord-token candidate v, add
                    #   λ · exp(−(prev_d2 + (v − their_v_at_pos)²) / 2σ²)
                    diff = (coord_vals - their_v_at_pos).to(scores.dtype)
                    d2 = diff * diff + float(prev_d2)
                    kernel = torch.exp(-d2 / (2.0 * self.diversity_sigma ** 2))
                    # Mask non-coord positions to zero
                    kernel = torch.where(
                        coord_mask, kernel,
                        torch.zeros_like(kernel),
                    )
                    penalty += self.diversity_lambda * kernel

            # Apply the penalty
            scores[local_b] = scores[local_b] - penalty

        return scores


class MaskedTokenDiversityLogitsProcessor(LogitsProcessor):
    """Hamming-style token-equality diversity penalty, *masked* so it only
    applies when both the current beam and the earlier-group beam are inside
    a `<|box_start|>...<|box_end|>` block.

    Background: HF's `HammingDiversityLogitsProcessor` subtracts the penalty
    at every step regardless of context. With a large penalty (e.g. dp=10)
    this corrupts deterministic prefix tokens like `the coffee mug`, causing
    late beam groups to produce malformed output that collapses to default
    coord values — paradoxically *less* diverse in pixel space.

    This processor restricts the per-step token-equality penalty to coord
    positions (positions 0..3 after `<|box_start|>` and before
    `<|box_end|>`). Both beams must currently be at a coord position; outside
    that, the penalty is zero.

    Use this in place of (or in addition to) HF's built-in DBS penalty.
    """

    def __init__(
        self,
        num_beams: int,
        num_beam_groups: int,
        box_start_token_id: int,
        box_end_token_id: int,
        coord_token_to_value: Dict[int, int],
        diversity_penalty: float = 1.0,
    ):
        super().__init__()
        if num_beams % num_beam_groups != 0:
            raise ValueError("num_beams must be a multiple of num_beam_groups")
        self.num_beams = int(num_beams)
        self.num_beam_groups = int(num_beam_groups)
        self.beams_per_group = num_beams // num_beam_groups
        self.box_start = int(box_start_token_id)
        self.box_end = int(box_end_token_id)
        self.id_to_v = dict(coord_token_to_value)
        self.coord_token_set = set(self.id_to_v.keys())
        self.diversity_penalty = float(diversity_penalty)
        # Per-beam tracked state — same as the spatial processor.
        self.beam_history: List[List[int]] = [[] for _ in range(num_beams)]
        self.in_bbox: List[bool] = [False] * num_beams
        # See SpatialDiversityLogitsProcessor for the rationale: processor is
        # called G times per step; this guards against duplicate observations.
        # Tracks the HIGHEST token-position we've observed for each beam.
        # Our own-group beams are observed at position (seq_len-1) — the
        # already-committed previous-step token from input_ids[:, -1]. Earlier
        # groups' beams are observed at position seq_len — the THIS-step
        # token from current_tokens (those groups have just committed it).
        # Using the position (not seq_len) prevents the own-group update at
        # position L-1 from masking out the earlier-group update at position L.
        self._observed_at_position: List[int] = [-1] * num_beams
        self._last_seq_len: Optional[int] = None

    def reset(self):
        self.beam_history = [[] for _ in range(self.num_beams)]
        self.in_bbox = [False] * self.num_beams
        self._observed_at_position = [-1] * self.num_beams
        self._last_seq_len = None

    def _update_beam_state(self, beam_idx: int, last_token_id: int):
        if last_token_id == self.box_start:
            self.in_bbox[beam_idx] = True
            self.beam_history[beam_idx] = []
            return
        if last_token_id == self.box_end:
            self.in_bbox[beam_idx] = False
            return
        if not self.in_bbox[beam_idx]:
            return
        v = self.id_to_v.get(int(last_token_id))
        if v is None:
            return
        if len(self.beam_history[beam_idx]) < 4:
            self.beam_history[beam_idx].append(int(v))

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        current_tokens: torch.LongTensor,
        beam_group_idx: int,
    ) -> torch.FloatTensor:
        import os
        if os.environ.get("MVT_DBG_PROC"):
            print(f"[masked-proc] seq_len={int(input_ids.size(1))} "
                  f"group={beam_group_idx} "
                  f"current_tokens[:6]={current_tokens[:6].tolist() if current_tokens is not None else None}")
        # Reset state on a fresh generate()
        seq_len = int(input_ids.size(1))
        if self._last_seq_len is None or seq_len <= 1:
            self.reset()
            self._last_seq_len = seq_len
        elif seq_len < self._last_seq_len:
            self.reset()
            self._last_seq_len = seq_len
        else:
            self._last_seq_len = seq_len

        # Step 1: advance OUR group's beams from input_ids' last column —
        # the previously-committed token at position seq_len-1.
        own_pos = seq_len - 1
        for local_b in range(input_ids.size(0)):
            global_b = beam_group_idx * self.beams_per_group + local_b
            if self._observed_at_position[global_b] >= own_pos:
                continue
            last_tok = int(input_ids[local_b, -1].item())
            self._update_beam_state(global_b, last_tok)
            self._observed_at_position[global_b] = own_pos

        # Step 2: advance EARLIER groups' beams from current_tokens — their
        # this-step token, committed at position seq_len.
        earlier_pos = seq_len
        for g in range(beam_group_idx):
            base = g * self.beams_per_group
            for b in range(base, base + self.beams_per_group):
                if self._observed_at_position[b] >= earlier_pos:
                    continue
                tok = int(current_tokens[b].item())
                if tok < 0:
                    continue
                self._update_beam_state(b, tok)
                self._observed_at_position[b] = earlier_pos

        if beam_group_idx == 0 or self.diversity_penalty <= 0.0:
            return scores

        # For each of our beams: if it's currently at a coord position
        # (in_bbox and emitted < 4 coords), apply the Hamming penalty
        # ONLY against earlier-group beams that are also at coord_pos.
        device = scores.device
        for local_b in range(input_ids.size(0)):
            global_b = beam_group_idx * self.beams_per_group + local_b
            if not self.in_bbox[global_b]:
                continue
            our_pos = len(self.beam_history[global_b])
            if our_pos >= 4:
                continue
            # Build set of token ids picked by earlier-group beams at the
            # same coord position.
            tokens_to_penalize: List[int] = []
            for g in range(beam_group_idx):
                base = g * self.beams_per_group
                for b in range(base, base + self.beams_per_group):
                    if len(self.beam_history[b]) <= our_pos:
                        continue
                    their_value_at_pos = self.beam_history[b][our_pos]
                    # Find token id for that value (we don't need to look it
                    # up; we can find it from id_to_v reverse). For
                    # efficiency, do a one-shot scan.
                    # Build a small reverse lookup once.
                    if not hasattr(self, "_v_to_id"):
                        self._v_to_id = {v: k for k, v in self.id_to_v.items()}
                    tid = self._v_to_id.get(their_value_at_pos)
                    if tid is not None:
                        tokens_to_penalize.append(tid)
            if not tokens_to_penalize:
                continue
            idxs = torch.tensor(tokens_to_penalize, device=device,
                                dtype=torch.long)
            scores[local_b, idxs] -= self.diversity_penalty

        return scores
