"""GPU-resident ring replay buffer for SuperMimic x SUGAR human-object interaction.

Key capabilities:
1. Stores transition tuples `(s_t, a_t, prev_a_t, s_{t+1}, contacts_t, motion_id_t, time_step_t, ep_id_t, valid_t)`
   directly on GPU with zero CPU-GPU sync overhead.
2. Separates true episode identity (`ep_id >= 0`) from transition continuity (`valid_transitions = ~(done | push)`):
   - `sample_wm_sequences(k)` strictly samples unbroken physical windows within the same `ep_id`,
     gracefully shortening window length if needed and never crossing reset/push boundaries.
   - `sample_imagination_starts(need_history=True)` preserves true `ep_id` across pushes/terminations
     and pads episode-start history slots with the initial frame's state AND `prev_action`,
     matching IsaacLab's `ObservationManager` `CircularBuffer` reset behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
from torch import Tensor

from .hoi_task import CONTACT_DIM, HISTORY_LEN, SDIM, XI_DIM


@dataclass
class WMSequenceBatch:
    """Transition windows of length `k <= seq_len` with terminal-step inclusion & post-reset masking."""

    s_init: Tensor              # (B, 84)
    actions: Tensor             # (B, k, 29)
    next_states: Tensor         # (B, k, 84)  (pre-reset state on terminal steps; masked slots sanitized)
    contacts: Tensor            # (B, k, 5) float in [0, 1]
    xi: Tensor                  # (B, 37)
    motion_ids: Tensor          # (B, k) long
    time_steps: Tensor          # (B, k) long
    terminated: Tensor          # (B, k) float in {0.0, 1.0}
    mask: Tensor                # (B, k) float in {0.0, 1.0}
    prev_actions: Tensor | None = None  # (B, k, 29) prior control-step action for substep actuator lag


@dataclass
class ImaginationStartBatch:
    """Sampled starting states (and optional 5-frame history) for 32-step BPTT."""

    states: Tensor              # (B, 84)
    prev_actions: Tensor        # (B, 29)
    motion_ids: Tensor          # (B,) long
    time_steps: Tensor          # (B,) long
    xi: Tensor                  # (B, 37)
    feet_air_time: Tensor       # (B, 2)
    hist_states: Tensor | None = None        # (B, 5, 84) when `need_history=True`
    hist_last_actions: Tensor | None = None  # (B, 5, 29) when `need_history=True`


class HOIReplayBuffer:
    """Ring buffer of shape `(capacity, num_envs, ...)` on GPU."""

    _RING_TENSOR_ATTRS: tuple[str, ...] = (
        "states",
        "next_states",
        "actions",
        "prev_actions",
        "contacts",
        "feet_air_times",
        "motion_ids",
        "time_steps",
        "ep_ids",
        "valid_transitions",
        "terminated_buf",
        "timeout_buf",
        "pushed_buf",
        "supervisable_buf",
    )

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        action_dim: int = 29,
        state_dim: int = SDIM,
        contact_dim: int = CONTACT_DIM,
        xi_dim: int = XI_DIM,
        device: torch.device | str = "cuda",
    ) -> None:
        assert capacity >= 16, "Replay capacity must be at least 16 steps per env."
        self.capacity = capacity
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.contact_dim = contact_dim
        self.xi_dim = xi_dim
        self.device = torch.device(device)

        self.states = torch.zeros((capacity, num_envs, state_dim), dtype=torch.float32, device=self.device)
        self.next_states = torch.zeros((capacity, num_envs, state_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((capacity, num_envs, action_dim), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros((capacity, num_envs, action_dim), dtype=torch.float32, device=self.device)
        self.contacts = torch.zeros((capacity, num_envs, contact_dim), dtype=torch.float16, device=self.device)
        self.feet_air_times = torch.zeros((capacity, num_envs, 2), dtype=torch.float16, device=self.device)
        self.motion_ids = torch.zeros((capacity, num_envs), dtype=torch.int32, device=self.device)
        self.time_steps = torch.zeros((capacity, num_envs), dtype=torch.int32, device=self.device)
        self.ep_ids = torch.full((capacity, num_envs), -1, dtype=torch.int64, device=self.device)
        self.valid_transitions = torch.zeros((capacity, num_envs), dtype=torch.bool, device=self.device)
        self.terminated_buf = torch.zeros((capacity, num_envs), dtype=torch.bool, device=self.device)
        self.timeout_buf = torch.zeros((capacity, num_envs), dtype=torch.bool, device=self.device)
        self.pushed_buf = torch.zeros((capacity, num_envs), dtype=torch.bool, device=self.device)
        self.supervisable_buf = torch.zeros((capacity, num_envs), dtype=torch.bool, device=self.device)

        self.env_xi = torch.zeros((num_envs, xi_dim), dtype=torch.float32, device=self.device)

        self.ptr: int = 0
        self.size: int = 0
        self._wm_cache_valid: bool = False
        self._cached_wm_seq_len: int = -1
        self._cached_wm_size: int = -1
        self._cached_wm_ptr: int = -1
        self._cached_eff_k: int = 0
        self._cached_valid_pairs: Tensor | None = None

    def set_env_xi(self, xi: Tensor) -> None:
        self.env_xi.copy_(xi.to(self.device))

    @torch.no_grad()
    def add(
        self,
        state: Tensor,
        action: Tensor,
        prev_action: Tensor,
        next_state: Tensor,
        contact: Tensor,
        motion_id: Tensor,
        time_step: Tensor,
        ep_id: Tensor,
        valid_transition: Tensor | None = None,
        feet_air_time: Tensor | None = None,
        terminated: Tensor | None = None,
        timeout: Tensor | None = None,
        pushed: Tensor | None = None,
    ) -> None:
        idx = self.ptr
        ep_i64 = ep_id.to(torch.int64)
        ep_ok = ep_i64 >= 0

        term_b = (
            terminated.bool()
            if terminated is not None
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )
        trunc_b = (
            (timeout.bool() & ~term_b)
            if timeout is not None
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )
        if pushed is not None:
            push_b = pushed.bool()
        elif valid_transition is not None and terminated is None and timeout is None:
            # Backward compatibility: legacy `valid_transition=False` without term/timeout flags denotes a push/corrupt step
            push_b = ~valid_transition.bool()
        else:
            push_b = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        finite_ok = torch.isfinite(state).all(dim=-1) & torch.isfinite(next_state).all(dim=-1)
        # Terminal/timeout steps with pre-reset `next_state` ARE physically valid 1-step transitions for WM & term_head!
        supervisable = ep_ok & (~push_b) & finite_ok
        if valid_transition is not None and terminated is None and timeout is None:
            supervisable = supervisable & valid_transition.bool()

        continues = supervisable & (~(term_b | trunc_b))

        self.states[idx].copy_(state)
        self.actions[idx].copy_(action)
        self.prev_actions[idx].copy_(prev_action)
        self.next_states[idx].copy_(next_state)
        self.contacts[idx].copy_(contact.clamp(0.0, 1.0).to(torch.float16))
        if feet_air_time is not None:
            self.feet_air_times[idx].copy_(feet_air_time.clamp_min(0.0).to(torch.float16))
        else:
            self.feet_air_times[idx].zero_()
        self.motion_ids[idx].copy_(motion_id.to(torch.int32))
        self.time_steps[idx].copy_(time_step.to(torch.int32))
        self.ep_ids[idx].copy_(ep_i64)
        self.valid_transitions[idx].copy_(continues)
        self.terminated_buf[idx].copy_(term_b)
        self.timeout_buf[idx].copy_(trunc_b)
        self.pushed_buf[idx].copy_(push_b)
        self.supervisable_buf[idx].copy_(supervisable)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self._wm_cache_valid = False

    def _chronological_indices(self) -> Tensor:
        """Return time indices ordered from oldest to newest of length `self.size`."""
        if self.size < self.capacity:
            return torch.arange(self.size, device=self.device, dtype=torch.long)
        return (torch.arange(self.capacity, device=self.device, dtype=torch.long) + self.ptr) % self.capacity

    @torch.no_grad()
    def sample_wm_sequences(self, batch_size: int, seq_len: int = 8) -> WMSequenceBatch | None:
        """Sample transition windows that RETAIN terminal crash steps (eliminating survivorship bias).

        A window may start at any supervisable step `t_0`. Within the `eff_k`-step window:
        - A terminal (`terminated` or `timeout`) step `j` keeps `mask[:, j] = 1.0` so its pre-reset
          `next_state` and `terminated` label supervise the world model and `term_head`.
        - Post-termination / post-reset steps `j' > j` and any pushed steps receive `mask = 0.0`
          and have their masked `next_states` sanitized to `s_init`.
        """
        if self.size < 1:
            return None

        chrono = self._chronological_indices()                  # (S,)
        cache_hit = (
            self._wm_cache_valid
            and self._cached_wm_seq_len == seq_len
            and self._cached_wm_size == self.size
            and self._cached_wm_ptr == self.ptr
            and self._cached_valid_pairs is not None
        )
        if cache_hit:
            valid_pairs = self._cached_valid_pairs
            eff_k = self._cached_eff_k
        else:
            sup_chrono = self.supervisable_buf[chrono]          # (S, N)
            max_k = min(seq_len, self.size)
            valid_pairs: Tensor | None = None
            eff_k = max_k

            for cand_k in range(max_k, 0, -1):
                num_starts = self.size - cand_k + 1
                pairs = sup_chrono[:num_starts].nonzero(as_tuple=False)
                if pairs.shape[0] > 0:
                    valid_pairs = pairs
                    eff_k = cand_k
                    break

            self._wm_cache_valid = True
            self._cached_wm_seq_len = seq_len
            self._cached_wm_size = self.size
            self._cached_wm_ptr = self.ptr
            self._cached_eff_k = eff_k
            self._cached_valid_pairs = valid_pairs

        if valid_pairs is None or valid_pairs.shape[0] == 0:
            return None

        pick = torch.randint(0, valid_pairs.shape[0], (batch_size,), device=self.device)
        chosen = valid_pairs[pick]
        start_pos = chosen[:, 0]                                # (B,)
        env_ids = chosen[:, 1]                                  # (B,)

        offsets = torch.arange(eff_k, device=self.device, dtype=torch.long).unsqueeze(0)  # (1, eff_k)
        ring_idx = chrono[start_pos.unsqueeze(1) + offsets]     # (B, eff_k)
        env_exp = env_ids.unsqueeze(1).expand(-1, eff_k)        # (B, eff_k)

        ep_seq = self.ep_ids[ring_idx, env_exp]                 # (B, eff_k)
        sup_seq = self.supervisable_buf[ring_idx, env_exp]      # (B, eff_k)
        cont_seq = self.valid_transitions[ring_idx, env_exp]    # (B, eff_k) = sup & ~(term | trunc)
        term_seq = self.terminated_buf[ring_idx, env_exp]       # (B, eff_k)

        mask_list = [sup_seq[:, 0]]
        alive = sup_seq[:, 0]
        for j in range(1, eff_k):
            alive = alive & cont_seq[:, j - 1] & sup_seq[:, j] & (ep_seq[:, j] == ep_seq[:, 0])
            mask_list.append(alive)
        mask_bool = torch.stack(mask_list, dim=1)               # (B, eff_k)
        mask = mask_bool.float()

        s_init = self.states[ring_idx[:, 0], env_ids]
        raw_actions = self.actions[ring_idx, env_exp]
        raw_prev_actions = self.prev_actions[ring_idx, env_exp]
        raw_next_states = self.next_states[ring_idx, env_exp]
        raw_contacts = self.contacts[ring_idx, env_exp].float()
        motion_ids = self.motion_ids[ring_idx, env_exp].long()
        time_steps = self.time_steps[ring_idx, env_exp].long()
        xi = self.env_xi[env_ids]

        m_col = mask_bool.unsqueeze(-1)
        actions = torch.where(m_col, raw_actions, torch.zeros_like(raw_actions))
        prev_actions = torch.where(m_col, raw_prev_actions, torch.zeros_like(raw_prev_actions))
        next_states = torch.where(m_col, raw_next_states, s_init.unsqueeze(1).expand_as(raw_next_states))
        contacts = torch.where(m_col, raw_contacts, torch.zeros_like(raw_contacts))
        terminated = torch.where(mask_bool, term_seq.float(), torch.zeros_like(mask))

        return WMSequenceBatch(
            s_init=s_init,
            actions=actions,
            next_states=next_states,
            contacts=contacts,
            xi=xi,
            motion_ids=motion_ids,
            time_steps=time_steps,
            terminated=terminated,
            mask=mask,
            prev_actions=prev_actions,
        )

    @torch.no_grad()
    def sample_imagination_starts(
        self,
        batch_size: int,
        need_history: bool = False,
        frontier_frac: float = 0.0,
        motion_lengths: Tensor | None = None,
        horizon: int = 0,
        history_len: int | None = None,
    ) -> ImaginationStartBatch:
        """Sample valid non-terminal starting states (plus L-frame history) for 32-step imagination."""
        if self.size < 1:
            raise RuntimeError("Replay buffer is empty.")

        chrono = self._chronological_indices()                  # (S,)
        S = chrono.shape[0]
        valid_grid = (
            (self.ep_ids[chrono] >= 0)
            & (~self.terminated_buf[chrono])
            & torch.isfinite(self.states[chrono]).all(dim=-1)
        )
        valid_Starts = valid_grid.nonzero(as_tuple=False)

        if valid_Starts.shape[0] > 0:
            n_val = valid_Starts.shape[0]
            if 0.0 < frontier_frac < 1.0 and batch_size >= 4:
                b_front = max(1, min(batch_size - 1, int(round(batch_size * frontier_frac))))
                b_uni = batch_size - b_front
                pick_u = valid_Starts[torch.randint(0, n_val, (b_uni,), device=self.device)]

                cand_n = max(b_front * 4, 64)
                cand_pairs = valid_Starts[torch.randint(0, n_val, (cand_n,), device=self.device)]
                cand_ts = self.time_steps[chrono[cand_pairs[:, 0]], cand_pairs[:, 1]]
                if motion_lengths is not None and horizon > 0:
                    cand_mids = self.motion_ids[chrono[cand_pairs[:, 0]], cand_pairs[:, 1]].long()
                    eff_cap = (motion_lengths.to(self.device)[cand_mids] - int(horizon)).clamp(min=1).float()
                    raw_t = cand_ts.float()
                    # Clamp effective frontier at `L - H` and demote stub tails (`t > L - H`) so completed clips
                    # do not crowd 40% of imagination starts onto the final few frames hitting `traj_done`.
                    score = torch.where(
                        raw_t <= eff_cap,
                        raw_t / eff_cap,
                        0.5 * torch.rand_like(raw_t),
                    )
                    score = score + 0.05 * torch.rand_like(score)
                    _, top_idx = torch.topk(score, k=b_front)
                else:
                    _, top_idx = torch.topk(cand_ts, k=b_front)
                chosen = torch.cat([pick_u, cand_pairs[top_idx]], dim=0)
            else:
                chosen = valid_Starts[torch.randint(0, n_val, (batch_size,), device=self.device)]
            pos_idx = chosen[:, 0]
            env_ids = chosen[:, 1]
        else:
            pos_idx = torch.randint(0, S, (batch_size,), device=self.device)
            env_ids = torch.randint(0, self.num_envs, (batch_size,), device=self.device)

        ring_t = chrono[pos_idx]
        states = self.states[ring_t, env_ids]
        prev_actions = self.prev_actions[ring_t, env_ids]
        motion_ids = self.motion_ids[ring_t, env_ids].long()
        time_steps = self.time_steps[ring_t, env_ids].long()
        feet_air = self.feet_air_times[ring_t, env_ids].float()
        xi = self.env_xi[env_ids]

        if not need_history:
            return ImaginationStartBatch(
                states=states,
                prev_actions=prev_actions,
                motion_ids=motion_ids,
                time_steps=time_steps,
                xi=xi,
                feet_air_time=feet_air,
            )

        # Reconstruct L-step history [t-(L-1), ..., t] within the same episode (`ep_id >= 0`),
        # latching BOTH earliest state and earliest prev_action to match IsaacLab's CircularBuffer reset fill.
        h_len = HISTORY_LEN if history_len is None else max(1, int(history_len))
        target_ep = self.ep_ids[ring_t, env_ids]                # (B,)
        hist_states = torch.empty((batch_size, h_len, self.state_dim), dtype=torch.float32, device=self.device)
        hist_actions = torch.empty((batch_size, h_len, self.action_dim), dtype=torch.float32, device=self.device)

        earliest_state = states.clone()
        earliest_action = prev_actions.clone()

        for step_back in range(h_len):
            slot = h_len - 1 - step_back
            if step_back == 0:
                hist_states[:, slot] = earliest_state
                hist_actions[:, slot] = earliest_action
                continue

            cand_pos = (pos_idx - step_back).clamp_min(0)
            cand_ring = chrono[cand_pos]
            same_ep = (
                (pos_idx >= step_back)
                & (target_ep >= 0)
                & (self.ep_ids[cand_ring, env_ids] == target_ep)
            )

            s_cand = self.states[cand_ring, env_ids]
            a_cand = self.prev_actions[cand_ring, env_ids]

            earliest_state = torch.where(same_ep.unsqueeze(-1), s_cand, earliest_state)
            earliest_action = torch.where(same_ep.unsqueeze(-1), a_cand, earliest_action)

            hist_states[:, slot] = earliest_state
            hist_actions[:, slot] = earliest_action

        return ImaginationStartBatch(
            states=states,
            prev_actions=prev_actions,
            motion_ids=motion_ids,
            time_steps=time_steps,
            xi=xi,
            feet_air_time=feet_air,
            hist_states=hist_states,
            hist_last_actions=hist_actions,
        )

    @torch.no_grad()
    def export_recent_slice(self, n_rows: int) -> dict[str, Any]:
        """Export the `n_rows` most recently written ring rows for 2-GPU Actor -> Learner pipeline sync."""
        k = min(max(0, int(n_rows)), self.size, self.capacity)
        if k == 0:
            return {"k": 0, "ptr": self.ptr, "size": self.size, "tensors": {}}
        rows = (torch.arange(k, device=self.device, dtype=torch.long) + (self.ptr - k)) % self.capacity
        tensors = {name: getattr(self, name).index_select(0, rows) for name in self._RING_TENSOR_ATTRS}
        return {"k": k, "ptr": self.ptr, "size": self.size, "tensors": tensors}

    @torch.no_grad()
    def import_recent_slice(self, payload: dict[str, Any]) -> None:
        """Ingest `export_recent_slice` rows onto `self.device` (handles ring wrap-around & cross-GPU transfer)."""
        k = int(payload.get("k", 0))
        if k <= 0:
            return
        ptr = int(payload["ptr"])
        size = int(payload["size"])
        rows = (torch.arange(k, device=self.device, dtype=torch.long) + (ptr - k)) % self.capacity
        src_tensors: dict[str, Tensor] = payload["tensors"]
        for name in self._RING_TENSOR_ATTRS:
            dst_t: Tensor = getattr(self, name)
            src_t = src_tensors[name]
            if src_t.device != self.device or src_t.dtype != dst_t.dtype:
                use_nb = (self.device.type == "cuda") and (src_t.device.type == "cuda")
                src_t = src_t.to(device=self.device, dtype=dst_t.dtype, non_blocking=use_nb)
            dst_t.index_copy_(0, rows, src_t)
        self.ptr = ptr
        self.size = size
        self._wm_cache_valid = False
