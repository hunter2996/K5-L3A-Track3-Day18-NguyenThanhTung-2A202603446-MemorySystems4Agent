from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    @staticmethod
    def _scoped_thread_id(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_ids = self._thread_keys.get(thread_id)
        if not scoped_ids:
            return 0
        return sum(self.compact_memory.compaction_count(key) for key in scoped_ids)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1-2. Extract stable facts and persist to User.md
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message to user-scoped compact memory thread
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(scoped_id)
        self.compact_memory.append(scoped_id, "user", message)

        # 4. Measure prompt context from User.md + summary + recent messages (message included once)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response from persisted memory
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token counters
        self.compact_memory.append(scoped_id, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped_id)
        summary = str(ctx["summary"])
        messages = ctx["messages"]
        assert isinstance(messages, list)

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        _ = thread_id
        persisted_facts = self.profile_store.facts(user_id)
        return answer_from_facts(
            message,
            persisted_facts,
            fallback_empty="Mình chưa có thông tin này trong hồ sơ của bạn.",
        )

    def _maybe_build_langchain_agent(self):
        """Optional bonus live mode placeholder."""

        raise NotImplementedError
