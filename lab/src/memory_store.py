from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}

_QUESTION_PREFIX_RE = re.compile(
    r"^(?:bạn có|mình có|tôi có|hiện tại mình|mình tên gì|tên mình là gì|"
    r"mình đang ở đâu|mình làm nghề gì|đồ uống.*là gì|món ăn.*là gì|"
    r"bạn thử nhớ lại|nhắc lại (?:giúp|style|xem)|tóm tắt ngắn về mình)",
    re.IGNORECASE,
)

_QUESTION_PHRASE_RE = re.compile(
    r"(?:phải không|có phải|không nhỉ|là gì|ở đâu|tên gì|làm nghề gì|con gì|như thế nào)\b",
    re.IGNORECASE,
)

_NAME_PATTERNS = (
    re.compile(
        r"(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?([A-ZÀ-ỴĐ][^\.,;!?\n]{0,40}?)(?=\s*(?:,|\.|;|$|\bvà\b|\bhiện\b|\bđang\b|\bở\b|\blàm\b|\bchứ\b|\bnhưng\b))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:tên\s+(?:mình|tôi)\s+là|(?<=:\s)tên\s+|(?<=,\s)tên\s+)([A-ZÀ-ỴĐ][^\.,;!?\n]{0,40}?)(?=\s*(?:,|\.|;|$|\bvà\b|\bhiện\b|\bđang\b|\bở\b|\blàm\b|\bnghề\b|\bchứ\b|\bnhưng\b))",
        re.IGNORECASE,
    ),
)

_PROFESSION_NEGATION_RE = re.compile(
    r"(?:chỉ là câu đùa|đùa với|nói đùa|không còn làm|đừng nói|thông tin cũ|hay là chuyển sang|case nghề nghiệp)",
    re.IGNORECASE,
)

_PROFESSION_PATTERNS = (
    re.compile(
        r"(?:giờ\s+)?chuyển sang(?:\s+làm)?\s+([A-Za-zÀ-ỴĐ0-9][A-Za-zÀ-ỴĐ0-9\s\-/+]{1,40}?)(?=\s*(?:,|\.|;|$|\bcho\b|\bnữa\b|\bnhé\b|\bđể\b|\bchứ\b|\bnhưng\b|\bcòn\b|\bvì\b|\bkhông\b))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện tại)?(?:\s+của mình|\s+của tôi)?(?:\s+thì)?(?:\s+vẫn)?\s+là|(?<=:\s)nghề\s+|(?<=,\s)nghề\s+)\s*([A-Za-zÀ-ỴĐ0-9][A-Za-zÀ-ỴĐ0-9\s\-/+]{1,40}?)(?=\s*(?:,|\.|;|$|\bcho\b|\bnữa\b|\bnhé\b|\bđể\b|\bchứ\b|\bnhưng\b|\bcòn\b|\bvì\b|\bkhông\b))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:mình|tôi|và)\s+(?:đang\s+làm|vẫn\s+làm|làm)\s+([A-Za-zÀ-ỴĐ0-9][A-Za-zÀ-ỴĐ0-9\s\-/+]{1,40}?)(?=\s*(?:,|\.|;|$|\bcho\b|\bnữa\b|\bnhé\b|\bđể\b|\bchứ\b|\bnhưng\b|\bcòn\b|\bvì\b|\bở\b|\btại\b|\btrong\b|\bkhông\b))",
        re.IGNORECASE,
    ),
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "bài",
    "sạch",
    "rõ",
    "đúng",
    "sai",
    "gì",
    "thêm",
    "lại",
    "quen",
    "nơi",
    "ví dụ",
    "một",
)

_LOCATION_NEG_BEFORE_RE = re.compile(
    r"(?:không còn ở|không sống ở|không phải nơi ở|lúc đầu[^,;.]*|trước đó[^,;.]*|"
    r"nhắc lại[^,;.]*|ví dụ cũ|đừng lấy[^,;.]*|từ\s+$|từ\s+\w+\s+sang\s+$)",
    re.IGNORECASE,
)

_LOCATION_NEG_AFTER_RE = re.compile(
    r"^\s*(?:chỉ là nơi|đi họp|là nơi[^,;.]*họp|công tác|không phải nơi ở|như ví dụ cũ)",
    re.IGNORECASE,
)

_LOCATION_POS_STRONG_RE = re.compile(
    r"(?:giờ[^,;.]*(?:ở|sống ở|sang)|hiện tại[^,;.]*(?:là|ở|sống ở)|hiện\s+ở|"
    r"chuyển sang(?:\s+sống)?\s+ở?|cập nhật[^,;.]*sang|sang\s+$|"
    r"đang sống ở|đang ở|đang làm việc ở|vẫn ở|nơi ở hiện tại là)\s*$",
    re.IGNORECASE,
)

_LOCATION_POS_BASE_RE = re.compile(r"(?:mình|tôi|sống)\s+ở\s*$", re.IGNORECASE)

_LOCATION_FALLBACK_RE = re.compile(
    r"(?:đang sống ở|đang ở|chuyển sang(?:\s+sống)?\s+ở|nơi ở hiện tại là|mình ở|tôi ở)\s+"
    r"([A-ZÀ-ỴĐ][A-Za-zÀ-ỴĐ0-9\s\.\-]{1,30}?)(?=\s*(?:,|\.|;|$|\bvà\b|\bchứ\b|\bnhưng\b|\btrong\b|\bvài\b|\bmỗi\b|\bđể\b))",
    re.IGNORECASE,
)

_DRINK_WORDS = ("cà phê", "trà", "matcha", "latte", "espresso", "sinh tố", "nước ép", "cacao", "bạc xỉu")
_TECH_KEYWORDS = (
    "python",
    "ai",
    "mlops",
    "rag",
    "agent",
    "benchmark",
    "memory",
    "async",
    "evaluation",
    "llm",
    "machine learning",
    "deep learning",
    "backend",
    "data",
    "pipeline",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        cleaned = user_id.strip()
        if (
            not cleaned
            or cleaned in {".", ".."}
            or cleaned.startswith(".")
            or any(token in cleaned for token in ("/", "\\", ":", "\x00", ".."))
        ):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        root_resolved = self.root_dir.resolve()
        candidate = self.root_dir / cleaned / "User.md"
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured bullet facts from `User.md`."""

        content = self.read_text(user_id)
        result: dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped.startswith("- ") or ":" not in stripped:
                continue
            label_part, value_part = stripped[2:].split(":", 1)
            label_norm = normalize_text(label_part).casefold()
            value = normalize_text(value_part)
            if not value:
                continue
            key = _LABEL_TO_KEY.get(label_norm)
            if key is None and label_norm in PROFILE_FIELDS:
                key = label_norm
            if key is not None:
                result[key] = value
        return result

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Merge extracted facts into `User.md`, replacing old values on correction."""

        if not updates:
            return None
        current = self.facts(user_id)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key == "interests" and key in current:
                current[key] = _merge_comma_items(current[key], clean_val)
            elif key == "response_style" and key in current:
                if clean_val.casefold() not in current[key].casefold():
                    if current[key].casefold() in clean_val.casefold():
                        current[key] = clean_val
                    else:
                        current[key] = _merge_comma_items(current[key], clean_val)
            else:
                current[key] = clean_val

        lines = [f"# User Profile: {user_id}", ""]
        for key, label in PROFILE_FIELDS.items():
            if key in current:
                lines.append(f"- {label}: {current[key]}")
        for key, value in current.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- {key}: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _merge_comma_items(existing: str, incoming: str) -> str:
    parts = [p.strip() for p in re.split(r",|\bvà\b", f"{existing}, {incoming}") if p.strip()]
    seen: set[str] = set()
    unique: list[str] = []
    for item in parts:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return ", ".join(unique)


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    if not s:
        return True
    if s.endswith("?"):
        return True
    if _QUESTION_PREFIX_RE.search(s) and ":" not in s:
        return True
    if _QUESTION_PHRASE_RE.search(s) and not re.search(r"(?:là|ở|thích|muốn|tên|nghề)\s+[^?]+:", s):
        # Allow declarative sentences that happen to contain "là gì" in a non-question meta clause?
        # Safer: treat explicit question phrases without a declarative statement marker as questions.
        if not re.search(r"\b(?:mình tên|mình đang sống|mình ở|chuyển sang|đồ uống yêu thích là|món ăn yêu thích là)\b", s, re.IGNORECASE):
            return True
    return False


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = normalize_text(match.group(1)).strip(" ,.;:!?")
        if not candidate or len(candidate) > 40:
            continue
        lower = candidate.casefold()
        if lower in {"gì", "bơ"} or any(w in lower for w in ("là gì", "nghề", "nơi ở")):
            continue
        return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    lower = sentence.casefold()
    if "ví dụ cũ" in lower or "đừng lấy" in lower:
        return None
    if not any(cue in lower for cue in ("ở ", "sống", "chuyển sang", "cập nhật", "nơi ở", "làm việc ở")):
        return None

    locations = find_known_locations(sentence)
    best_loc: str | None = None
    best_score = 0

    for loc, pos in locations:
        prefix = sentence[max(0, pos - 45) : pos]
        suffix = sentence[pos + len(loc) : min(len(sentence), pos + len(loc) + 45)]
        score = 0

        if _LOCATION_NEG_AFTER_RE.search(suffix):
            score -= 6
        if _LOCATION_NEG_BEFORE_RE.search(prefix):
            score -= 5
        if _LOCATION_POS_STRONG_RE.search(prefix):
            score += 4
        elif _LOCATION_POS_BASE_RE.search(prefix):
            score += 2
        elif re.search(r"\b(?:ở|sang)\s*$", prefix, re.IGNORECASE):
            score += 1

        # Explicitly reject "không còn ở <loc>" or "không sống ở <loc>"
        if re.search(r"(?:không còn|không sống|không phải)\s+(?:ở\s+)?$", prefix, re.IGNORECASE):
            score = -10
        if re.search(r"\btừ\s+$", prefix, re.IGNORECASE) and re.search(r"^\s*sang\b", suffix, re.IGNORECASE):
            score = -10
        if "chứ không còn ở" in prefix.casefold():
            score = -10

        if score > best_score:
            best_score = score
            best_loc = loc

    if best_loc is not None:
        return best_loc

    # Fallback for cities not in KNOWN_LOCATIONS
    if any(noise in lower for noise in ("chỉ là nơi", "đi họp", "công tác", "không sống ở", "không còn ở")):
        return None
    match = _LOCATION_FALLBACK_RE.search(sentence)
    if match:
        candidate = normalize_text(match.group(1)).strip(" ,.;:!?")
        if candidate and candidate.casefold() not in {"đó", "đây", "đâu", "quán cà phê"}:
            return candidate
    return None


def _extract_profession(sentence: str) -> str | None:
    clauses = re.split(r"(?:,|;|\bchứ\b|\bnhưng\b)", sentence)
    best: str | None = None
    for clause in clauses:
        part = normalize_text(clause)
        if not part or _PROFESSION_NEGATION_RE.search(part):
            continue
        for pattern in _PROFESSION_PATTERNS:
            match = pattern.search(part)
            if not match:
                continue
            candidate = normalize_text(match.group(1)).strip(" ,.;:!?")
            low = candidate.casefold()
            if not candidate or len(candidate) < 3:
                continue
            if any(low == p or low.startswith(p + " ") for p in _NON_PROFESSION_PREFIXES):
                continue
            if any(bad in low for bad in ("thông tin", "câu đùa", "ví dụ", "như cũ", "bài", "nơi ở")):
                continue
            best = candidate
            break
    return best


def _extract_response_style(sentence: str) -> str | None:
    lower = sentence.casefold()
    if not any(k in lower for k in ("trả lời", "style", "kiểu trả lời", "cách giải thích")):
        return None
    if not any(k in lower for k in ("muốn", "thích", "hãy", "giữ nguyên", "dạng", "style trả lời")):
        return None
    if any(k in lower for k in ("nhắc lại", "hỏi lại", "nhớ luôn style")) and "ngắn" not in lower and "bullet" not in lower:
        return None

    # Capture rich style phrase
    patterns = (
        re.compile(r"(?:style trả lời[^:]*:\s*)([^\n\.!]+)", re.IGNORECASE),
        re.compile(r"(?:trả lời|theo dạng|cách giải thích)\s+((?:ngắn gọn|3 bullet|thành bullet|thành 3 bullet|ngắn)[^\n\.!]*)", re.IGNORECASE),
        re.compile(r"(?:style trả lời)\s+((?:ngắn gọn|3 bullet)[^\n\.!]*)", re.IGNORECASE),
    )
    for pattern in patterns:
        match = pattern.search(sentence)
        if match:
            candidate = normalize_text(match.group(1)).strip(" ,.;:!?")
            # Avoid overwriting with vague trailing reference
            if candidate and len(candidate) >= 6:
                return candidate
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    lower = sentence.casefold()
    match = re.search(
        r"đồ uống yêu thích(?:\s+của mình|\s+của tôi)?\s+là\s+([^.,;!?\n]+)",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return normalize_text(match.group(1)).strip(" ,.;:!?")

    if any(w in lower for w in _DRINK_WORDS) and any(k in lower for k in ("thích", "uống")):
        for word in _DRINK_WORDS:
            m = re.search(rf"({re.escape(word)}[^.,;!?\n]*?)(?=\s*(?:,|\.|;|$|\bnhưng\b|\bnhư cũ\b|\brồi\b|\bđể\b|\bvà\b))", sentence, re.IGNORECASE)
            if m:
                candidate = normalize_text(m.group(1)).strip(" ,.;:!?")
                if len(candidate) <= 35:
                    return candidate
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    match = re.search(
        r"(?:món ăn yêu thích(?:\s+của mình|\s+của tôi)?\s+là|ăn\s+([^.,;!?\n]+?)\s+và thấy đúng là món ruột)\s*([^.,;!?\n]*)",
        sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    val = match.group(1) if match.group(1) else match.group(2)
    return normalize_text(val).strip(" ,.;:!?") or None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(
        r"(?:mình nuôi|tôi nuôi|nhà mình nuôi|có nuôi)\s+(?:một\s+)?([^.,;!?\n]+)",
        sentence,
        re.IGNORECASE,
    )
    if match:
        return normalize_text(match.group(1)).strip(" ,.;:!?")
    return None


def _extract_interests(sentence: str) -> str | None:
    lower = sentence.casefold()
    if not any(k in lower for k in ("thích", "quan tâm", "đang học thêm về")):
        return None
    if not any(t in lower for t in _TECH_KEYWORDS):
        return None
    match = re.search(
        r"(?:quan tâm(?:\s+nhiều)?\s+đến|mình thích|tôi thích|đang học thêm về)\s+([^.!?\n]+)",
        sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = normalize_text(match.group(1)).strip(" ,.;:!?")
    # Remove drink items or style clauses from technical interests
    parts = [p.strip() for p in re.split(r",|\bvà\b", raw) if p.strip()]
    tech_parts = [
        p
        for p in parts
        if any(t in p.casefold() for t in _TECH_KEYWORDS)
        and not any(d in p.casefold() for d in _DRINK_WORDS)
        and "cách giải thích" not in p.casefold()
        and "cách trình bày" not in p.casefold()
    ]
    if not tech_parts:
        return None
    return ", ".join(tech_parts)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = style

        drink = _extract_favorite_drink(sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _extract_favorite_food(sentence)
        if food:
            updates["favorite_food"] = food

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet

        interests = _extract_interests(sentence)
        if interests:
            if "interests" in updates:
                updates["interests"] = _merge_comma_items(updates["interests"], interests)
            else:
                updates["interests"] = interests

    return updates


def _condense_text(text: str, max_chars: int = 96) -> str:
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    preserved_facts: dict[str, str] = {}
    notes: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not content or not content.strip():
            continue

        if role == "summary":
            for raw_line in content.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("- [Fact] ") and ":" in line:
                    k_part, v_part = line[len("- [Fact] ") :].split(":", 1)
                    preserved_facts[k_part.strip()] = v_part.strip()
                elif line.startswith("- "):
                    notes.append(line[2:].strip())
                else:
                    notes.append(line)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for key, value in extracted.items():
                label = PROFILE_FIELDS.get(key, key)
                preserved_facts[label] = value

        snippet = _condense_text(content, max_chars=96)
        if snippet:
            notes.append(f"{role}: {snippet}")

    # Deduplicate notes keeping the most recent ones up to max_items
    seen: set[str] = set()
    deduped_notes: list[str] = []
    for note in reversed(notes):
        key = note.casefold()
        if key not in seen:
            seen.add(key)
            deduped_notes.append(note)
    deduped_notes.reverse()
    kept_notes = deduped_notes[-max_items:] if max_items > 0 else []

    lines: list[str] = []
    for label, value in preserved_facts.items():
        lines.append(f"- [Fact] {label}: {value}")
    for note in kept_notes:
        lines.append(f"- {note}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        if self._context_tokens(thread_state) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            prev_summary = str(thread_state["summary"])
            to_summarize: list[dict[str, str]] = []
            if prev_summary:
                to_summarize.append({"role": "summary", "content": prev_summary})
            to_summarize.extend(older)

            thread_state["summary"] = summarize_messages(to_summarize)
            thread_state["messages"] = recent
            thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        return {
            "messages": list(thread_state["messages"]),
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


def answer_from_facts(message: str, facts: dict[str, str], *, fallback_empty: str) -> str:
    """Build a concise deterministic answer to recall questions using available facts."""

    q = normalize_text(message).casefold()
    requested: list[str] = []

    if any(k in q for k in ("tên", "là ai", "biết ", "tóm tắt")):
        requested.append("name")
    if any(k in q for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình", "sống tại")):
        requested.append("location")
    if any(k in q for k in ("nghề", "làm nghề", "công việc", "tóm tắt")):
        requested.append("profession")
    if any(k in q for k in ("style", "kiểu trả lời", "cách trả lời")):
        requested.append("response_style")
    if any(k in q for k in ("quan tâm", "kỹ thuật", "tóm tắt", "là ai")):
        requested.append("interests")
    if any(k in q for k in ("đồ uống", "thức uống")):
        requested.append("favorite_drink")
    if any(k in q for k in ("món ăn", "món ruột")):
        requested.append("favorite_food")
    if any(k in q for k in ("nuôi", "thú cưng", "con gì")):
        requested.append("pet")

    # Preserve order and deduplicate
    ordered_keys = list(dict.fromkeys(requested))
    if not ordered_keys:
        if not _is_question(message):
            return "Mình đã ghi nhận thông tin bạn vừa chia sẻ."
        # General recall question without specific keyword: summarize known facts if any
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts]

    parts: list[str] = []
    for key in ordered_keys:
        val = facts.get(key)
        if val:
            label = PROFILE_FIELDS.get(key, key)
            parts.append(f"{label}: {val}")

    if not parts:
        return fallback_empty
    return "; ".join(parts) + "."

