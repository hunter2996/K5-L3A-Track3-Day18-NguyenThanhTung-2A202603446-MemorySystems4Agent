from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated offline config with a low compact threshold for tests."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return dataclasses.replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and path-contained."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written = store.write_text("alice", "# Profile\n- City: Hải Phòng\n- Note: Hải Phòng\n")
    assert written == store.path_for("alice")
    assert store.file_size("alice") > 0

    # Replace only the first occurrence
    assert store.edit_text("alice", "Hải Phòng", "Cần Thơ") is True
    updated = store.read_text("alice")
    assert "- City: Cần Thơ" in updated
    assert "- Note: Hải Phòng" in updated

    # Missing target must return False without modifying content
    assert store.edit_text("alice", "không tồn tại", "X") is False
    assert store.read_text("alice") == updated

    # Path traversal must be rejected
    with pytest.raises(ValueError):
        store.path_for("../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while keeping recent messages and early facts."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("student_u1", "thread_long", "Mình tên là Minh Quân.")
    for i in range(10):
        agent.reply(
            "student_u1",
            "thread_long",
            f"Ghi chú thảo luận dài về kiến trúc bộ nhớ agent và tối ưu ngữ cảnh số {i}. " * 4,
        )
    agent.reply("student_u1", "thread_long", "Tin nhắn gần nhất để giữ lại.")

    assert agent.compaction_count("thread_long") > 0
    scoped = agent._scoped_thread_id("student_u1", "thread_long")
    ctx = agent.compact_memory.context(scoped)
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh quân" in ctx["summary"].casefold()
    assert len(ctx["messages"]) <= cfg.compact_keep_messages
    assert any("Tin nhắn gần nhất để giữ lại." in m["content"] for m in ctx["messages"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across threads and instance restarts while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Thu Hà. Mình đang sống ở Đà Lạt và làm data engineer."
    baseline.reply("thu_ha", "session_1", intro)
    advanced.reply("thu_ha", "session_1", intro)

    # Baseline remembers within the same thread
    same_thread = baseline.reply("thu_ha", "session_1", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "thu hà" in same_thread and "đà lạt" in same_thread

    # Baseline forgets on a fresh thread
    fresh_base = baseline.reply("thu_ha", "session_2", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "thu hà" not in fresh_base and "đà lạt" not in fresh_base

    # Advanced remembers even after creating a brand-new instance
    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    fresh_adv = restarted_advanced.reply("thu_ha", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "thu hà" in fresh_adv
    assert "đà lạt" in fresh_adv
    assert "data engineer" in fresh_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes significantly fewer prompt tokens than Baseline on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for i in range(24):
        turn = (f"Bối cảnh thử nghiệm hội thoại dài lượt {i} để đo tổng lượng prompt xử lý. " * 6).strip()
        baseline.reply("perf_user", "long_perf", turn)
        advanced.reply("perf_user", "long_perf", turn)

    assert advanced.compaction_count("long_perf") > 0
    assert baseline.compaction_count("long_perf") == 0
    assert 0 < advanced.prompt_token_usage("long_perf") < baseline.prompt_token_usage("long_perf")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Out-of-dataset check: corrections overwrite stale facts and jokes/meetings are ignored."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_ext", "t1", "Mình tên là Quang Huy. Mình đang sống ở Hải Phòng và làm data analyst.")
    agent.reply("u_ext", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("u_ext", "t1", "Mình không còn làm data analyst nữa, giờ chuyển sang data engineer.")
    agent.reply("u_ext", "t1", "Vũng Tàu chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_ext", "t1", "Designer chỉ là câu đùa, nghề của mình vẫn là data engineer.")
    agent.reply("u_ext", "t2", "Mình có sống ở Hải Phòng không?")

    answer = agent.reply("u_ext", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "cần thơ" in answer and "data engineer" in answer
    assert "hải phòng" not in answer and "vũng tàu" not in answer
    assert "data analyst" not in answer and "designer" not in answer


def test_user_isolation_with_shared_thread_id(tmp_path: Path) -> None:
    """Out-of-dataset check: two users using the same thread_id must not leak facts or context."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_x", "shared_tid", "Mình tên là Bảo Ngọc. Mình đang sống ở Quy Nhơn.")
    agent.reply("user_y", "shared_tid", "Mình tên là Gia Huy. Mình đang sống ở Vinh.")

    ans_x = agent.reply("user_x", "check_tid", "Mình tên gì và đang ở đâu?")["response"].casefold()
    ans_y = agent.reply("user_y", "check_tid", "Mình tên gì và đang ở đâu?")["response"].casefold()

    assert "bảo ngọc" in ans_x and "quy nhơn" in ans_x
    assert "gia huy" not in ans_x and "vinh" not in ans_x
    assert "gia huy" in ans_y and "vinh" in ans_y
    assert "bảo ngọc" not in ans_y and "quy nhơn" not in ans_y
