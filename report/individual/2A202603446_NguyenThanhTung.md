# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## 1. Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Thanh Tùng
- **MSSV:** 2A202603446
- **Repo:** `https://github.com/hunter2996/K5-L3A-Track3-Day18-NguyenThanhTung-2A202603446-MemorySystems4Agent`
- **Commit gốc trước khi hoàn thiện:** `fab9df1` (cập nhật commit mới nhất sau khi commit toàn bộ CP1–CP5)
- **Môi trường chạy thực tế:** Python `3.12.10`, Windows 10 (`Microsoft Windows NT 10.0.19045.0`)
- **Lệnh cài đặt và kiểm chứng từ root repo:**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.venv\Scripts\python.exe lab/src/benchmark.py
.venv\Scripts\python.exe lab/tools/test_lab.py -q
```

---

## 2. Thiết kế CP1–CP3

### Kiến trúc 3 lớp Memory
Hệ thống tách rõ 3 lớp nhớ với phạm vi và vòng đời độc lập:
1. **Short-term / Recent messages (trong thread):** giữ nguyên văn các lượt hội thoại gần nhất (`keep_messages`, mặc định `4`) để xử lý ngữ cảnh tiếp nối.
2. **Compact / Summary memory (trong thread dài):** `CompactMemoryManager` trong `lab/src/memory_store.py` theo dõi tổng token của `summary + messages`. Khi vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, phần tin nhắn cũ được chuyển sang `summarize_messages()`, kế thừa `summary` trước đó, chỉ giữ lại `keep_messages` tin nhắn gần nhất và tăng bộ đếm `compactions`.
3. **Persistent memory (`User.md` trên đĩa):** `UserProfileStore` lưu hồ sơ bền vững cho từng `user_id` tại `<state_dir>/profiles/<user_id>/User.md`, tồn tại độc lập với vòng đời instance `AdvancedAgent`.

### Token Estimator & Định dạng `User.md`
- `estimate_tokens(text)` trong `lab/src/memory_store.py` dùng chung cho cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager`: trả về `0` với chuỗi rỗng/khoảng trắng, và `max(1, (len(cleaned) + 3) // 4)` (số nguyên dương xác định) cho chuỗi có nội dung.
- `UserProfileStore` cài đặt đầy đủ `path_for`, `read_text`, `write_text`, `edit_text` (chỉ thay lần xuất hiện đầu tiên, trả `False` nếu không tìm thấy), `file_size`, kèm `facts()` và `upsert_facts()`.
- **Định dạng hồ sơ:** Markdown có tiêu đề `# User Profile: <user_id>` và các dòng `- <Nhãn theo PROFILE_FIELDS>: <giá trị>`.
- **Bảo vệ đường dẫn:** `path_for(user_id)` từ chối bằng `ValueError` mọi ID rỗng, bắt đầu bằng `.`, chứa `/`, `\`, `:`, `..`, `\x00`, đồng thời kiểm tra phòng vệ `candidate.resolve().is_relative_to(root_dir.resolve())` để không bao giờ ghi/đọc thoát khỏi thư mục `profiles`.

### Trích xuất Fact, Correction và Lọc nhiễu
- `extract_profile_updates(message)` dùng `split_sentences`, `normalize_text` và `find_known_locations` từ `vi_text.py`.
- **Bỏ câu hỏi:** `_is_question()` lọc câu kết thúc bằng `?` và các mẫu câu hỏi tiếng Việt (`phải không`, `là gì`, `ở đâu`, `nhắc lại...`) để câu hỏi không ghi đè hồ sơ.
- **Xử lý correction & nhiễu:**
  - Với `location`, `_extract_location()` chấm điểm từng địa danh theo ngữ cảnh trái/phải: cộng điểm cho tín hiệu hiện tại (`giờ đang ở`, `chuyển sang`, `cập nhật từ ... sang`, `nơi ở hiện tại là`) và trừ điểm mạnh cho phủ định/nhiễu (`không còn ở`, `chỉ là nơi đi họp`, `không sống ở đó`, `ví dụ cũ`, `đừng lấy`).
  - Với `profession`, `_extract_profession()` tách theo mệnh đề và loại bỏ các mệnh đề phủ định hoặc đùa (`không còn làm`, `chỉ là câu đùa`, `đừng nói ... nữa`).
  - Trong `upsert_facts()`, các trường loại trừ lẫn nhau (`name`, `location`, `profession`) sẽ **ghi đè** giá trị cũ bằng giá trị mới; các sở thích mang tính bổ sung (`interests`, `response_style`) được hợp nhất có khử trùng lặp.

### Đối chứng Baseline vs. Advanced & Cô lập User/Thread
- `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, không chia sẻ dữ liệu qua `user_id` giữa các thread. Mỗi lượt cộng `prompt_tokens` trên toàn bộ lịch sử `session.messages` của thread đó.
- `AdvancedAgent` (`lab/src/agent_advanced.py`) cô lập thread trong `CompactMemoryManager` bằng khóa `f"{user_id}::{thread_id}"` để hai user dùng cùng tên `thread_id` không lẫn lịch sử; luồng xử lý mỗi lượt tuân thủ thứ tự: `extract_profile_updates` → `upsert_facts` → `append(user)` → `_estimate_prompt_context_tokens` (gồm `User.md + summary + recent`, tính message hiện tại đúng một lần) → `_offline_response` (đọc từ `User.md`) → `append(assistant)` → cộng counter.

---

## 3. Hai bảng benchmark CP4

Kết quả chạy thật từ `python lab/src/benchmark.py` (lưu tại `lab/results/benchmark.txt`):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3080 | 13631 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3385 | 25608 | 1.00 | 4.96 | 635 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2686 | 22218 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2932 | 9376 | 1.00 | 4.67 | 569 | 13 |

### Công thức chấm điểm và giao thức đo
- **Cross-session recall:** chuẩn hóa Unicode `NFC` và `.casefold()` cả câu trả lời lẫn từng chuỗi trong `expected_contains`. Khớp đủ tất cả = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
- **Response quality (0–5, heuristic offline):**
  - Độ phủ recall: `3.5 * recall_points(answer, expected)` (tối đa `3.5`).
  - Độ gọn/đầy đủ: `+1.0` nếu `10 <= len(answer) <= 280`, ngược lại `+0.5` nếu khác rỗng.
  - Tính trực tiếp (không né tránh): `+0.5` nếu `recall > 0` và câu trả lời không chứa cụm từ từ chối (`"chưa có thông tin"`, `"không biết"`).
  - *Giới hạn:* Đây chỉ là heuristic đo độ phủ chuỗi và độ dài, **không** thay thế đánh giá ngữ nghĩa hay chất lượng diễn đạt của LLM thật.
- **Phạm vi cộng chỉ số & state sạch:** Mỗi suite chạy trong một `tempfile.TemporaryDirectory()` riêng (thay `state_dir` bằng `dataclasses.replace`), tạo mới cả hai agent với `force_offline=True`. Sau từng conversation, mỗi câu hỏi recall được hỏi trên một thread mới riêng (`<conv_id>::recall-<idx>`). Cả `Agent tokens only`, `Prompt tokens processed` và `Compactions` đều cộng tổng trên toàn bộ training thread và recall thread.
- **Đối chiếu 2 lần chạy:** Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả **trùng khớp 100%** ở mọi ô trên cả hai bảng, xác nhận tính xác định và state sạch.

---

## 4. Phân tích và test CP5

### Phân tích hành vi và trade-off
- **Recall qua instance mới:** Ở cả Standard và Stress, Baseline đạt `0.00` recall vì mỗi câu recall chạy trên thread mới và Baseline không có bộ nhớ bền vững. Advanced đạt `1.00` recall ở cả hai suite nhờ đọc lại `User.md` từ đĩa.
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)?** Ở Standard, mỗi conversation chỉ dài ~10 lượt ngắn nên không vượt ngưỡng `600` token (`Compactions = 0`). Tuy nhiên ở mọi lượt, Advanced đều nạp thêm `User.md` vào prompt context, khiến tổng `Prompt tokens processed` tăng từ `13631` lên `25608` (+87.9%). Đây là chi phí cố định (overhead) của persistent memory khi hội thoại ngắn.
- **Compact giảm prompt load ở thread dài (Stress):** Ở Stress, các lượt rất dài khiến Baseline phải gửi lặp lại toàn bộ lịch sử tăng dần theo hàm bậc hai (`22218` prompt tokens). Advanced kích hoạt `13` lần compact, giữ lại `4` tin nhắn gần nhất + bản tóm tắt gọn, giảm tổng prompt xuống còn `9376` token (**giảm 57.8%**) trong khi vẫn giữ `1.00` recall.
- **Memory growth và giới hạn của hệ thống:**
  - `User.md` tăng lên `635` bytes (Standard) và `569` bytes (Stress). Đáng chú ý, việc hợp nhất nhiều cụm `response_style` làm một câu trả lời ở Stress vượt nhẹ ngưỡng `280` ký tự, khiến `Response quality` giảm nhẹ từ `5.00` xuống `4.67` — minh họa trực tiếp trade-off giữa việc tích lũy hồ sơ dài và độ cô đọng.
  - **Rủi ro fact sai & mất thông tin khi compact:** Extraction dựa trên heuristic/regex dễ bỏ sót cách diễn đạt lạ hoặc nhầm ngữ cảnh phức tạp; `summarize_messages` tuy bảo toàn được các dòng `[Fact]` nhưng vẫn có thể mất chi tiết phụ của các đoạn tin tức dài sau nhiều vòng nén.
  - **Giới hạn của so khớp chuỗi & offline mode:** `recall_points` chỉ kiểm tra chuỗi con (nên một câu trả lời liệt kê cả fact cũ lẫn mới vẫn có thể đạt `1.0` nếu không có test kiểm tra loại trừ như `test_correction_questions_and_noise`), và `estimate_tokens` chỉ là ước lượng tuyến tính theo ký tự, không phải hóa đơn tokenizer thực của API.

### Test cá nhân và bằng chứng kiểm chứng
File `lab/tests/student/test_agents.py` gồm 4 test cốt lõi bắt buộc và 2 test mở rộng ngoài dataset:
1. `test_user_markdown_read_write_edit`: kiểm tra đọc rỗng, ghi file, `edit_text` chỉ thay 1 lần, trả `False` khi không thấy chuỗi, `file_size`, và từ chối path traversal (`../escape`).
2. `test_compact_trigger`: giảm ngưỡng compact còn `120` token, xác nhận `compaction_count > 0`, `summary` khác rỗng và vẫn giữ fact sớm (`Minh Quân`), đồng thời giữ đúng `keep_messages` gần nhất.
3. `test_cross_session_recall`: xác nhận Baseline nhớ cùng thread nhưng quên thread mới; Advanced tạo lại instance mới vẫn nhớ tên, nơi ở, nghề nghiệp.
4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh trực tiếp trên chuỗi 24 lượt dài, xác nhận `0 < advanced.prompt_token_usage < baseline.prompt_token_usage`.
5. `test_correction_and_noise_outside_dataset` (ngoài dataset): kiểm tra đính chính `Hải Phòng → Cần Thơ`, `data analyst → data engineer`, bỏ qua nơi đi họp (`Vũng Tàu`), câu đùa (`Designer`) và câu hỏi.
6. `test_user_isolation_with_shared_thread_id` (ngoài dataset): hai user dùng chung `thread_id` nhưng không rò rỉ fact sang nhau.

- Log autograder: `lab/results/pytest-core.txt` (`27 passed`).
- Log test cá nhân: `lab/results/pytest-student.txt` (`6 passed`).
- Kiểm tra toàn bộ suite (`python lab/tools/test_lab.py -q`): `53 passed`; `check_frozen.py`: `FROZEN OK: 39/39 protected files match.`

### Lỗi thực tế đã phát hiện và khắc phục
1. **Thiếu mẫu câu hỏi nơi ở trong `answer_from_facts`:** Khi chạy `cp3`, test `test_advanced_recalls_after_instance_restart` hỏi *"Tên mình và nơi mình đang sống là gì?"* và fail vì bộ từ khóa chỉ có `"nơi ở"`, `"ở đâu"`, `"sống ở"` mà thiếu `"đang sống"`/`"nơi mình"`. Sau khi bổ sung, `cp3` pass `6/6`.
2. **Ghi đè mất preference ở `conv-02`:** Lần chạy benchmark đầu tiên đạt `0.93` recall ở Standard vì câu *"hãy trả lời thành bullet ngắn..."* ở `conv-02` ghi đè mất cụm `"ngắn gọn"` đã lưu ở `conv-01`. Đã sửa `UserProfileStore.upsert_facts()` để phân biệt trường ghi đè (`location`, `profession`) với trường sở thích bổ sung (`interests`, `response_style`). Sau khi sửa, Standard recall tăng từ `0.93` lên `1.00` và toàn bộ `53/53` test đều pass.

---

## 5. Bonus và tự đánh giá

- **Phần Bonus (B1–B3):** Không thực hiện (chỉ tập trung hoàn thiện và kiểm chứng đầy đủ 100 điểm bắt buộc chạy offline).
- **Tự đánh giá theo Rubric:**
  - **Phần bắt buộc (C1–C10):** `100 / 100` (C1: 5/5, C2: 10/10, C3: 15/15, C4: 10/10, C5: 15/15, C6: 10/10, C7: 10/10, C8: 10/10, C9: 5/5, C10: 10/10).
  - **Phần Bonus (B1–B3):** `0 / 10`.
- **Phần còn hạn chế:** Heuristic trích xuất fact hiện dựa trên luật tiếng Việt nên chưa tổng quát bằng LLM extractor; chưa có cơ chế quên theo thời gian (memory decay) hoặc lọc theo độ tin cậy (confidence threshold) nên `User.md` vẫn có thể dài dần nếu hội thoại kéo dài nhiều tháng.

---

## 6. AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Antigravity (trợ lý lập trình AI) được sử dụng để hỗ trợ thiết kế cấu trúc module CP1–CP4, viết bộ test CP5, chẩn đoán 2 lỗi logic nêu trên và rà soát đối chiếu với `docs/contracts.md` và `docs/RUBRIC.md`.
- **Tài liệu tham khảo:** Toàn bộ tài liệu nội bộ của đề bài gồm `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`.
- **Cách tự kiểm chứng:** Trực tiếp chạy `check_frozen.py`, chạy từng nhóm test `cp1`–`cp4`, chạy toàn bộ `53` test (`test_lab.py -q`), kiểm tra nội dung `User.md` sinh ra sau benchmark và chạy `benchmark.py` hai lần để xác nhận tính lặp lại.
- **Khó khăn & quyết định thiết kế:** Phần khó nhất là cân bằng giữa việc **ghi đè correction** (như đổi thành phố, đổi nghề) với việc **giữ lại sở thích bổ sung** (như style trả lời), đồng thời tránh lưu nhầm địa điểm đi họp hoặc câu đùa. Giải pháp chấm điểm ngữ cảnh trái/phải quanh địa danh kết hợp tách mệnh đề giúp xử lý sạch các ca đính chính mà không phải hardcode theo dữ liệu mẫu.
