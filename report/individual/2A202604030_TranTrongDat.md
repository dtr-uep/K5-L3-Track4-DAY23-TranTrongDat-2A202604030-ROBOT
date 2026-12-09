# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Trần Trọng Đạt
- MSSV: 2A202604030
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): Claude Code (Claude Opus 5.5) viết các hàm TODO 1–8 và bonus `reid_lookup` trong `robot_lab/solution.py`, gợi ý câu dự đoán D, giải thích khái niệm q, r, NIS, HOTA, hướng dẫn đọc kết quả A, B, C, diagnose và soạn phần phân tích trong báo cáo từ số do chương trình sinh.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `27 passed in 0.76s`

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 7 (`fuse_appearance`). Lỗi đầu tiên: reshape `track_emb` theo số hàng của `iou_c` trước khi kiểm tra đầu vào rỗng, nên `test_todo7_empty_inputs` báo `ValueError: cannot reshape array of size 0`; sửa bằng cách trả về sớm khi `iou_c` rỗng.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): HOTA (tuning, normal) cao nhất ở q là 2.4 vì khi camera quay thì ảnh bị trượt nên khó theo kịp, filter ít tin dự đoán chuyển động và bám sát vào các phép đo hơn.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.2959 | 0.2941 | 2.3432 |
| chọn | q 2.4 · r 0.03 | 0.3431 | 0.3337 | 3.1348 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? NIS_mean của q 2.4 · r 0.03 là 3.1348 (eval) và 2.9747 (tuning), thấp hơn 4 khoảng 22–26 %: tính theo trung bình, bộ lọc chưa đủ tự tin (khai báo bất định lớn hơn sai lệch thực tế). Nhưng NIS_in95 chỉ 0.849 (eval), dưới 0.95, tức phân phối NIS có đuôi dày: phần lớn innovation nhỏ, một số rất lớn (khung robot quay, ghép nhầm). Q lớn được chọn để gánh cú trượt ảnh ở những khung robot quay nên thừa bất định ở các khung còn lại. NIS chỉ tính trên cặp đã qua gate IoU ≥ 0.2 và được ghép, nên innovation lớn nhất bị loại khỏi mẫu, kéo trung bình xuống thêm.
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. Có q/r = 20: q 0.6 · r 0.03 và q 1.2 · r 0.06 cho HOTA 0.3162 và 0.3161 (tuning), NIS_mean 6.490 và 1.767. Có q/r = 80: q 1.2 · r 0.015 và q 2.4 · r 0.03 cho HOTA 0.3427 và 0.3431, NIS_mean 11.326 và 2.975. HOTA gần như không đổi vì Kalman gain K chỉ phụ thuộc tỉ lệ Q/R: nhân đôi cả q và r làm Q, R và P cùng nhân 4, K giữ nguyên, track đi qua cùng các vị trí, và gate IoU chỉ nhìn box, không nhìn S, nên kết quả ghép cũng giữ nguyên. NIS = yᵀS⁻¹y giảm khoảng 4 lần (3.67 và 3.81 lần) vì S nhân 4 trong khi innovation y không đổi. Không đúng 4 lần vì P ban đầu của phần vận tốc (`(1.0·h)²`, tracker.py) không tỉ lệ theo r.
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Đúng một phần. Ô được chọn có q 2.4 và cơ chế đúng hướng: chuyển động ảnh do robot quay không có trong mô hình vận tốc không đổi nên phải gánh bằng nhiễu quá trình, q/r lớn giúp box dự đoán bám kịp người (q 0.3 · r 0.06: IDSW 233.25, FP 166; q 2.4 · r 0.03: IDSW 127.5, FP 7.75, tuning). Sai ở chỗ bỏ qua r: thứ quyết định là tỉ lệ q/r chứ không phải q. Cùng q 2.4, HOTA tuning là 0.3172 ở r 0.015, 0.3431 ở r 0.03, 0.3338 ở r 0.06; q 1.2 · r 0.015 (cùng q/r = 80) cũng đạt 0.3427. HOTA tăng theo q/r tới 80 rồi giảm ở 160 (q 2.4 · r 0.015) vì bộ lọc bám quá sát box rung của detector, vận tốc ước lượng nhiễu.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): Tăng HOTA nhiều nhất là bậc 3 vì nó giải quyết được vấn đề không track được khi người bại che khuất bởi cột với bị che bởi người khác, trong dense có thể ReID sẽ hỗ trợ tăng thêm vì đông người cắt nhau, Hungarian ở normal có thể sẽ ít vào trường hợp tranh nhau track nhưng ở dense có thể sẽ cho kết quả nhiều hơn greedy

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3275 | 0.3835 | 126.5 | 0.2832 |
| IoU · Hungarian · 1 tầng | 0.3264 | 0.3833 | 126.75 | 0.2798 |
| + ByteTrack 2 tầng | 0.3337 | 0.3838 | 128.75 | 0.2884 |
| + ngoại hình (ReID) | 0.3363 | 0.3863 | 125.0 | 0.2925 |
| + bù chuyển động camera | 0.4017 | 0.4420 | 82.25 | 0.3377 |
| + ReID + CMC | 0.4042 | 0.4444 | 76.0 | 0.3482 |

- Bậc tăng HOTA nhiều nhất và cơ chế: Bù chuyển động camera (CMC): HOTA eval normal từ 0.3337 (+ ByteTrack) lên 0.4017 (+0.0680), DetA 0.4841 → 0.5654, AssA 0.2302 → 0.2868, IDSW 128.75 → 82.25. Khi robot quay, cả ảnh trượt khoảng f·tan(Δyaw) (≈ 30 px với 0.05 rad), mô hình vận tốc không đổi không biết điều này nên box dự đoán lệch khỏi người, IoU rơi dưới gate 0.2, track không được ghép: người đó thành FN và track bị xoá hoặc mở lại với ID mới. CMC dời tâm box dự đoán theo homography từ yaw odometry trước khi tính IoU, nên ghép lại được. q 2.4 chọn ở A chỉ gánh được một phần cú trượt này. NIS_mean giảm 3.1348 → 2.3840 vì innovation không còn chứa phần trượt ảnh. Các bậc khác: ByteTrack +0.0073 (DetA 0.4621 → 0.4841, nhưng IDSW 126.75 → 128.75 và FP 2.75 → 9.5: cứu phát hiện người bị che, không cứu danh tính), ReID +0.0026 khi chưa có CMC.
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): Greedy 0.3275, Hungarian 0.3264 (eval normal, −0.0011); dense 0.2832 và 0.2798 (−0.0034); IDSW 126.5 và 126.75. Hai cách gán chỉ khác nhau khi một track có từ hai detection trở lên qua gate cùng lúc và các cặp tranh nhau. Với gate IoU ≥ 0.2, box dự đoán của một người hầu như chỉ chồng đủ lên box của chính người đó, nên mỗi hàng thường chỉ còn một ứng viên và greedy đã cho nghiệm tối ưu. Chênh lệch còn lại nhỏ hơn dao động giữa các seed.
- `dense` có đổi kết luận không: Không đổi thứ tự: CMC vẫn là bậc lớn nhất (0.2884 → 0.3377, +0.0493), ByteTrack +0.0086, Hungarian so với greedy vẫn ≈ 0 (−0.0034). Khác biệt: ReID có ích hơn ở dense, +0.0041 khi chưa có CMC và +0.0105 khi đã có CMC (0.3377 → 0.3482, IDSW 139.25 → 127.5), so với +0.0026 và +0.0025 ở normal, vì đông người thì cắt nhau nhiều hơn. ReID có ích hơn sau CMC vì luật trộn chỉ tin ngoại hình khi cost IoU ≤ 0.5; không có CMC, box dự đoán lúc robot quay lệch xa nên ngoại hình bị bỏ qua. Ở dense, ByteTrack không giảm IDSW (201.75 → 201.75) và FP tăng 6.5 → 14.0.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): HOTA cao nhất ở, n_init = 3, max_age là 30, n_init nhỏ khiến cho track được chọn lập tức, kể cả với các detection False positive, khiên FP tăng, IDSW có thể sẽ tăng vì track chưa được kiểm chứng kỹ và có thể kết luận đổi ID ngay khi gặp nhãn giả, max_age nhỏ thì khiến IDSW tăng vì nếu người đó bị cột che lâu hơn ghi nhớ sẽ bị gán cho ID mới, false positive có thể không bị ảnh hưởng.

- Cấu hình chọn, FP và IDSW so với mặc định (eval): Chọn n_init 1 · max_age 30 (nền: q 2.4 · r 0.03 · ReID · CMC). Eval normal, trung bình 4 seed, so với mặc định n_init 3 · max_age 30: HOTA 0.4191 so với 0.4042, FP 16.5 so với 12.0, IDSW 90.0 so với 76.0, FN 1496.25 so với 1714.5, DetA 0.6022 so với 0.5669, AssA 0.2932 so với 0.2896, MOTA 0.6747 so với 0.6341, IDF1 0.4466 so với 0.4444.
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): n_init nhỏ thì track được xuất ngay từ khung đầu: FN giảm (tuning 1626.0 → 1423.0 khi n_init 3 → 1), DetA tăng 0.5831 → 0.6161, đổi lại FP tăng 2.25 → 5.5 và IDSW tăng 75.25 → 86.5, vì mỗi lần một người xuất hiện lại sau khi bị che, track mới được xác nhận và xuất với ID mới ngay, trong khi với n_init 3 các mẩu ngắn đó bị xoá trước khi xác nhận (track tentative chết ở lần trượt đầu). FP tăng ít vì chỉ detection điểm ≥ new_thresh 0.7 mới mở track. n_init 5 cho IDSW thấp nhất (66.5) nhưng FN 1854.5, HOTA 0.4026. HOTA chọn n_init 1 vì phần DetA tăng lớn hơn phần AssA giảm (0.3001 → 0.2973). max_age ngắn thì track bị xoá khi người bị che quá 0.5 s: n_init 3 · max_age 5 có IDSW 95.25, AssA 0.2453, HOTA 0.3728, so với 75.25, 0.3001, 0.418 ở max_age 30. max_age dài (60) gần như không thêm gì: HOTA 0.4163 so với 0.418, FP 3.75 so với 2.25, IDSW 75.75 so với 75.25; track đang dự đoán mà không có phép đo không được xuất (output_coast 0) nên giữ lâu ít gây FP, nhưng track cũ trôi theo vận tốc cũ có thể chiếm detection của người khác.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike):

| seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 944287 | 63 | 5 | 44 | 14 | 41 | 8 | 212 |
| 626226 | 61 | 4 | 47 | 10 | 27 | 7 | 237 |
| 902061 | 63 | 7 | 37 | 19 | 46 | 8 | 211 |
| 882783 | 74 | 5 | 48 | 21 | 42 | 2 | 236 |
| **tổng** | **261** | **21** | **176** | **64** | **156** | **25** | **896** |

Cấu hình D reid600 (q 2.4 · r 0.03 · ReID · CMC · n_init 1 · max_age 30 · reid_memory 600), tuning, normal (`results/diagnose_tuning.csv`).

- Loại đổi ID nhiều nhất và giải thích: gap_2_29, 176/261 lần đổi ID (88 lần robot đang quay, 88 lần không quay). Người bị cột hoặc người khác che, hoặc ra khỏi mép ảnh, từ 0.2 đến 2.9 s. Trong khoảng đó track cũ chưa bị xoá (max_age 30 khung) nên chưa vào thư viện re-ID; khi người xuất hiện lại, box dự đoán của track cũ đã trôi theo vận tốc cũ, IoU với detection dưới gate 0.2, detection điểm cao mở track mới và với n_init 1 track mới được xác nhận ngay, rồi track cũ chết: một lần đổi ID. reentry_30plus còn 64/261 (61 lần khi robot quay), swap_0gap 21/261. Cờ while_turning đi kèm 156/261 lần, lookalike 25/261.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem, kèm ảnh nếu có: seed 944287 (`view --index 0`), hai người mặc giống nhau (cặp twins 0 và 1 của seed này) đổi ID cho nhau qua re-ID: t = 41.9 s (khung 419), người 1, ID 12 → 18, gap_frames 68; t = 42.3 s (khung 423), người 0, ID 18 → 12, gap_frames 189; cả hai turning = True, lookalike = True. Trong lúc mất dấu, người 1 chỉ ở trong khung hình 14/68 khung và người 0 chỉ 11/189 khung, tốc độ quay của robot lên tới 0.61 rad/s. Khi quay lại khung hình, mỗi người được thư viện re-ID trả về ID của người kia vì vector ngoại hình của hai người gần như trùng nhau (1 − cos ≤ 0.15).
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): Vị trí và vận tốc của từng người trong hệ world (từ odometry của robot và độ sâu ước lượng từ chiều cao box): biết mỗi người rời trường nhìn ở đâu, theo hướng nào, để khi lấy lại ID thì kiểm thêm vị trí dự đoán trong world chứ không chỉ ngoại hình; hai người mặc giống nhau rời khung ở hai chỗ khác nhau sẽ không bị đổi ID. Với gap_2_29, cần cho track đang mất dấu (chưa xoá) được ghép lại bằng ngoại hình hoặc gate rộng hơn trước khi mở track mới.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`): Giả thuyết: bật reid_memory ... khung làm IDSW (tuning/eval, normal và dense) ... và IDF1/HOTA ... v
  Lần `predict D` đầu tiên (2026-12-09T12:33:31+07:00 trong `runs.csv`) gửi nhầm khung mẫu chưa điền; không tệp kết quả nào được sửa tay. Bản bổ sung lưu trong `predictions._history` lúc 2026-12-09T12:33:42+07:00, trước lần chạy D đầu tiên (12:35:30 trong `runs.csv`): Giả thuyết: bật reid_memory 150 khung (15 s) trên cấu hình C sẽ giảm IDSW và tăng IDF1, AssA, HOTA (tuning và eval, normal và dense, trung bình 4 seed), DetA gần như không đổi. Cơ chế: diagnose cho thấy 161/358 lần đổi ID là reentry_30plus, 150 lần trong đó khi robot quay; người ra khỏi khung hơn 3 s nên track bị xoá sau max_age 30 khung, khi quay lại thì nhận ID mới. Thư viện ngoại hình của track đã xoá cho phép so detection mới với ID cũ (1 - cos <= 0.15) và lấy lại ID đó. Rủi ro: hai người mặc giống nhau có thể bị trả nhầm ID, nên số lần lookalike có thể tăng, và mức tăng HOTA ở dense sẽ nhỏ hơn normal vì đông người thì dễ ghép nhầm hơn.
- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`: 

| nhãn | reid_memory | HOTA tuning normal | HOTA tuning dense | IDSW tuning normal |
|---|---:|---:|---:|---:|
| C-chosen | 0 | 0.4276 | 0.3664 | 86.5 |
| reid50 | 50 | 0.4480 | 0.3871 | 75.75 |
| reid150 | 150 | 0.4699 | 0.4144 | 67.75 |
| reid300 | 300 | 0.4893 | 0.4274 | 64.0 |
| reid600 | 600 | 0.5026 | 0.4403 | 62.25 |

Chọn reid600 vì HOTA tuning normal cao nhất. HOTA tăng đều theo reid_memory, không có điểm gãy. 600 là giá trị lớn nhất có nghĩa: thư viện chỉ giữ track đã xoá khi `khung hiện tại − khung bị xoá ≤ reid_memory` và mỗi seed dài 600 khung, nên mọi giá trị ≥ 600 cho cùng kết quả.
- Thay đổi (nội dung tệp JSON): `configs/reid600.json`: `{"reid_memory": 600}`, áp lên cấu hình chọn ở C (q 2.4 · r 0.03 · appearance · cmc · n_init 1 · max_age 30).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.4276 | 0.3664 | 0.4191 | 0.3629 | 90.0 |
| reid600 | 0.5026 | 0.4403 | 0.5002 | 0.4333 | 60.75 |

- Kết luận và cơ chế (kể cả khi không cải thiện): reid600 tăng HOTA eval normal 0.4191 → 0.5002 (+0.0811) và eval dense 0.3629 → 0.4333 (+0.0704). Toàn bộ phần tăng nằm ở liên kết: AssA eval normal 0.2932 → 0.4178, IDF1 0.4466 → 0.6001, IDSW 90.0 → 60.75 (dense 148.0 → 109.75), trong khi DetA (0.6022), FP (16.5) và NIS_mean (2.3645) eval normal giữ nguyên, vì re-ID chỉ đổi ID được cấp cho track mới, không đổi phát hiện hay bộ lọc. MOTA chỉ tăng 0.6747 → 0.6807 vì mỗi lần đổi ID chỉ trừ 1 trong MOTA. Bằng chứng từ diagnose (tuning, normal, tổng 4 seed): bản chạy với cấu hình C (12:27:32 trong `runs.csv`) có reentry_30plus 161, while_turning 245, lookalike 38, gap_2_29 176, swap_0gap 21 trên 358 lần đổi ID; với reid600 còn reentry_30plus 64, while_turning 156, lookalike 25, gap_2_29 176, swap_0gap 21 trên 261. Re-ID sửa đúng nhóm người ra khỏi khung hơn 3 s khi robot quay; gap_2_29 và swap_0gap không đổi vì ở đó track cũ chưa bị xoá nên không vào thư viện. Đối chiếu dự đoán: đúng hướng ở IDSW, IDF1, AssA, HOTA và DetA không đổi; đúng ở chỗ mức tăng HOTA eval ở dense (+0.0704) nhỏ hơn normal (+0.0811), trên tuning hai mức gần bằng (+0.0750 và +0.0739); sai ở chỗ số lần lookalike tăng: giảm từ 38 xuống 25, nhưng lỗi trả nhầm ID cho người mặc giống nhau vẫn xảy ra (ví dụ ở mục 5).

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: Thí nghiệm C, tuning, normal, trung bình 4 seed: n_init 1 · max_age 5 có MOTA 0.6847, cao hơn n_init 3 · max_age 30 (0.6563), nhưng IDF1 0.4037 so với 0.4738 và HOTA 0.3886 so với 0.418 (AssA 0.2475 so với 0.3001). MOTA = 1 − (FN + FP + IDSW)/GT: n_init 1 giảm FN 176 (1626.0 → 1450.0), lớn hơn nhiều so với phần IDSW tăng 32.5 (75.25 → 107.75) và FP tăng 3, vì mỗi lần đổi ID chỉ trừ 1. IDF1 ghép mỗi người với một ID cho cả chuỗi: max_age 5 xoá track sau 0.5 s bị che nên mỗi người bị cắt thành nhiều ID (128.0 track so với 87.75), mỗi ID chỉ phủ một đoạn ngắn, IDF1 và AssA giảm mạnh.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

`reid_lookup` qua `test_bonus_reid_lookup` (nằm trong `27 passed`). Bật bằng `reid_memory` trong D (nền là cấu hình C, đã có `appearance: true`).

| | IDSW eval normal | IDF1 eval normal | HOTA eval normal | IDSW eval dense | IDF1 eval dense | HOTA eval dense |
|---|---:|---:|---:|---:|---:|---:|
| C-chosen (reid_memory 0) | 90.0 | 0.4466 | 0.4191 | 148.0 | 0.3963 | 0.3629 |
| reid600 | 60.75 | 0.6001 | 0.5002 | 109.75 | 0.5310 | 0.4333 |

Hai người mặc giống nhau: diagnose (tuning, normal, tổng 4 seed) đếm 38 lần đổi ID có cờ lookalike ở cấu hình C và 25 lần ở reid600. Re-ID lấy lại đúng ID cho phần lớn lần một người mặc giống người khác ra khỏi khung rồi quay lại, nhưng cũng tạo lỗi mới: seed 944287, t = 41.9 s và 42.3 s, hai người của cặp twins (người 1 và người 0) quay lại khung hình sau 68 và 189 khung mất dấu và nhận ID của nhau (12 → 18 và 18 → 12), vì `1 − cos` giữa hai vector ngoại hình nằm dưới ngưỡng `reid_dist` 0.15. Ngoại hình 16 chiều không đủ phân biệt hai người này; cần kiểm thêm vị trí và hướng đi trong hệ world trước khi trả lại ID cũ.
