# Nhận dạng biển số xe Việt Nam

ALPR chạy cục bộ trên CPU. Hệ thống nhận ảnh, tệp video, webcam hoặc camera IP và trả về vị trí, bố cục cùng nội dung của từng biển số. Có thể xem trực tiếp, lưu ảnh hoặc video đã vẽ khung và xuất kết quả JSON.

## Cài đặt

Dùng Python 3.10–3.12. Mở PowerShell ở thư mục chứa README này và thực hiện các lệnh sau trong cùng một cửa sổ. Thư mục `models/` có sẵn hai tệp ONNX để suy luận ngoại tuyến sau khi cài thư viện.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path .\src).Path
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s src/tests -v
```

Nếu mở cửa sổ PowerShell mới, đặt lại `$py` và `$env:PYTHONPATH` như trên. Trên Linux và macOS, chạy `export PYTHONPATH="$PWD/src"` rồi thay `& $py` bằng `.venv/bin/python`.

## Chạy thử

Dùng ảnh VNLP có sẵn trong `src/data/demo/`. Hai lệnh dưới đây lưu ảnh đã vẽ khung và kết quả JSON. Kết quả mong đợi là `36C17770` với biển một dòng và `17B917109` với biển hai dòng.

```powershell
& $py -m alpr run --source src/data/demo/images/one_row-0001.jpg --out runs/one_row.jpg --json runs/one_row.json
& $py -m alpr run --source src/data/demo/images/two_rows_label_xe_may-0001.jpg --out runs/two_rows.jpg --json runs/two_rows.json
```

[Bộ dữ liệu VNLP và hướng dẫn trích dẫn của tác giả](https://github.com/fict-labs/VNLP).

### Giao diện web cục bộ

```powershell
& $py -m alpr.web --port 8000
```

Mở địa chỉ được in trong PowerShell. Chọn **Ảnh** để thử hai ảnh mẫu, **Video** để tải video MP4 hoặc **Webcam** rồi cấp quyền camera trong trình duyệt. Chế độ video trên web lấy mẫu khoảng ba khung mỗi giây video. Dùng lệnh CLI dưới đây khi cần xử lý từng khung, tracking, xuất tệp hoặc đo FPS. Nhấn **Ctrl+C** trong PowerShell để dừng máy chủ. Nếu cổng 8000 đang được sử dụng, chạy với `--port 8001`. [Giao diện ALPR trên máy](http://127.0.0.1:8000).

### Video, webcam và camera IP

```powershell
& $py -m alpr run --source "video.mp4" --out runs/annotated.mp4 --json runs/frames.jsonl --stats runs/stats.json
& $py -m alpr run --camera 0 --show
& $py -m alpr run --source "rtsp://192.168.1.100:554/stream" --show
```

Nhấn **Q** hoặc **Esc** để đóng cửa sổ xem trước, hoặc **Ctrl+C** để dừng từ terminal. Dùng `--max-frames 100` để giới hạn một lượt chạy. Mỗi bản ghi JSONL chứa số khung hình, thời gian của nguồn và danh sách biển trong khung hình đó. Camera trực tiếp ưu tiên khung mới nhất. Nếu nguồn nhanh hơn tốc độ xử lý, `skipped_live_frames` cho biết số khung đã bỏ qua giữa các khung được xử lý. Bản video xuất lưu các khung đã xử lý theo FPS danh nghĩa của nguồn và chỉ chứa hình. Thời gian trong JSONL giữ khoảng cách thời gian của nguồn trực tiếp.

Các trường quan trọng trong mỗi kết quả

| Trường | Ý nghĩa |
|---|---|
| `bbox` | Tọa độ pixel `[x1, y1, x2, y2]` trong ảnh gốc, với biên phải và dưới không bao gồm |
| `text` | Chuỗi chữ và số viết hoa, đã bỏ dấu phân cách |
| `layout`, `lines` | Số dòng và nội dung từng dòng theo thứ tự đọc từ trên xuống |
| `det_confidence`, `ocr_confidence` | Điểm của detector và OCR dùng để xếp hạng ứng viên |
| `format_valid` | Chuỗi phù hợp mẫu dân sự phổ biến dùng khi xếp hạng OCR |
| `rectified` | Kết quả được đọc từ crop đã hiệu chỉnh phối cảnh hoặc góc xoay |
| `track_id` | Mã biển tạm thời trong một lượt chạy video |

`format_valid` có thể là `false` với biển chuyên dùng hoặc ký tự mờ. Kết quả vẫn giữ phần chuỗi đọc được. Xem tham số bằng `python -m alpr run --help`.

## Pipeline và tổ chức mã

1. **Phát hiện.** YOLOv8n nhận ảnh letterbox 320×320. ONNX Runtime trả về hộp, OpenCV lọc hộp chồng lấn và khôi phục tọa độ ảnh gốc. Crop OCR lấy từ ảnh gốc để giữ chi tiết ký tự.
2. **Hiệu chỉnh.** OpenCV tìm tứ giác viền, ước lượng homography và dùng biến đổi phối cảnh. Nếu chỉ xác định được góc xoay, hệ thống hiệu chỉnh bằng affine. Ảnh có độ tương phản thấp được xử lý bằng CLAHE. Tỷ lệ crop và biểu đồ mật độ nét ngang giúp xác định bố cục và khe tách dòng.
3. **Đọc.** English PP-OCRv4 đọc riêng từng dòng bằng giải mã CTC. Các crop thay thế, mẫu định dạng và xác suất ký tự giúp chọn kết quả khi lần đọc đầu thiếu chắc chắn. Biển hai dòng được ghép từ dòng trên rồi đến dòng dưới.
4. **Ổn định theo thời gian.** Video ghép hộp theo IoU và bỏ phiếu có trọng số trên tối đa bảy lần đọc gần nhất. Hệ thống đặt lại các track khi phát hiện cảnh đổi đột ngột. Với kết quả đủ tin cậy, OCR chạy lại mỗi ba khung hình theo mặc định. Dùng `--ocr-every 1` để đọc lại ở mọi khung phát hiện được.

| Thư mục | Nội dung |
|---|---|
| `src/alpr/` | CLI, giao diện web, detector, OCR, hiệu chỉnh, theo dõi, I/O và đo lường |
| `src/data/` | Ba ảnh demo và 300 ảnh VNLP kiểm thử, kèm CSV nhãn |
| `models/` | Trọng số, giấy phép và nguồn mô hình |
| `src/tools/` | Chuẩn bị VNLP, fine-tune detector và dựng video benchmark |
| `src/reports/` | Kết quả đánh giá, số liệu hiệu năng và log huấn luyện theo epoch |
| `src/tests/` | Kiểm tra hiệu chỉnh phối cảnh, CTC, ghép hộp, tính độ chính xác và tái sử dụng OCR |

## Đánh giá

### Độ chính xác

Chạy trực tiếp trên 300 ảnh đã đóng gói, gồm 100 ảnh ô tô một dòng, 100 ảnh ô tô hai dòng và 100 ảnh xe máy hai dòng. Các nhóm ảnh được lấy theo thứ tự băm SHA‑256 cố định từ split `test` của bản chú giải đã ghim. Mỗi mẫu có một biển gán nhãn. Các chuỗi biển trong ba tập lấy mẫu huấn luyện, validation và kiểm thử tách biệt.

```powershell
& $py -m alpr evaluate --annotations src/data/vnlp_test/annotations.csv --out runs/vnlp_test.json --details runs/test_predictions.json
```

Nếu cần tải lại tập kiểm thử, chạy `& $py -m tools.prepare_vnlp --out src/data/vnlp_test --split test --per-subset 100`. Công cụ yêu cầu HTTP Range. Nếu máy chủ không hỗ trợ tải theo đoạn, lấy `VNLP_detection.zip` từ trang VNLP và thêm `--archive "đường-dẫn-tới-VNLP_detection.zip"`.

**Exact match** yêu cầu khớp toàn bộ chuỗi sau chuẩn hóa và hộp có IoU ≥ 0,50. Mỗi dự đoán chỉ được ghép với một nhãn. Biển bị bỏ sót được tính sai. Báo cáo còn có độ chính xác bố cục trên tất cả nhãn, recall phát hiện, CER và accuracy OCR trên phần phát hiện được. Dữ liệu có thể có biển phụ ngoài nhãn, nên các hộp không ghép được chỉ biểu thị dự đoán chưa khớp nhãn. [Bản chú giải đã ghim](https://github.com/suzynotsusie/vietnamese-license-plate-recognition/blob/65db2102e36e758fafb620d652351a96ab0c3c45/alpr-project/data/labels/vnlp_manifest.csv).

CSV tự chuẩn bị dùng tọa độ pixel trong ảnh gốc. Dùng một dòng cho mỗi biển. Đường dẫn ảnh tương đối tính từ thư mục chứa CSV. Với ảnh âm tính, để trống sáu trường nhãn.

```csv
image,x1,y1,x2,y2,text,layout
images/car.jpg,123,234,547,308,36C-224.18,1
images/motorbike.jpg,180,90,289,168,29-B1 678.90,2
images/empty.jpg,,,,,,
```

### Hiệu năng

```powershell
& $py -m tools.make_demo_video --annotations src/data/vnlp_test/annotations.csv --out runs/benchmark_input.mp4 --images 5 --hold 50
& $py -m alpr run --source runs/benchmark_input.mp4 --out runs/benchmark_annotated.mp4 --json runs/benchmark_frames.jsonl --stats runs/video_benchmark.json
```

`pipeline_fps` đo phát hiện, hiệu chỉnh, OCR và tracking khi chạy video. `wall_fps` tính cả đọc video, vẽ khung và ghi các đầu ra đã bật sau khi nguồn đã mở. `p95_ms` là thời gian xử lý mà 95% số khung đo được nằm trong mức đó. Lệnh đánh giá ảnh chạy OCR độc lập cho mỗi ảnh, đo sau 10 lượt làm nóng và bỏ thời gian giải mã ảnh. Lệnh chạy video loại năm khung đầu khỏi thống kê độ trễ và tính chúng trong tốc độ toàn luồng.

Video benchmark gồm 750 khung 1280×720 ở 25 FPS, dựng bằng cách giữ 15 ảnh thật, mỗi ảnh trong 50 khung. Mẫu này đo được hiệu quả tái sử dụng OCR trên cảnh ổn định. Hiệu năng khi xe di chuyển nhanh, có nhiều xe cùng lúc hoặc camera thiếu sáng phụ thuộc vào cảnh và thiết bị.

### Độ chính xác đã tái lập

| Nhóm kiểm thử VNLP | Đúng toàn chuỗi | Exact match |
|---|---:|---:|
| Ô tô một dòng | 90/100 | 90,00% |
| Ô tô hai dòng | 90/100 | 90,00% |
| Xe máy hai dòng | 83/100 | 83,00% |
| Gộp biển hai dòng | 173/200 | 86,50% |
| Tổng | 263/300 | 87,67% |

Độ chính xác bố cục đạt **96,00%** và recall phát hiện đạt **97,00%** tại IoU ≥ 0,50. Trong 291 biển được phát hiện và ghép nhãn, OCR đọc đúng toàn chuỗi **90,38%**. [Lượt kiểm tra từ bài nộp](src/reports/vnlp_recheck.json) · [Kết quả trong báo cáo](src/reports/vnlp_test.json) · [Đối chiếu các split](src/reports/data_split.json).

### Hiệu năng trong báo cáo tiểu luận

Trên Intel Core i7‑10610U chạy ONNX Runtime CPU với ba luồng, ảnh độc lập đạt **17,50 FPS** và độ trễ p95 **119,58 ms**. Video 720p xử lý đủ **750/750 khung**, đạt **27,22 FPS** gồm ghi MP4 và JSONL. Pipeline video đạt **33,55 FPS** và độ trễ p95 **67,73 ms**. [Thông lượng và độ trễ video](src/reports/video_benchmark.json).

Luồng MJPEG phát ở localhost xử lý được 45 khung liên tiếp với chế độ nhận khung mới nhất. Chưa đo trên webcam vật lý, camera RTSP thực tế hoặc một tập ảnh đêm độc lập. [Kiểm thử luồng mạng](src/reports/live_smoke.json) · [Log fine-tune detector](src/reports/detector_training.csv).

### Hiệu năng đo lại từ thư mục bài nộp

| Phép đo trên CPU, ba luồng | FPS pipeline | FPS toàn luồng | Độ trễ p95 |
|---|---:|---:|---:|
| 300 ảnh độc lập | 1,51 | — | 1.650,16 ms |
| Video 720p, lượt 1 | 3,67 | 3,07 | 777,39 ms |
| Video 720p, lượt 2 | 3,86 | 3,22 | 698,05 ms |

Hai lượt hoàn thành đủ **750/750 khung**, ghi MP4 giải mã được đầy đủ và tạo hai tệp JSONL giống hệt nhau. Chuỗi dự đoán giữ nguyên trong 686 cặp khung liên tiếp thuộc cùng track trên video dựng. Tốc độ toàn luồng đo lại thấp hơn nhịp **25 FPS** của video thử. [Chi tiết hai lượt video](src/reports/video_recheck.json).

Với luồng MJPEG nội bộ phát ở 25 FPS, lượt đo lại xử lý đủ 45 khung theo giới hạn đã đặt và bỏ qua 660 khung theo cơ chế ưu tiên khung mới nhất. Giao diện web đã chạy thử với ảnh, video và webcam ảo, gồm thao tác dừng webcam khi một yêu cầu nhận dạng đang xử lý. [Kết quả luồng MJPEG](src/reports/live_recheck.json).

## Báo cáo tiểu luận

Mục 1 trình bày pipeline nhận dạng, mục 2.3 đối chiếu loss và mAP qua ba epoch, mục 5 minh họa bốn ca lỗi và thử lại OCR với hộp nhãn. Các lệnh đánh giá ở trên tạo `runs/test_predictions.json` để đối chiếu từng biển. [Bản báo cáo PDF](B23DCCN987_Bai_tieu_luan.pdf) · [Đối chứng với hộp nhãn](src/reports/phan_tich_doi_chung.json).

## Trọng số và huấn luyện lại

| Tệp | Nguồn và cách dùng |
|---|---|
| `models/plate_detector.onnx` | YOLOv8n đã fine-tune trong dự án trên 660 ảnh VNLP. Bản ONNX 320×320 dùng mặc định để suy luận. |
| `models/plate_detector.pt` | Checkpoint PyTorch tốt nhất theo validation, dùng để huấn luyện tiếp hoặc xuất ONNX. |
| `models/plate_ocr.onnx` | English PP-OCRv4 đã huấn luyện sẵn của PaddleOCR, bản ONNX có bảng ký tự nhúng. |

Mã SHA-256 của các trọng số trong bài nộp

| Tệp | SHA-256 |
|---|---|
| `plate_detector.onnx` | `563ca2e33d0b705dd81da022643a5a099fe875946478813f05d42449f5a4eb0d` |
| `plate_detector.pt` | `1c73812d93a88e4f1a1eb725163516b8b542c0fdf9fefe33ac24343e24ce350f` |
| `plate_ocr.onnx` | `c8f9b6f4d541991132f0971a4fbe879b79f226bb40174a385407e6be09099e6a` |

```powershell
Get-FileHash -Algorithm SHA256 models/plate_detector.onnx,models/plate_detector.pt,models/plate_ocr.onnx
```

Model card của checkpoint YOLOv8n khởi tạo ghi MIT. Metadata bản xuất Ultralytics ghi AGPL‑3.0. Dự án giữ nguyên thông tin nguồn và kèm văn bản AGPL‑3.0. Mô hình PP‑OCRv4 kèm giấy phép Apache‑2.0. [Nguồn YOLOv8n](https://huggingface.co/neitpm/vn-plate-detection-benchmark/tree/32c17e600e7de2a8074ff19bbf642a2f7eda50ca) · [Nguồn PP‑OCRv4 ONNX](https://huggingface.co/xberg-io/paddleocr-onnx-models/tree/e1f72a27a851a52ee36c8ea51a461485a8650c89) · [Mã nguồn PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/tree/v2.10.0).

Để tái tạo detector, chuẩn bị validation và test trước, sau đó loại danh tính biển có trong hai tập đó khỏi mẫu huấn luyện. Dùng một môi trường huấn luyện có PyTorch CPU, Ultralytics và ONNX.

```powershell
& $py -m tools.prepare_vnlp --out src/data/vnlp_val --split val --per-subset 45
& $py -m tools.prepare_vnlp --out src/data/vnlp_train_clean --split train --per-subset 220 --exclude src/data/vnlp_val/annotations.csv --exclude src/data/vnlp_test/annotations.csv
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install ultralytics==8.4.115 onnx==1.19.1 -r requirements.txt
$baseModel = "https://huggingface.co/neitpm/vn-plate-detection-benchmark/resolve/32c17e600e7de2a8074ff19bbf642a2f7eda50ca/weights/yolov8n_edge.pt"
New-Item -ItemType Directory -Path runs -Force
Invoke-WebRequest -Uri $baseModel -OutFile runs/yolov8n_init.pt
Get-FileHash runs/yolov8n_init.pt -Algorithm SHA256
& $py -m tools.train_detector --train src/data/vnlp_train_clean/annotations.csv --val src/data/vnlp_val/annotations.csv --weights runs/yolov8n_init.pt --run-dir runs/retrain --epochs 3 --size 320 --batch 12 --freeze 15 --threads 4
& $py -m alpr evaluate --annotations src/data/vnlp_test/annotations.csv --detector runs/retrain/fit/weights/best.onnx
```

SHA‑256 của checkpoint khởi tạo là `873851543beeb9c6483c07e64b99400d1554a70244862b1cd70b62035b6431c2`. Tập test giữ nguyên khi fine-tune. Nguồn checkpoint khởi tạo dùng một bộ ảnh VN khác, nên việc tách mẫu của dự án xác nhận không giao nhau trong các tập đã dùng ở đây, còn trùng lặp với dữ liệu checkpoint khởi tạo chưa được kiểm chứng. Tốc độ và các số dấu phẩy động khi huấn luyện lại có thể khác giữa môi trường. SHA‑256 của các trọng số dùng để đo được ghi trong `src/reports/vnlp_test.json`.
