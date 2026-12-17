# Lane Line Detection & Drivable Area Segmentation

<img src="./docs/images/lanescope.jpg" width="100%" alt="LaneScope so sánh ảnh gốc với dự đoán vùng đường và vạch làn, kèm bán kính cong và độ lệch ngang">

Từ một khung hình camera trước, mô hình U-Net nhỏ dự đoán đồng thời vùng đường có thể lái và vạch phân làn. OpenCV chiếu mask vạch làn sang góc nhìn từ trên xuống (Bird’s-Eye View, BEV), tìm hai biên rồi khớp đa thức bậc hai để ước lượng bán kính cong và độ lệch ngang.

Dự án dùng PyTorch và OpenCV. Hai kênh sigmoid độc lập cho phép một pixel thuộc cả vùng đường và vạch làn. Bản demo dưới đây chạy `experiment02` với bộ mã hóa ResNet34 đã được huấn luyện trên ImageNet.

## Ảnh dự đoán của Experiment02

<img src="./docs/images/experiment02-preview.jpg" width="100%" alt="So sánh ảnh gốc, nhãn BDD100K và dự đoán của Experiment02 trên năm cảnh giao thông">

Từ trái sang phải là ảnh gốc, nhãn BDD100K và dự đoán của mô hình. Màu xanh lá biểu thị vùng đường có thể lái, màu cam đánh dấu vạch làn. Hai đường trắng ở hàng đầu tiên là các biên làn ước lượng được.

## Demo tương tác

Trên Windows, nhấp đúp `demo.cmd` tại thư mục gốc để mở [LaneScope](http://127.0.0.1:8765). Giữ cửa sổ terminal mở khi sử dụng. Nhấn Ctrl+C trong cửa sổ đó để dừng. Nếu vừa cập nhật repo, chạy `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` để cài Flask.

Chọn một trong 5 ảnh BDD100K hoặc mở ảnh của bạn. Kéo vạch chia để so sánh ảnh gốc với dự đoán. Tỷ lệ vùng đường là phần trăm pixel được phân loại là đường trên toàn khung hình. Các số đo hình học dùng cấu hình trong `configs/camera.json` và chỉ hiện khi tìm đủ hai biên làn.

Demo xử lý cục bộ tệp dưới 100 MB. Video MP4, MOV hoặc AVI cần lệnh `ffmpeg` trong PATH và bộ mã hóa libx264. Chờ xử lý hết video rồi xem hoặc tải MP4 không âm thanh. Nên dùng clip ngắn để giảm thời gian chờ và bộ nhớ.

Demo ưu tiên `runs/experiment02/best.pt` sau khi train xong (đã có `last.pt`). Nếu chưa có, demo tìm `experiment01` rồi `baseline`. Khởi động lại demo để nạp trọng số vừa train. Để chọn trọng số khác, mở PowerShell và chạy lệnh sau với đường dẫn tương ứng.

```powershell
.\.venv\Scripts\python.exe -m road.demo --open --weights runs/baseline/best.pt
```

## Chạy trên máy đã cài đặt

Mở PowerShell ở thư mục gốc repo. Dùng trực tiếp Python trong môi trường riêng để chọn đúng bản CUDA.

Khi repo nằm trên ổ H, thư viện nằm trong `.venv\Lib\site-packages`. Python tự nạp `sitecustomize.py` trong môi trường này để đặt thư mục tạm và cache pip, PyTorch, CUDA vào `.venv\cache`. Cấu hình chỉ áp dụng khi dùng Python hoặc pip của môi trường này. Kiểm tra bằng `.\.venv\Scripts\python.exe -m pip cache dir`.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m road.preview
& $py -m road.predict data/raw/val/b21742c2-18d3463a.jpg --output runs/demo.jpg
& $py -m road.predict data/raw/val/b1d10d08-743fd86c.jpg --output runs/geometry.jpg
& $py -m road.benchmark
```

Mở `runs/preview.jpg` để so sánh ảnh gốc, nhãn và dự đoán trên 5 ảnh validation lấy ngẫu nhiên với seed 42. Màu xanh lá biểu thị vùng đường, cam là vạch làn và trắng là hai đường cong khớp được. Đổi mẫu bằng `--seed 7`.

Để thử với video camera trước, thay đường dẫn bằng video của bạn. File MP4 đầu ra giữ tốc độ khung hình của đầu vào và không có âm thanh.

```powershell
& $py -m road.predict drive.mp4 --output runs/drive.mp4 --camera configs/camera.json
```

## Cài lại từ một bản clone mới

Cấu hình đã thử gồm Windows, Python 3.13 x64, RTX 4060 Laptop 8 GB và RAM 16 GB. Bản PyTorch trong `requirements.txt` dùng CUDA 12.6. Script tự chuyển sang CPU khi CUDA không khả dụng. Dữ liệu sau khi chuẩn bị chiếm khoảng 2,5 GB, cần thêm dung lượng cho môi trường Python và cache pip.

```powershell
py -3.13 -m venv .venv
Copy-Item scripts\venv_storage.py .venv\Lib\site-packages\sitecustomize.py
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py -m road.prepare
& $py -m road.train
& $py -m road.preview
& $py -m road.benchmark
& $py -m unittest discover -s tests -v
```

Git bỏ qua `.venv/`, `data/`, `runs/` và các trọng số. Bản clone mới cần chạy bước tải dữ liệu và train trước khi dự đoán.

## Experiment02 · ResNet34 và U-Net ở 640 × 360

Chạy từ thư mục gốc sau khi đã có tập validation mặc định của `road.prepare`. Cài lại requirements nếu môi trường chưa có torchvision. Lượt train đầu tiên tải trọng số ImageNet của ResNet34 vào cache PyTorch. Trên Windows, dùng cấu hình lưu cache của repo để mọi tệp lớn nằm trên cùng ổ với dự án.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m road.prepare_hd
& $py -m road.finetune --epochs 50 --batch 12 --patience 6 --out runs/experiment02
& $py -m road.benchmark --weights runs/experiment02/best.pt
& $py -m road.preview --weights runs/experiment02/best.pt --output runs/experiment02/preview.jpg
& $py -m road.demo --weights runs/experiment02/best.pt --open
```

Tập `data/hd` dùng thêm khoảng 4,84 GB. Trong 5.050 ảnh train có 5.043 ảnh khớp nhãn. Dữ liệu được đọc qua memory map, kênh thứ tư chứa hai bit cho hai mask. Nếu đã có đủ JPEG và JSON, thêm `--offline` vào bước chuẩn bị. Không tạo lại dữ liệu khi train đang chạy.

Mô hình giữ cố định các tầng đầu đến hết layer2, tinh chỉnh layer3 và layer4 cùng bộ giải mã. Augmentation gồm lật ngang, giảm sáng, bóng đổ, vệt mưa và giảm tương phản cục bộ ở vạch làn. Đây là mô phỏng, chưa thay thế cho kiểm thử trong điều kiện thời tiết thật.

Để so sánh, cả hai model được chấm trên cùng 200 ID và mask gốc 384 × 216. Model mới nhận ảnh 640 × 360, sau đó nội suy logits về kích thước mask trước khi áp ngưỡng 0,5. Thử nghiệm vạch mờ dùng inpainting tại độ phân giải đầu vào của từng model. Các điểm validation được dùng để chọn trọng số nên chưa phải kết quả trên tập test độc lập.

Lưu `best.pt` khi trung bình hai IoU cao hơn mức tốt nhất. Giảm learning rate khi điểm chững lại. Dừng sau 6 epoch liên tiếp không vượt mốc cải thiện gần nhất hơn 0,002 hoặc khi đạt 50 epoch. `resume.pt` chứa trạng thái cuối mỗi epoch, gồm optimizer, scheduler, scaler và trạng thái ngẫu nhiên. Nếu bị gián đoạn, chạy `& $py -m road.finetune --resume --out runs/experiment02` với cùng dữ liệu. `last.pt` chỉ xuất hiện khi quá trình hoàn tất.

RANSAC loại các điểm lệch khi khớp đường cong trong BEV. Với video, bộ theo dõi làm mượt hai đường biên và chỉ giữ dự đoán cũ tối đa hai khung hình khi vẫn còn pixel hỗ trợ cả hai bên. Thống kê BEV trên ảnh độc lập không đánh giá độ ổn định theo thời gian.

## Dữ liệu và nhãn

Chọn [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) vì có cả hai loại nhãn trên cùng khung hình, gồm đường phố và cao tốc. Trình tải đọc từng phần của [bản lưu Kaggle](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k) qua HTTP Range và kiểm tra CRC khi giải nén. Xem [điều khoản BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) trước khi tải, sử dụng hoặc chia sẻ dữ liệu.

- Mặc định lấy 1.600 ảnh train và 200 ảnh validation đầu tiên theo thứ tự trong ZIP, giữ nguyên hai tập gốc. Có 2 ảnh train thiếu bản ghi nhãn. Tập thực tế gồm 1.598 ảnh train và 200 ảnh validation. Đây là mẫu thuận tiện, chưa cân bằng theo thời tiết hoặc cảnh.
- Mask đường gộp `direct` và `alternative`. Mask làn chỉ giữ vạch trắng hoặc vàng có hướng `parallel`, gồm cả vạch liền và đứt. Bỏ lề đường, vạch ngang và vạch qua đường. Đường nét đứt có thể được nhãn nối thành đường liên tục.
- Ảnh 1280 × 720 được thu về 384 × 216. Các đoạn Bézier bậc ba được lấy mẫu trước khi tô polygon hoặc vẽ polyline bằng OpenCV với `thickness=2`. Mỗi file NumPy lưu 5 kênh uint8 theo thứ tự B, G, R, đường, làn.
- `data/raw/{train,val}/` chứa JPEG và `data/raw/{train,val}.json` chứa nhãn. `data/train/ids.txt` và `data/val/ids.txt` xác định chính xác các mẫu đang dùng. Nếu mạng bị ngắt, chạy lại lệnh chuẩn bị. Nếu đủ file gốc, thêm `--offline`.
- Có thể thay số ảnh bằng `--train 800 --val 100`. Bước này ghi lại danh sách mẫu đang dùng. Để tái lập kết quả bên dưới, chạy lại với số lượng mặc định. Cả tập được nạp vào RAM, mỗi 1.000 mẫu cần khoảng 396 MiB cho mảng ảnh và mask.

## Train và đánh giá

```powershell
& $py -m road.train --epochs 15 --batch 16 --out runs/experiment01
& $py -m road.train --eval runs/experiment01/best.pt
& $py -m road.benchmark --weights runs/experiment01/best.pt
& $py -m road.preview --weights runs/experiment01/best.pt --output runs/experiment01/preview.jpg
```

Mỗi lần train chọn thư mục mới để giữ kết quả cũ. Giảm batch xuống 8 hoặc 4 nếu thiếu VRAM. Cấu hình mặc định dùng AdamW, hệ số học giảm theo cosine từ 0,002 đến 0,0001, mixed precision trên CUDA, lật ngang và thay đổi độ sáng. Loss kết hợp BCE có trọng số dương 2 cho đường, 8 cho làn và Dice loss.

`metrics.csv` ghi từng epoch. `last.pt` lưu trọng số cuối, `best.pt` lưu trọng số có trung bình IoU của hai tác vụ cao nhất trên validation. Các file này chỉ chứa trọng số. Lệnh train mới bắt đầu từ đầu.

IoU = TP / (TP + FP + FN) và F1 = 2TP / (2TP + FP + FN). Đếm pixel dương trên toàn tập cho từng tác vụ ở ngưỡng 0,5. Mẫu số bằng 0 cho điểm 0. Đây là đánh giá theo pixel, không đo số làn nhận đúng hay sai số hình học. Lệnh `road.benchmark` lưu bảng theo cảnh vào `best.benchmark.csv` cạnh checkpoint.

## Kết quả Experiment02

Lượt train đặt tối đa 50 epoch, dừng sớm ở epoch 20. Epoch 19 có trung bình IoU cao nhất (66,92%). Tổng thời gian của các epoch hoàn tất là 32 phút 24 giây, chưa tính chuẩn bị dữ liệu và thời gian khởi động lại sau khi thiếu bộ nhớ ở epoch 15. Lượt chạy đã tiếp tục từ checkpoint epoch 14 với batch 12.

| Model và điều kiện | Ảnh | IoU đường | F1 đường | IoU làn | F1 làn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Experiment01, toàn bộ | 200 | 73,39% | 84,65% | 42,61% | 59,76% |
| Experiment02, toàn bộ | 200 | 84,56% | 91,63% | 49,29% | 66,03% |
| Experiment02, cao tốc | 55 | 84,39% | 91,53% | 50,60% | 67,20% |
| Experiment02, đường phố | 116 | 83,55% | 91,04% | 49,36% | 66,10% |
| Experiment02, vạch mờ mô phỏng | 200 | 84,20% | 91,42% | 46,72% | 63,69% |

Cùng dùng RANSAC, Experiment01 trả kết quả hình học trên 17/200 ảnh và Experiment02 trên 26/200 ảnh. Chưa đo sai số bán kính hoặc độ lệch theo mét. Kiểm thử che khuất ngắn dùng mask giả lập. Video ghép từ ảnh rời chỉ kiểm tra xử lý tệp, chưa đánh giá khả năng bám làn trên đường thực.

Xem [lịch sử train](reports/experiment02/metrics.csv), [benchmark Experiment02](reports/experiment02/best.benchmark.csv) và [benchmark Experiment01](reports/experiment02/experiment01.benchmark.csv).

## Kết quả baseline 384 × 216

Epoch 15 có điểm trung bình IoU cao nhất. Tổng thời gian 15 epoch là 429 giây, bộ nhớ GPU cấp phát đỉnh do PyTorch ghi nhận là 1.350 MiB. Xem [log từng epoch](reports/metrics.csv) và [bảng benchmark](reports/best.benchmark.csv).

| Điều kiện | Ảnh | IoU đường | F1 đường | IoU làn | F1 làn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ validation | 200 | 70,30% | 82,56% | 39,72% | 56,86% |
| Cao tốc | 55 | 69,70% | 82,14% | 42,97% | 60,11% |
| Đường phố | 116 | 70,26% | 82,53% | 38,98% | 56,09% |
| Vạch mờ mô phỏng | 200 | 69,89% | 82,28% | 32,09% | 48,59% |

Với phối cảnh mặc định, 15/200 ảnh cho phép ước lượng hình học. Tỷ lệ này đo số lần thuật toán trả kết quả, chưa xác nhận độ chính xác. Ảnh minh họa `runs/geometry.jpg` được chọn trong nhóm có kết quả. Thử nghiệm đọc và ghi MP4 với 50 ảnh validation ghép thành video 720p đạt 21,8 FPS trên máy thử. Các ảnh thuộc nhiều cảnh riêng biệt nên chưa thể đánh giá khả năng bám làn liên tục.

Mô hình có 488.018 tham số. Tập validation gồm 200 ảnh, trong đó có 37 ảnh không có vạch thuộc loại được chọn. Kiểm tra SHA-256 trên ảnh sau resize không phát hiện ảnh trùng giữa train và validation. Do validation cũng dùng để chọn checkpoint, kết quả chỉ mô tả tập này.

Thử nghiệm vạch mờ dùng OpenCV inpainting để ước lượng nền rồi trộn 60% nền với 40% màu gốc tại các pixel thuộc mask vạch làn. Phép thử mô phỏng giảm tương phản này chưa đại diện cho tất cả kiểu vạch mờ ngoài thực tế.

## Hình học và giới hạn

`configs/camera.json` dùng bốn điểm chuẩn hóa theo thứ tự trên trái, trên phải, dưới phải, dưới trái. Điều chỉnh hình thang theo hai biên làn thực tế trên ảnh của camera. Đặt `lane_width` theo bề rộng làn và `depth` theo chiều dài mặt đường quan sát được, tính bằng mét. Mặc định giả định 3,7 m và 30 m, camera ở giữa xe và mặt đường phẳng.

Trong BEV, cửa sổ trượt tìm điểm mỗi bên rồi khớp x theo y. Độ lệch dương nghĩa là tâm ảnh ở bên phải tâm làn. Bán kính càng lớn thì đường càng thẳng. Khi không đủ điểm hoặc khoảng cách hai biên bất hợp lý, chương trình báo `Lane geometry unavailable`. Video làm mượt độ cong và độ lệch giữa các khung hình hợp lệ liên tiếp.

Sai số phối cảnh, dốc đường và vị trí camera có thể làm các trị số sai đáng kể. Chưa có dữ liệu chuẩn để kiểm chứng sai số theo mét hoặc độ ổn định ở cua gắt. Chỉ dùng cho thử nghiệm, không dùng để điều khiển xe.

## Mã nguồn

| Đường dẫn | Chức năng |
| --- | --- |
| `road/archive.py`, `road/download.py` | Đọc ZIP từ xa và lưu ảnh, nhãn |
| `road/prepare.py` | Ghép ảnh với nhãn và tạo mask |
| `road/model.py`, `road/train.py` | U-Net, loss, huấn luyện và chấm điểm |
| `road/benchmark.py`, `road/preview.py` | So sánh theo cảnh và xuất ảnh |
| `road/geometry.py`, `road/predict.py` | BEV, khớp đường cong, xử lý ảnh và video |
| `tests/test_road.py` | Kiểm thử dữ liệu, mô hình, chỉ số và hình học |
