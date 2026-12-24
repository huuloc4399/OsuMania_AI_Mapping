# Xây dựng Hệ thống AI Tạo Beatmap osu!mania Chuyên biệt cho Kỹ năng Jack (4K)

Thiết kế pipeline xử lý âm thanh đa kênh, mô hình sinh pattern và hậu xử lý chuẩn hóa file .osu

<table><tr><td>Người đề xuất</td><td>[Tên tác giả / Nhóm dự án]</td><td>Ngày lập</td><td>[Ngày/Tháng/Năm]</td></tr><tr><td>Phạm vi MVP</td><td>osu!mania 4K — Rice Notes (Jack)</td><td>Tài liệu tham chiếu</td><td>osu!mania Mapping Guide</td></tr></table>

## 1. Tổng quan và Mục tiêu Dự án

Trong tựa game nhịp điệu osu!mania, việc tạo beatmap (mapping) thủ công đòi hỏi sự am hiểu sâu sắc về nhạc lý, nhịp điệu và cấu trúc tay bấm của người chơi. Đặc biệt với nhóm kỹ năng Jack (bao gồm minijack, chordjack và anchor), các nốt nhạc lặp lại liên tiếp trên cùng một cột phải bám sát các âm thanh giàu năng lượng như trống (kick/snare), bass hoặc nhịp ngắt vocal, đồng thời đảm bảo tính khả thi về mặt vật lý khi chơi. 

Dự án này đề xuất xây dựng một hệ thống trí tuệ nhân tạo tự động chuyển đổi trực tiếp từ tệp âm thanh ( mp3 hoặc ogg ) sang tệp beatmap osu hoàn chỉnh, chuyên biệt cho phong cách Jack.

Phạm vi giai đoạn đầu (MVP): Hệ thống tập trung hoàn toàn vào chế độ 4K (4 phím) và chỉ sinh Rice notes (nốt đơn), tạm thời bỏ qua Long Notes (LN). Cách giới hạn này giúp thu gọn không gian trạng thái, tăng độ ổn định khi huấn luyện và đảm bảo chất lượng pattern Jack cốt lõi trước khi mở rộng. 

## 2. Kiến trúc Pipeline Tổng thể

Hệ thống được thiết kế theo kiến trúc xử lý tuần tự gồm 4 giai đoạn chính, đảm bảo tính mô-đun hóa để dễ dàng kiểm thử và tối ưu từng thành phần độc lập: 

<table><tr><td>Giai đoạn</td><td>Đầu vào (Input)</td><td>Xử lý cốt lỗi</td><td>Đầu ra (Output)</td></tr><tr><td>1. Dữ liệu</td><td>Tập beatmap 4K (.osu + audio)</td><td>Parse [TimingPoints], [HitObjects]; lọc theo mật độ Jack (Jack Density)</td><td>Tập dữ liệu chuẩn hóa chuyên biệt cho Jack</td></tr><tr><td>2. Trích xuất Âm thanh</td><td>File nhạc .mp3 / .ogg</td><td>Tách 4 kênh âm thanh (Demucs); chuyển đổi Log-Mel Spectrogram; đồng bộ lưới nhịp</td><td>Tensor 4 kênh (4, n_mels, frames) đã căn lưới</td></tr><tr><td>3. Mô hình Mapping</td><td>Tensor âm thanh + Độ khó mục tiêu</td><td>Dự đoán thời điểm/mật độ nốt (Model 1) và phân bổ trạng thái 4 cột (Model 2)</td><td>Chuỗi xác suất nốt và ma trận phím 4K</td></tr><tr><td>4. Hậu xử lý &amp; Xuất file</td><td>Chuỗi dự đoán thô từ mô hình</td><td>Peak picking, ép lưới (snap), kiểm tra ràng buộc vật lý tay bấm</td><td>File .osu / gói .osz sẵn sàng đưa vào game</td></tr></table>

## 3. Kế hoạch Kỹ thuật Chi tiết

## 3.1. Thu thập và Tiền xử lý Dữ liệu (Dataset)

Chất lượng của mô hình AI phụ thuộc trực tiếp vào độ đồng nhất của tập dữ liệu huấn luyện. Quy trình xử lý dữ liệu gồm 3 bước: 

Thu thập nguồn map: Tổng hợp các beatmap 4K chất lượng cao (Ranked, Loved hoặc các gói map cộng đồng uy tín chuyên về Chordjack/Jack như Dan Course, Tachyon). 

Bóc tách cấu trúc .osu : Sử dụng Python (thư viện slider hoặc trình phân tích tự viết) để trích xuất khối [TimingPoints] (thông số BPM và Offset chuẩn) và khối [HitObjects] (thời điểm time và tọa độ x quy đổi sang 4 cột 0, 1, 2, 3).

Lọc chuyên biệt theo mật độ Jack: Xây dựng hàm tính Jack Density — đo tỷ lệ các nốt lặp lại liên tiếp trên cùng một cột trong khoảng thời gian ngắn (thường là 1/4 beat ở dải 130–200 BPM). Chỉ giữ lại các map đạt ngưỡng mật độ Jack mục tiêu để tránh mô hình học nhầm các pattern Stream hoặc Jumpstream. 

## 3.2. Trích xuất Đặc trưng Âm thanh (Audio Pipeline)

Để mô hình có khả năng đọc chính xác từng nhịp và phân tách được từng lớp nhạc cụ phục vụ việc đặt chord/jack, hệ thống áp dụng quy trình xử lý âm thanh đa kênh: 

Tách kênh âm thanh (Source Separation): Ứng dụng mô hình htdem cs (Demucs) để tách bản nhạc gốc thành 4 kênh độc lập: drums , bass , vocals và other . Việc tách riêng giúp mô hình nhận diện rõ tiếng trống dồn, nhịp bass lặp và điểm ngắt vocal.

Biểu diễn phổ âm thanh: Chuyển đổi cả 4 kênh sang dạng Log-Mel Spectrogram bằng torchaudio hoặc librosa , sau đó xếp chồng thành một tensor đầu vào có kích thước (4_channels, n_mels, time_frames)

Đồng bộ lưới nhịp (Beat Tracking & Quantization): Trong giai đoạn huấn luyện, sử dụng trực tiếp [TimingPoints] từ file .osu để chia khung thời gian theo lưới 1/4 hoặc 1/8 beat. Khi suy luận trên bản nhạc mới, sử dụng madmom hoặc librosa để dò BPM/Offset tự động, đồng thời cung cấp tùy chọn cho phép người dùng nhập tay thông số BPM/Offset chuẩn nhằm triệt tiêu sai số thời gian.

## 3.3. Thiết kế Mô hình Mapping (Mapping Model)

Dự án lựa chọn Kiến trúc 2 giai đoạn (Two-Stage Architecture) cho phiên bản MVP nhằm tách biệt bài toán cảm nhịp và bài toán xếp phím, giúp dễ dàng kiểm soát lỗi và tinh chỉnh: 

Model 1 — Onset & Density Detector (Đặt nhịp và mật độ): Nhận cửa sổ Mel-Spectrogram 4 kênh xung quanh thời điểm t. Sử dụng mạng CNN để trích xuất đặc trưng cục bộ kết hợp BiLSTM hoặc Transformer Encoder để nắm bắt ngữ cảnh nhịp trước và sau. Đầu ra là xác suất xuất hiện nốt và số lượng phím bấm đồng thời (0: không có nốt, 1: single, 2: jump, 3: hand, 4: quad). 

Model 2 — Pattern Generator (Xếp cột chuẩn Jack): Nhận chuỗi thời điểm có nốt từ Model 1, đặc trưng âm thanh tương ứng và vector điều kiện (Star Rating mục tiêu). Sử dụng kiến trúc Transformer Decoder (Autoregressive). Với 4K Rice notes, mỗi hàng nốt chỉ có $2 ^ { 4 } = 1 6$ trạng thái (từ 0000 đến 1111 ), cho phép mô hình dự đoán hàng nốt tiếp theo dựa trên lịch sử các hàng trước đó để tạo chuỗi minijack/chordjack mượt mà. 

Hướng mở rộng trong tương lai: Sau khi hoàn thiện MVP, dự án có thể nghiên cứu kiến trúc End-to-End Transformer (tham khảo dự án mã nguồn mở Mapperator++ sử dụng kiến trúc T5/Transformer) để sinh trực tiếp chuỗi token nốt nhạc từ audio embeddings khi quy mô dữ liệu và tài nguyên GPU được mở rộng. 

## 3.4. Hậu xử lý và Xuất file .osu

Nhằm loại bỏ các lỗi vật lý mà mô hình học sâu có thể phát sinh (ví dụ hai nốt cách nhau quá sát trên cùng một cột), hệ thống áp dụng lớp hậu xử lý dựa trên luật (Rule-based): 

1. Peak Picking & Snap to Grid: Làm mượt chuỗi xác suất đầu ra và ép (snap) toàn bộ thời điểm nốt về lưới nhịp 1/4, 1/8 hoặc 1/12 gần nhất dựa trên BPM. 

2. Kiểm tra tính khả thi (Playability Check): Áp đặt ngưỡng tốc độ Jack tối đa trên một cột (không cho phép hai nốt cùng cột cách nhau dưới 70–80ms trừ mức độ khó cực cao) và cân bằng mật độ thao tác giữa tay trái (cột 0, 1) và tay phải (cột 2, 3). 

3. Đóng gói .osu / .osz : Xuất đầy đủ các khối văn bản [General] , [Metadata] , [Difficulty] , [TimingPoints] , [HitObjects] theo đúng chuẩn định dạng osu! và nén kèm file âm thanh thành gói osz để đưa trực tiếp vào game.


4. Công cụ và Công nghệ Đề xuất


<table><tr><td>Hạng mục</td><td>Công cụ / Thư viện</td><td>Vai trò trong hệ thống</td></tr><tr><td>Tách kênh âm thanh</td><td>demucs ( htdemucs )</td><td>Tách bản nhạc thành 4 stems độc lập (drums, bass, vocals, other)</td></tr><tr><td>Xử lý tín hiệu âm thanh</td><td>torchaudio , librosa , madmom</td><td>Tạo Log-Mel Spectrogram và dò tìm BPM/Beat tự động</td></tr><tr><td>Đọc và ghi định dạng osu!</td><td>slider / Python Parser tự viết</td><td>Trích xuất [HitObjects] , [TimingPoints] và xuất file .osu</td></tr><tr><td>Huấn luyện Mô hình AI</td><td>PyTorch, Hugging Face transformers</td><td>Xây dựng và huấn luyện CNN-BiLSTM và Transformer Decoder</td></tr><tr><td>Hạ tầng tính toán</td><td>Google Colab / Kaggle / Cloud GPU</td><td>Chạy batch Demucs cho toàn bộ dataset và huấn luyện mô hình</td></tr></table>

## 5. Lộ trình Thực hiện (4 Tuần)

<table><tr><td>Thời gian</td><td>Công việc chính</td><td>Sản phẩm bàn giao (Deliverables)</td></tr><tr><td>Tuần 1</td><td>Viết script đọc và xuất ngược file . osu ; thu thập khoảng 500–1.000 beatmap 4K thiên về kỹ năng Jack và lọc bằng hàm Jack Density.</td><td>Bộ parser . osu hoạt động chính xác (đọc/ghi không lỗi game) và tập dữ liệu thô đã lọc.</td></tr><tr><td>Tuần 2</td><td>Chạy batch script với Demucs để tách 4 kênh cho toàn bộ dataset; trích xuất và lưu sẵn Log-Mel Spectrogram ra ổ cứng.</td><td>Kho dữ liệu đặc trưng âm thanh 4 kênh đã căn lưới, sẵn sàng cho quá trình huấn luyện.</td></tr><tr><td>Tuần 3</td><td>Xây dựng và huấn luyện Model 1 (Onset &amp; Density); kiểm thử độ bám nhịp trống/bass bằng cách xuất map thử nghiệm 1 cột vào game.</td><td>Trọng số Model 1 và báo cáo đánh giá độ chính xác nhận diện nhịp (Onset).</td></tr><tr><td>Tuần 4</td><td>Huấn luyện Model 2 (Pattern Generator); tích hợp lớp hậu xử lý ràng buộc vật lý; playtest thực tế trong osu! để tinh chính.</td><td>Pipeline hoàn chỉnh từ audio đến . osz và các beatmap 4K Jack mẫu đã kiểm thử.</td></tr></table>

## 6. Rủi ro Kỹ thuật và Phương án Giảm thiểu

Sai số khi dò BPM/Offset tự động: Thuật toán dò nhịp trên nhạc mới có thể lệch vài mili-giây, làm lệch toàn bộ lưới nốt. Giải pháp: Thiết kế giao diện/tham số đầu vào cho phép người dùng nhập tay BPM và Offset chuẩn khi cần thiết. 

Nghẽn cổ chai tài nguyên khi huấn luyện: Chạy Demucs song song với quá trình huấn luyện gây chậm hệ thống nghiêm trọng. Giải pháp: Tách rời hoàn toàn bước tiền xử lý âm thanh, lưu trước toàn bộ Mel-Spectrogram ra đĩa cứng ở Tuần 2.

Pattern sinh ra không thể chơi được: Mô hình có thể sinh chuỗi nốt quá nhanh hoặc dồn nặng về một tay. Giải pháp: Áp dụng bộ lọc ràng buộc vật lý (ngưỡng 70–80ms/cột, cân bằng tay trái/phải) và kết hợp playtest thực tế trong game. 

## 7. Tài liệu Tham khảo

1. osu! Wiki — osu!mania Mapping Guide. Truy cập tại: https://osu.ppy.sh/wiki/en/Guides/osu!mania_mapping_guide. 