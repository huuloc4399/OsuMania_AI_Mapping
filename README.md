# osu!mania 4K Jack AI Beatmap Generator

Hệ thống AI tạo beatmap osu!mania 4K chuyên biệt cho kỹ năng **Jack** (minijack, chordjack, anchor) — phiên bản MVP tập trung vào **Rice notes**.

## Cấu trúc Dự án

- `configs/` — Cấu hình lọc dữ liệu (`data.yaml`), trích xuất âm thanh (`audio.yaml`) và mô hình (`model.yaml`).
- `tools/lazer_extract/` — Công cụ .NET 8 đọc bản sao (snapshot read-only) của `client.realm` trong **osu!lazer** để trích xuất danh sách beatmap 4K mà không đụng vào dữ liệu game đang chạy.
- `src/osu_jack/` — Thư viện Python chính:
  - `osu_io/`: Đọc/ghi `.osu`, đóng gói `.osz`, tính `JackMetrics`, lọc & tuyển chọn tập dữ liệu từ osu!lazer.
  - `audio/`: Tách 4 stems với Demucs (`htdemucs`), căn lưới nhịp beat-synchronous (`1/8` beat), tạo cache Log-Mel Spectrogram 4 kênh và dò BPM/Offset.
  - `models/` — Model 1 (`OnsetDensityNet` + SpecAugment/Focal Loss) và Model 2 (`PatternGeneratorNet` Transformer Decoder).
  - `postprocess/` — Snap lưới nhịp (`1/4`, `1/8`, `1/12`), kiểm tra ràng buộc vật lý tay bấm (`75ms`/cột, cân bằng 2 tay, giới hạn anchor).
  - `pipeline.py` — Inference end-to-end từ Audio/Grid → Model 1 → Model 2 → `.osz`.
- `scripts/` — Các script CLI cho từng giai đoạn (`01_extract_and_filter.py` .. `05_generate_map.py`).
- `notebooks/` — Notebook chạy trên **Google Colab** (`week2_audio_colab.ipynb`, `week3_onset_colab.ipynb`, `week4_pattern_colab.ipynb`).
- `timing/` — Đặt `TimingAnlyz 0.32.4.exe` kèm **`BASS.dll`** nếu muốn dùng tự động trên Windows khi sinh map từ nhạc mới.

## Thiết lập Môi trường Cục bộ (Windows)

Yêu cầu Python 3.11 (`py -3.11`) và .NET 8 SDK (để build `lazer_extract`).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
dotnet build tools/lazer_extract/lazer_extract.csproj -c Release
```

## Tuần 1: Trích xuất & Lọc Map 4K Jack từ osu!lazer

Chạy thử (lưu cache chỉ số 4K lần đầu & thống kê):

```powershell
.\.venv\Scripts\python.exe scripts/01_extract_and_filter.py --dry-run
```

Xuất dữ liệu tinh chọn sang `data/filtered_jack/` (kèm đóng gói `data/filtered_jack.zip` nếu cần upload lên Google Drive):

```powershell
.\.venv\Scripts\python.exe scripts/01_extract_and_filter.py
```

## Tuần 2: Tách 4 kênh Demucs & Cache Log-Mel trên Google Colab

1. Upload thư mục dự án (hoặc repo) và `filtered_jack.zip` lên Google Drive (`MyDrive/OsuMania_AI_Mapping/`).
2. Mở [notebooks/week2_audio_colab.ipynb](notebooks/week2_audio_colab.ipynb) trên Google Colab (chọn Runtime GPU) và chạy lần lượt các cell.
3. Hoặc chạy CLI trực tiếp:

```bash
pip install -e ".[audio]"
python scripts/02_extract_audio.py --dataset-dir /content/filtered_jack --cache-dir /content/drive/MyDrive/OsuMania_AI_Mapping/audio_cache
```

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check src tests scripts
```

## Chạy App Desktop Cục bộ trên Windows

1. Chạy file `setup_windows.bat` (cài PyTorch CUDA/CPU + Demucs + Librosa vào `.venv`).
2. Tải 2 file checkpoint đã train từ Google Drive đặt vào đúng vị trí:
   - `checkpoints/exp_reg_aug/best_onset.pt`
   - `checkpoints/model2_m2_default/best_pattern.pt`
3. *(Tùy chọn)* Chép thêm `BASS.dll` vào `timing/` cạnh `TimingAnlyz 0.32.4.exe` để tự dò BPM/Offset bằng TimingAnlyz (nếu không có sẽ tự dùng `librosa`).
4. Nhấp đúp `run_app.bat` (hoặc chạy `.\.venv\Scripts\python.exe scripts\launch_app.py`) để chọn bài hát `.mp3`/`.ogg`/`.wav`, tùy chỉnh Star Rating/Jack Ratio, tạo file `.osz` và bấm **Mở thẳng trong osu!lazer**.
