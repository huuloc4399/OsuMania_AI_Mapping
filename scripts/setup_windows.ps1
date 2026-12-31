# Thiết lập môi trường cục bộ Windows cho osu!mania 4K Jack AI Mapper
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "[1/4] Đang tạo môi trường ảo .venv (Python 3.11)..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv
    } else {
        python -m venv .venv
    }
}

Write-Host "[2/4] Đang cài đặt gói dự án và công cụ kiểm thử..." -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -e ".[dev]"

$HasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($HasNvidia) {
    Write-Host "[3/4] Phát hiện GPU NVIDIA -> cài đặt PyTorch CUDA (cu124)..." -ForegroundColor Green
    & $VenvPy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
} else {
    Write-Host "[3/4] Không thấy nvidia-smi -> cài đặt PyTorch CPU..." -ForegroundColor Yellow
    & $VenvPy -m pip install torch torchaudio
}

Write-Host "[4/4] Đang cài đặt thư viện tách nhạc Demucs & xử lý âm thanh..." -ForegroundColor Cyan
& $VenvPy -m pip install "demucs>=4.0" "librosa>=0.10" "soundfile>=0.12"

New-Item -ItemType Directory -Force -Path "checkpoints\exp_reg_aug", "checkpoints\model2_m2_default", "outputs" | Out-Null

Write-Host ""
Write-Host "=== HOÀN TẤT CÀI ĐẶT ===" -ForegroundColor Green
if (-not (Test-Path "checkpoints\exp_reg_aug\best_onset.pt")) {
    Write-Host "[Lưu ý] Chưa có checkpoints\exp_reg_aug\best_onset.pt (tải từ Google Drive về thư mục này)." -ForegroundColor Yellow
}
if (-not (Test-Path "checkpoints\model2_m2_default\best_pattern.pt")) {
    Write-Host "[Lưu ý] Chưa có checkpoints\model2_m2_default\best_pattern.pt (tải từ Google Drive về thư mục này)." -ForegroundColor Yellow
}
if (-not (Test-Path "timing\BASS.dll")) {
    Write-Host "[Tùy chọn] Muốn dùng TimingAnlyz 0.32.4.exe bắt timing tự động, hãy chép thêm BASS.dll vào thư mục timing\." -ForegroundColor Cyan
}
Write-Host "Chạy app bằng cách nhấp đúp: run_app.bat" -ForegroundColor Green
