#!/bin/zsh -l

# Finder may launch this file from a different working directory.
PROJECT_DIR="${0:A:h}"
cd -- "$PROJECT_DIR" || exit 1

pause_on_error() {
    printf '\nกด Enter เพื่อปิดหน้าต่างนี้...'
    read -r
}

if [[ ! -f "$PROJECT_DIR/app.py" ]]; then
    printf 'ไม่พบ app.py ในโฟลเดอร์ %s\n' "$PROJECT_DIR"
    pause_on_error
    exit 1
fi

# Prefer the project's environment, then available macOS Python installations.
candidates=(
    "$PROJECT_DIR/.venv/bin/python3"
    "$PROJECT_DIR/venv/bin/python3"
    "$(command -v python3)"
    /Library/Frameworks/Python.framework/Versions/Current/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.14/bin/python3
    /opt/homebrew/bin/python3
    /usr/local/bin/python3
)
PYTHON_BIN=""
for candidate in "${candidates[@]}"; do
    if [[ -x "$candidate" ]] && "$candidate" -c \
        'import streamlit, pandas, numpy, sklearn, xgboost, joblib, plotly, yaml' >/dev/null 2>&1; then
        PYTHON_BIN="$candidate"
        break
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    printf 'ไม่พบ Python ที่มีไลบรารีสำหรับเปิด SepsisLens ครบ\n'
    printf 'ติดตั้งใน Python ที่ต้องการใช้ด้วยคำสั่ง:\n'
    printf 'python3 -m pip install -r "%s/requirements.txt"\n' "$PROJECT_DIR"
    pause_on_error
    exit 1
fi

printf 'กำลังเปิด SepsisLens...\n'
printf 'Python: %s\n' "$PYTHON_BIN"
printf 'หากเบราว์เซอร์ไม่เปิด ให้ใช้ URL ที่แสดงด้านล่าง\n'
printf 'หยุดโปรแกรมด้วย Control+C ในหน้าต่างนี้\n\n'

"$PYTHON_BIN" "$PROJECT_DIR/run_monitor.py" "$@"
result=$?
if (( result != 0 && result != 130 )); then
    printf '\nเปิด SepsisLens ไม่สำเร็จ (รหัส %s) ดูรายละเอียดด้านบน\n' "$result"
    pause_on_error
fi
exit "$result"
