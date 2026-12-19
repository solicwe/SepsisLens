# เปิด SepsisLens บน Windows

Research Prototype — Not for Clinical Use

## เตรียมเครื่องครั้งแรก

1. แตก ZIP ทั้งหมดก่อน ห้ามเปิด Start.bat จากภายใน ZIP โดยตรง
2. ติดตั้ง Python แบบ 64-bit จาก https://www.python.org/ และเปิด Terminal/Command Prompt ใหม่หลังติดตั้ง
3. เปิด Terminal ภายในโฟลเดอร์โปรแกรม (`01_Program` สำหรับชุดส่ง)
4. สร้าง virtual environment และติดตั้งไลบรารี:

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

หากไม่พบคำสั่ง `py` แต่ `python --version` แสดง Python 3 ให้ใช้ `python -m venv .venv` แทนบรรทัดแรก

## เปิดโปรแกรม

ดับเบิลคลิก `Start.bat` หรือใช้คำสั่งจาก PowerShell:

```powershell
.\Start.bat
```

เปิดผ่าน Python โดยตรงได้เช่นกัน:

```bat
.venv\Scripts\python.exe run_monitor.py
```

เปิด URL ที่ Terminal แสดง ปกติคือ http://localhost:8501 ใช้ Ctrl+C ใน Terminal เพื่อหยุดโปรแกรม อย่าปิดหน้าต่าง Terminal ระหว่างใช้งาน

Start.bat เลือก Python ใน `.venv` ก่อน ตามด้วย `venv`, `py -3` และ `python` ไม่ติดตั้ง packages หรือ reset ฐานข้อมูลเอง หาก import ไลบรารีไม่ผ่านจะแสดงคำสั่งติดตั้งและหยุดให้ตรวจสอบ

## ข้อควรทราบ

- ชื่อโฟลเดอร์มีช่องว่างได้ ตัวเปิดโปรแกรมอ้างอิงไฟล์จากตำแหน่งของ Start.bat
- ฐานข้อมูลจำลองสร้างใน `simulation_runs/` ตามการทำงานเดิม เก็บโฟลเดอร์นี้ไว้เมื่อต้องการใช้ session ต่อ
- ถ้า localhost:8501 ถูกใช้งาน ให้ใช้ `.\Start.bat --server.port 8502` ใน PowerShell
- ไม่ต้องเปิด PowerShell execution policy เพื่อรันไฟล์ .bat
- ไลบรารีในชุดส่งตรึงตามสภาพแวดล้อมที่ตรวจบน macOS/Python 3.14.7 ยังไม่ได้ทดสอบติดตั้งหรือเปิดบน Windows จริง จึงไม่รับรองว่า Windows dependencies ติดตั้งผ่านแล้ว หากติดตั้งไม่ผ่านให้เก็บข้อความ error เพื่อตรวจโดยไม่เปลี่ยน frozen model หรือ threshold
- คะแนนเป็น Raw Model Score และระบบยังเป็นต้นแบบสำหรับการวิจัย

หมายเหตุ: `run_monitor.py` โหลดโมเดลและข้อมูลผู้ป่วยก่อนเปิดเบราว์เซอร์ หน้าต่าง Terminal จะขึ้นข้อความ "พร้อมใช้งาน" ภายในประมาณ 10 วินาที แล้วหน้าจอในเบราว์เซอร์จะแสดงภายในประมาณ 1–2 วินาที
