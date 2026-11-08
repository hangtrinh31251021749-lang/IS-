"""MCI Clinical Research Platform - Local Runner (Stage 19 - NIfTI Role Viewer)
Tu dong kiem tra va khoi dong he thong tren cong 8100/8101, hien thi tai khoan va mo trinh duyet.
"""
import sys
import os
import time
import webbrowser
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

URL = "http://127.0.0.1:8101/"

# Detect Python 3.11 with full packages installed
PY311 = Path(r"C:\Users\NHU QUYNH\AppData\Local\Programs\Python\Python311\python.exe")
PYTHON_EXE = str(PY311) if PY311.exists() else sys.executable

def is_ready():
    try:
        with urllib.request.urlopen(URL, timeout=1) as resp:
            return resp.status == 200
    except Exception:
        return False

def main():
    print("=" * 65)
    print("   MCI CLINICAL PLATFORM - STAGE 19 (NIFTI ROLE VIEWER)")
    print("=" * 65)
    
    if is_ready():
        print("\n[OK] He thong dang chay san tren Backend (8100) va Frontend (8101)!")
    else:
        print("\n[*] Dang khoi dong Backend API (8100) va Web Frontend (8101)...")
        service_script = ROOT / "tools" / "service_control.py"
        cmd = [PYTHON_EXE, "-B", str(service_script), "start"]
        subprocess.run(cmd, cwd=str(ROOT))
        
        ready = False
        for _ in range(40):
            if is_ready():
                ready = True
                break
            time.sleep(0.5)
            
        if ready:
            print("[OK] Khoi dong thanh cong!")
        else:
            print("[CANH BAO] Khong the ket noi toi cong 8101. Vui long kiem tra log.")

    print("\n" + "=" * 65)
    print("                   THONG TIN DANG NHAP")
    print("=" * 65)
    print(" Mat khau dung chung: Abcd123456789")
    print("-" * 65)
    print(" 1. Quan tri vien (Admin):       administrator@gmail.com")
    print(" 2. Nhan vien lam sang (Staff):  clinical_staff@gmail.com")
    print(" 3. Bac si than kinh (Neuro):    neurologist@gmail.com")
    print(" 4. Chuyen vien du lieu (Data):  data_analyst@gmail.com")
    print("=" * 65)
    print(f"\n[+] Dang mo trinh duyet tai: {URL}")
    print("[+] Neu trinh duyet khong tu bat, hay dan link tren vao Chrome/Edge.")
    
    try:
        webbrowser.open(URL)
    except Exception:
        pass

if __name__ == "__main__":
    main()
