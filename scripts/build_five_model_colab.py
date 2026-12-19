#!/usr/bin/env python3
"""Build a self-contained, weight-free Colab notebook from the exact working snapshot."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def code(s):
    lines=s.strip('\n').splitlines()
    first=next(line for line in lines if line.strip())
    margin=len(first)-len(first.lstrip())
    prefix=' '*margin
    normalized='\n'.join(line[margin:] if margin and line.startswith(prefix) else line for line in lines).strip()
    return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
            'source':normalized.splitlines(keepends=True)}


def markdown(s):
    return {'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True)}


def main():
    paths=[]
    for folder in ['src','scripts','configs','data','report']:
        for path in (ROOT/folder).rglob('*'):
            if not path.is_file() or any(x in path.parts for x in ['__pycache__','.git','retraining']):continue
            if path.name.endswith('.local.json') or path.name=='drive_store.py':continue
            if folder=='src' and path.suffix!='.py':continue
            if folder=='scripts' and path.name not in ['colab_a100_prepare.py','colab_a100_worker.py','colab_a100_queue.py','audit_retraining_inputs.py','finalize_retraining_report.py']:continue
            if folder=='configs' and path.suffix not in ['.yaml','.json']:continue
            if folder=='data' and path.suffix!='.csv':continue
            if folder=='report' and not (path.suffix in ['.tex','.bib','.sty'] or path.name=='hcmus_logo.png'):continue
            paths.append(path)
    for folder in ['external/DocTamper','external/PSCC-Net','external/CAT-Net']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and '.git' not in path.parts and path.suffix in ['.py','.yaml','.yml']:
                paths.append(path)
    paths += [ROOT/'requirements-training.txt',ROOT/'pyproject.toml',ROOT/'.gitignore']
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w') as tar:
        for path in sorted(set(paths)):
            # Fixed metadata makes repeated builds deterministic.
            info=tar.gettarinfo(str(path),arcname=str(path.relative_to(ROOT)))
            info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
            with path.open('rb') as f:tar.addfile(info,f)
    payload=gzip.compress(buffer.getvalue(),compresslevel=6,mtime=0)
    encoded=base64.b64encode(payload).decode()
    digest=hashlib.sha256(payload).hexdigest()
    cells=[markdown('''
    # Nhóm 6 — Chạy lại đủ 5 mô hình trên Colab T4 / A100

    **DTD · Swin-UPer · CAT-Net v2 · MVSS-Net · PSCC-Net**

    Chọn **Runtime → Change runtime type → T4 GPU + High RAM** (hoặc A100 nếu có), sau đó **Run all**.
    Chỉ cần cấp quyền Google Drive khi cell đầu yêu cầu. Notebook tự tải dữ liệu,
    pretrained weights, Python và thư viện, kiểm tra hash, chạy smoke test,
    fine-tune cả 5 mô hình, đánh giá test/JPEG và tạo báo cáo PDF.

    **Tự lưu:** checkpoint `best.pth`/`last.pth`, optimizer/scheduler/scaler/RNG,
    loss/F1/IoU/Accuracy Train–Validation mỗi epoch, CSV test, biểu đồ và log
    vào `MyDrive/DocTamper_Group6_Colab_20261211/`. Checkpoint được sao lưu
    đồng bộ sau mỗi epoch; không cần giữ laptop mở sau khi notebook đã chạy.
    Colab vẫn có thể ngắt runtime hoặc hết compute units. Khi đó mở lại notebook,
    chọn T4 hoặc A100 và Run all để resume từ epoch cuối đã lưu, không ghi đè run cũ.

    Mã nguồn cần thiết được nhúng trong notebook; **không có token hoặc trọng số**
    trong file này. Trọng số/dataset tải từ nguồn công khai và được kiểm tra hash.
    Không có kết quả giả lập: lỗi được ghi rõ vào Drive; PDF chỉ sinh khi cả 5 run hoàn tất.
    '''),code('''
    # @title 1. Cấu hình và cấp quyền Drive (một lần trong phiên Colab)
    from pathlib import Path
    from google.colab import drive
    import os, sys, subprocess, json, time, shutil

    RUN_ID = os.environ.get("DOCTAMPER_RUN_ID", "run_04_all5_full_learning_curves")
    DRIVE_FOLDER = "DocTamper_Group6_All5_20261211"
    MODELS = os.environ.get("DOCTAMPER_MODELS", "dtd,swin_uper,catnet,mvss_net,pscc_net")
    DATA_PATH = ""  # Để trống: tự tìm ZIP có sẵn trên Drive, sau đó tự tải Kaggle.
    AUTO_RELEASE_RUNTIME = True  # Hoàn tất và lưu PDF xong sẽ trả GPU để ngừng tính phí.

    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    else:
        print("Drive đã được CLI mount; dùng lại quyền hiện có.")
    DRIVE_ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    probe = DRIVE_ROOT / ".write_test"
    probe.write_text("Drive write verified")
    assert probe.read_text() == "Drive write verified"
    probe.unlink()
    print("Drive sẵn sàng:", DRIVE_ROOT)
    '''),code('''
    # @title 2. Kiểm tra GPU T4/A100 và dung lượng trống
    import subprocess, json, os
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
    print(gpu)
    if not any(name in gpu for name in ["T4", "A100"]):
        raise RuntimeError("Chưa được cấp T4/A100. Chọn GPU trong Runtime > Change runtime type rồi Run all lại.")
    free_gb = shutil.disk_usage("/content").free / 2**30
    print(f"SSD còn trống: {free_gb:.1f} GiB")
    assert free_gb > 25, "Cần ít nhất 25 GiB SSD trống cho môi trường và checkpoint."
    (DRIVE_ROOT / "runtime_info.json").write_text(json.dumps({"gpu": gpu, "run_id": RUN_ID, "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    # Trả GPU nếu một cell lỗi, sau khi ghi lỗi và flush các file Drive đã lưu.
    def _release_gpu_after_error(result):
        error = result.error_in_exec or result.error_before_exec
        if error is None or not AUTO_RELEASE_RUNTIME: return
        try:
            (DRIVE_ROOT / "notebook_error.json").write_text(json.dumps({"error": str(error), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID}, ensure_ascii=False, indent=2))
            print("Cell lỗi; log và checkpoint đã lưu trên Drive. Trả GPU để tránh chạy idle.")
            drive.flush_and_unmount()
        finally:
            from google.colab import runtime
            runtime.unassign()
    ip = get_ipython()
    if not globals().get("_drive_error_handler_registered"):
        ip.events.register("post_run_cell", _release_gpu_after_error)
        _drive_error_handler_registered = True

    '''),code('''
    # @title 3. Khôi phục đúng snapshot mã nguồn (không cần GitHub/push nhánh)
    import base64, hashlib, io, tarfile, gzip
    PROJECT = Path("/content/doctamper_group6")
    PROJECT.mkdir(exist_ok=True)
    '''+f'EXPECTED_SNAPSHOT_SHA256 = {digest!r}\nPROJECT_SNAPSHOT_BASE64 = {encoded!r}\n'+'''
    packed = base64.b64decode(PROJECT_SNAPSHOT_BASE64)
    assert hashlib.sha256(packed).hexdigest() == EXPECTED_SNAPSHOT_SHA256
    snapshot = DRIVE_ROOT / "project_snapshot.tar.gz"
    if snapshot.exists():
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == EXPECTED_SNAPSHOT_SHA256, (
            "Snapshot Drive khác notebook này. Dùng notebook cũ để resume hoặc đổi DRIVE_FOLDER và RUN_ID cho run mới."
        )
    else:
        snapshot.write_bytes(packed)
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        for member in archive.getmembers():
            target = (PROJECT / member.name).resolve()
            if not target.is_relative_to(PROJECT.resolve()) or member.issym() or member.islnk():
                raise ValueError("Unsafe snapshot archive")
        archive.extractall(PROJECT, filter="data")
    # Give the immutable snapshot a local git HEAD for the trainer's provenance.
    if not (PROJECT / ".git").exists():
        subprocess.run(["git", "init", "-q", str(PROJECT)], check=True)
        subprocess.run(["git", "-C", str(PROJECT), "add", "."], check=True)
        subprocess.run(["git", "-C", str(PROJECT), "-c", "user.name=DocTamper snapshot", "-c", "user.email=snapshot@localhost", "commit", "-qm", "Pinned notebook source snapshot"], check=True)
    for notebook_name in ["Group6_All5_Colab_AutoSave.ipynb", "Group6_Parallel_Colab3_AutoSave.ipynb"]:
        notebook_path = Path("/content") / notebook_name
        if notebook_path.exists(): shutil.copy2(notebook_path, DRIVE_ROOT / notebook_name)
    print("Snapshot verified:", EXPECTED_SNAPSHOT_SHA256)
    del PROJECT_SNAPSHOT_BASE64, packed
    '''),code('''
    # @title 4. Tự cài môi trường Python và CUDA packages (không thay driver)
    import threading
    def run_live(command, cwd=None, env=None, log_name="setup.log"):
        log_path = DRIVE_ROOT / log_name
        with log_path.open("a") as log:
            child = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        offset = 0
        try:
            while True:
                print(time.strftime("%H:%M:%S"), "Đang chạy:", log_name, flush=True)
                with log_path.open() as log:
                    log.seek(offset)
                    text = log.read(); offset = log.tell()
                if text: print(text[-12000:], end="", flush=True)
                if child.poll() is not None: break
                time.sleep(20)
        except BaseException:
            child.terminate()
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
            raise
        if child.returncode:
            raise RuntimeError(f"Lệnh lỗi {child.returncode}; xem {log_path}")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    if not (PROJECT / ".venv/bin/python").exists():
        run_live([sys.executable, "-m", "uv", "venv", "--python", "3.11", str(PROJECT / ".venv")], log_name="01_python.log")
    PYTHON = str(PROJECT / ".venv/bin/python")
    driver_major = int(gpu.split(",")[-1].strip().split(".")[0])
    if driver_major >= 570:
        torch_specs, torch_index = ["torch==2.9.1", "torchvision==0.24.1"], "cu128"
    elif driver_major >= 560:
        torch_specs, torch_index = ["torch==2.9.1", "torchvision==0.24.1"], "cu126"
    else:
        torch_specs, torch_index = ["torch==2.6.0", "torchvision==0.21.0"], "cu124"
    run_live([sys.executable, "-m", "uv", "pip", "install", "--python", PYTHON, *torch_specs, "--index-url", "https://download.pytorch.org/whl/" + torch_index], log_name="02_torch.log")
    run_live([sys.executable, "-m", "uv", "pip", "install", "--python", PYTHON, "-r", str(PROJECT / "requirements-training.txt")], log_name="03_dependencies.log")
    ENV = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    run_live([PYTHON, "-c", "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"], env=ENV, log_name="04_gpu_check.log")
    with (DRIVE_ROOT / "dependency-lock.txt").open("w") as out:
        subprocess.run([sys.executable, "-m", "uv", "pip", "freeze", "--python", PYTHON], check=True, stdout=out)
    '''),code('''
    # @title 5. Tự tải toàn bộ dataset + pretrained, kiểm tra 9.214 hash ảnh/mask
    command = [PYTHON, str(PROJECT / "scripts/colab_a100_prepare.py"), "--drive-root", str(DRIVE_ROOT)]
    if DATA_PATH: command += ["--data-path", DATA_PATH]
    for attempt in range(1, 4):
        try:
            run_live(command, cwd=PROJECT, env=ENV, log_name="05_inputs.log")
            break
        except Exception:
            if attempt == 3: raise
            print(f"Tải lỗi, thử lại lần {attempt + 1}/3. Asset đã xác minh sẽ được dùng lại.")
            time.sleep(10 * attempt)
    audit = PROJECT / "results/retraining_logs/input_audit.json"
    shutil.copy2(audit, DRIVE_ROOT / "input_audit.json")
    print(audit.read_text())
    '''),code('''
    # @title 6. Tự cài bộ biên dịch báo cáo (thực hiện trước training)
    # TeX được chuẩn bị sớm để tránh huấn luyện xong mới phát hiện thiếu dependency.
    run_live(["apt-get", "update", "-qq"], log_name="06_tex_update.log")
    run_live(["apt-get", "install", "-y", "-qq", "texlive-xetex", "texlive-latex-extra", "texlive-science", "latexmk", "fonts-liberation", "fonts-noto-mono"], log_name="07_tex.log")
    # Times New Roman không có sẵn trên Colab: dùng font thay thế tương thích hình học.
    # Việc thay font chỉ ảnh hưởng trình bày, không thay code/model/config huấn luyện.
    style = PROJECT / "report/fit_hcmus.sty"
    text = style.read_text()
    text = text.replace("Times New Roman", "Liberation Serif")
    style.write_text(text)
    print("TeX ready; font chính trên Colab: Liberation Serif.")
    '''),markdown('''
    ## Huấn luyện tự động

    Cell tiếp theo chạy cả 5 mô hình theo thứ tự DTD → Swin-UPer → CAT-Net → MVSS-Net → PSCC-Net.
    Mỗi mô hình tối đa 30 epoch, early stopping theo validation; pixel threshold 0,5.
    Sau **mỗi epoch**, đo trên toàn bộ 2.973 ảnh Train không augmentation và 819 ảnh Validation,
    rồi lưu loss/F1/IoU/Accuracy và checkpoint vào Drive trước khi sang epoch tiếp theo.

    T4 dùng batch vật lý 4 (DTD/Swin/CAT/MVSS) và 2 (PSCC); A100 dùng 8 và 6. Tích lũy giữ batch hiệu dụng
    8/16/8/8/6. PSCC dùng FP32 để tránh lỗi số học FP16; các mô hình còn lại dùng AMP.
    Test 815 ảnh chỉ chạy sau khi chọn và khóa best checkpoint. JPEG Q90/Q80/Q75 nén độc lập.

    Mô hình lỗi được thử lại tối đa 3 lần từ checkpoint; nếu vẫn lỗi, hàng đợi tiếp tục thử các
    mô hình còn lại và ghi trạng thái **partial_failure**, không tạo PDF giả như đã hoàn tất.
    '''),code('''
    # @title 7. Chạy đủ 5 mô hình + tự lưu Drive + đánh giá + tạo PDF
    run_live([PYTHON, str(PROJECT / "scripts/colab_a100_queue.py"), "--drive-root", str(DRIVE_ROOT), "--run-id", RUN_ID, "--models", MODELS],
             cwd=PROJECT, env=ENV, log_name="08_five_models.log")
    '''),code('''
    # @title 8. Kiểm tra kết quả cuối và trả GPU
    status_path = DRIVE_ROOT / "workspace/results/retraining_logs" / RUN_ID / "queue_status.json"
    status = json.loads(status_path.read_text())
    print(json.dumps(status, ensure_ascii=False, indent=2))
    assert status["state"] in ["completed", "assigned_models_completed"], "Chưa đủ 5 mô hình/PDF; xem log đã lưu trên Drive."
    pdf = DRIVE_ROOT / "workspace/report/retraining/main.pdf"
    if status["state"] == "completed": assert pdf.exists() and pdf.stat().st_size > 10000
    if pdf.exists(): print("BÁO CÁO PDF:", pdf)
    else: print("Các mô hình được giao đã xong; cần ghép với kết quả local để tạo PDF chung.")
    print("CHECKPOINTS:", DRIVE_ROOT / "workspace/checkpoints")
    print("METRICS + BIỂU ĐỒ:", DRIVE_ROOT / "workspace/results/vietnam")
    print("Tất cả đã lưu vào Drive. Có thể đóng notebook.")
    if AUTO_RELEASE_RUNTIME:
        from google.colab import runtime
        drive.flush_and_unmount()
        runtime.unassign()
    '''),markdown('''
    ## Khi Colab bị ngắt hoặc cần kiểm tra

    Mở lại **chính notebook này**, chọn T4 hoặc A100 và Run all. Giữ nguyên `RUN_ID` và `DRIVE_FOLDER`.
    Pipeline khôi phục `last.pth` từ Drive, gồm optimizer, scheduler, scaler và RNG; epoch bị ngắt
    giữa chừng được chạy lại từ cuối epoch đã lưu trước đó. Mô hình đã hoàn tất được bỏ qua.
    Nếu đã đổi nội dung mã hoặc cấu hình, hãy dùng run ID/thư mục Drive mới để không trộn kết quả.

    Trạng thái tổng hợp nằm ở `workspace/results/retraining_logs/<RUN_ID>/queue_status.json`:
    `running`, `partial_failure`, `report_failed` hoặc `completed`. Log từng mô hình được lưu cùng thư mục.
    Nếu chỉ PDF lỗi nhưng 5 model đã xong, chạy lại với `--phase report` để không train lại.

    Các đầu ra nhỏ và PDF được lưu riêng với trọng số. Không có benchmark tốc độ hay nghiệm thu
    web mới nếu chưa chạy các phép thử tương ứng. Tham số, cấu hình, môi trường và nguồn số liệu
    nằm trong artifact từng run; không ghép score lịch sử với learning curves mới.
    ''')]
    nb={'cells':cells,'metadata':{'colab':{'name':'Group6_All5_Colab_AutoSave.ipynb','provenance':[]},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'accelerator':'GPU','gpuType':'T4'},'nbformat':4,'nbformat_minor':5}
    for i,cell in enumerate(cells):cell['id']=f'group6-{i:02d}'
    target=ROOT/'notebooks/Group6_All5_Colab_AutoSave.ipynb'
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
    parallel=json.loads(json.dumps(nb))
    for cell in parallel['cells']:
        if cell['cell_type']=='code':
            source=''.join(cell['source']).replace('"dtd,swin_uper,catnet,mvss_net,pscc_net"','"swin_uper,catnet,mvss_net"').replace('AUTO_RELEASE_RUNTIME = True','AUTO_RELEASE_RUNTIME = False').replace('run_04_all5_full_learning_curves','run_03_t4_full_learning_curves').replace('DocTamper_Group6_All5_20261211','DocTamper_Group6_Colab_20261211')
            cell['source']=source.splitlines(keepends=True)
    parallel['metadata']['colab']['name']='Group6_Parallel_Colab3_AutoSave.ipynb'
    parallel['cells'][0]['source']=['# Nhóm 6 — Colab T4 high RAM: 3 mô hình\n','\n','Colab: **Swin-UPer, CAT-Net, MVSS-Net**. Local: **DTD, PSCC-Net**.\n','Notebook chứa đủ mã 5 mô hình; chỉ chạy phần Colab để tránh trùng.\n','Checkpoint tự lưu Drive sau mỗi epoch. CLI collector lấy artifact và trả runtime khi xong.\n']
    (ROOT/'notebooks/Group6_Parallel_Colab3_AutoSave.ipynb').write_text(json.dumps(parallel,ensure_ascii=False,indent=2)+'\n')
    print(target, 'bytes=',target.stat().st_size,'snapshot=',digest,'files=',len(set(paths)))


if __name__=='__main__':main()
