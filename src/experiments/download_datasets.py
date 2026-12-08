"""
Kết quả của script:

* ``data/benchmarks/<tên>.npz`` cho từng bộ, gồm hai mảng: ``X`` (số thực, n x d) và
  ``y`` (1 là điểm bất thường, 0 là điểm bình thường);
* ``data/benchmarks/datasets.json`` ghi nguồn, kích thước, tỉ lệ bất thường và mã
  SHA-256 của từng bộ, để báo cáo nêu chính xác dữ liệu đã dùng;
* một bảng in ra màn hình so kích thước từng bộ với Bảng 2 của bài báo.

Nếu dữ liệu tải về khác bản nhóm đã dùng (mã SHA-256 không khớp), script dừng và báo lỗi;
thêm ``--no-verify`` để bỏ qua bước kiểm tra này.

Cách chạy (từ thư mục gốc của repo)::
    python -m src.experiments.download_datasets
    python -m src.experiments.download_datasets --datasets pima breastw --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from src.experiments.common import BENCHMARK_DIR, METADATA_FILE, PAPER_DATASETS, benchmark_path

# Cố định phiên bản ADBench (commit ngày 8/1/2026) để ai tải lại cũng nhận đúng các file nhóm đã dùng
ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
# Địa chỉ tải file .npz của ADBench trên GitHub; {} vị trí để .format() điền tên tệp vào
ADBENCH_URL = f"https://raw.githubusercontent.com/Minqi824/ADBench/{ADBENCH_COMMIT}/adbench/datasets/Classical/{{}}"
# Tên dùng trong repo tương ứng tên file tương ứng trong ADBench
ADBENCH_FILES = {
    "http": "16_http.npz",
    "forestcover": "10_cover.npz",
    "smtp": "34_smtp.npz",
    "shuttle": "32_shuttle.npz",
    "mammography": "23_mammography.npz",
    "annthyroid": "2_annthyroid.npz",
    "satellite": "30_satellite.npz",
    "pima": "29_Pima.npz",
    "breastw": "4_breastw.npz",
    "ionosphere": "18_Ionosphere.npz",
}
# Mã SHA-256 của từng file ADBench gốc, để kiểm tra file tải về đúng bản nhóm đã dùng
ADBENCH_SHA256 = {
    "http": "9d98710091551587f4740cfc851a6b064fff6319a337c2dc77ee6da4bcc2e02c",
    "forestcover": "945a097c3542ae81a551bf1c06dcad78a755d94f84fcaf1d60687e42d1a656df",
    "smtp": "d2569fc9bc12115419e3f5b37d19921e10e6c26e5ad1e61064cfb0fbc402dfdd",
    "shuttle": "26900b0f6be45d9ddb7a402c9b2f956ceda42d23a8ca4cf4406b8bc1352823d1",
    "mammography": "a0308ac9712d78321073b1c2dc98dc37665c0f35c1cc33019416fe8f8d7de7ea",
    "annthyroid": "e738f7c58a8740d2c4aac4c71ff49ce5e1d1aa16f44178135fc9c09df05fad1b",
    "satellite": "1f048f5686f1b8c16a227fdfa3c81a62cd9a92715714a6b24c69b1c5ad96b46e",
    "pima": "215454bb263a2f040945c9ea7bd7f06f1e89a61a3143bdb6f196e3887e801a7d",
    "breastw": "4f37ce07dbc25ddad8178fdc6d664ab46d2d0000ee28c2787c3c7ff3c03ef9f6",
    "ionosphere": "bca46cb0cfd1bf9ddef6cde5ad2215d54fb0189508d0d4c4eb98e788cad69001",
}
# 2 bộ dữ liệu còn lại với mã ID tương ứng
OPENML_MULCROSS_ID = 40897
OPENML_ARRHYTHMIA_ID = 5
# Các lớp của Arrhythmia được coi là bất thường, theo Bảng 2 của bài báo
ARRHYTHMIA_ANOMALY_CLASSES = {"3", "4", "5", "7", "8", "9", "14", "15"}
# Mã SHA-256 của nội dung X, y sau xử lý, đúng với dữ liệu đã dùng để chạy các thí nghiệm
CONTENT_SHA256 = {
    "http": "948f099f1b126b74acaaab14cfce8bdbf452108aa634563b22b4fcb5970585ad",
    "forestcover": "d73ccba360f2f335a31386f7b59244ec89757eea80855e709a06920147a01bae",
    "mulcross": "5cba83b10f22fe918cb24c873418e56d42323b8ce3d9b6755047180dba067e81",
    "smtp": "ff6e362e01df518025603665f93bb15498a16dd6504f07dcb361e71adeb6e08b",
    "shuttle": "44a39e1f88085518f2484e527cc567cbcfd64e98a51a6bd2da96a94fe3d0e7a5",
    "mammography": "e8c787878b1bd9e4a5e3f8b4bfc2fa36874fb0d274ca67827839f4ec4b820788",
    "annthyroid": "556bba1a3c0ce2c1ffc39236f0122974a052cd38c063507b2a596c2146f65232",
    "satellite": "fbd11420032ca9712d9d6e04298037afdf02349cd0c01b819c8afda64de509a3",
    "pima": "d43a44b5d8a02e51ede85f1bc8cdb0fac58abee5b49bba69a87e36ca9f309385",
    "breastw": "8fc5f0cd659722d1800739e16aa2c764d79a425ae43531c76a1a807b49d19ac9",
    "arrhythmia": "3ec97ecf0b9e8e6db7efb27a897f292a59e34812f18f31e1d69c6627e84d850a",
    "ionosphere": "2b7792cd853640f264201f69cc5a0ff771c8d44da1ea1015cfbb22dd566f8ac7",
}

RAW_DIR = BENCHMARK_DIR / "raw"  # file gốc tải từ ADBench, giữ lại để khỏi tải lại
OPENML_CACHE = BENCHMARK_DIR / "openml"  # bộ nhớ đệm của OpenML

# Tạo ra một chuỗi ký tự duy nhất dài 64 ký tự đại diện cho nội dung của tệp tại đường dẫn path
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):  # đọc từng khối 1 MB
            digest.update(chunk)
    return digest.hexdigest()


# Mã SHA-256 của nội dung X, y; khác mã của file .npz, mã này không đổi giữa các lần lưu
def _content_sha256(X: np.ndarray, y: np.ndarray) -> str:
    data = np.ascontiguousarray(X, dtype=np.float64).tobytes() + np.ascontiguousarray(y, dtype=np.int8).tobytes()
    return hashlib.sha256(data).hexdigest()


# Tải tệp từ url và lưu vào destination theo cơ chế chống hỏng tệp khi mất kết nối mạng.
def _download(url: str, destination: Path) -> None:
    #tạo thư mục cha
    destination.parent.mkdir(parents=True, exist_ok=True) 
    
    # tạo đường dẫn tệp tạm (.part)
    # File được ghi vào ``<tên>.part`` trước và chỉ đổi sang tên thật khi tải xong
    partial = destination.with_suffix(destination.suffix + ".part") 

    # Đóng gói yêu cầu HTTP kèm tiêu đề User-Agent
    request = urllib.request.Request(url, headers={"User-Agent": "iforest-course-project"})
    
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out) # Ghi toàn bộ luồng dữ liệu tải về vào tệp tạm .part
    
    partial.replace(destination) # phải tải xong thì mới đổi thành tên tệp chính thức

# Lấy và tiền xử lý dữ liệu ADBENCH
def fetch_adbench(key: str) -> tuple[np.ndarray, np.ndarray, dict]:
    filename = ADBENCH_FILES[key]
    url = ADBENCH_URL.format(filename)
    raw = RAW_DIR / filename

    if not raw.exists(): # nếu tệp chưa có trong data/benchmarks/raw/ thì mới tải
        print(f"  downloading {url}")
        _download(url, raw)

    # allow_pickle=False: file tải từ Internet chỉ được đọc như mảng số
    with np.load(raw, allow_pickle=False) as data:
        X, y = data["X"], data["y"]
    return X, y, {"source": "ADBench (Classical)", "url": url, "raw_sha256": _sha256(raw)}

# Lấy qua scikit-learn, lưu tạm vào data/benchmarks/openml và tiền xử lý dữ liệu openml
def _fetch_openml(data_id: int):
    from sklearn.datasets import fetch_openml

    return fetch_openml(
        data_id=data_id,
        as_frame=False,  # trả về mảng NumPy thay vì bảng pandas
        parser="liac-arff",  # bộ đọc định dạng ARFF có sẵn trong scikit-learn
        data_home=str(OPENML_CACHE),
    )


# Tải bộ dữ liệu tổng hợp Mulcross từ openML và chuyển đổi nhãn về dạng {0, 1}
def fetch_mulcross() -> tuple[np.ndarray, np.ndarray, dict]:
    # lớp ít điểm hơn (10%) là lớp bất thường.
    bunch = _fetch_openml(OPENML_MULCROSS_ID)
    target = np.asarray(bunch.target).astype(str)
    labels, counts = np.unique(target, return_counts=True)
    anomaly_label = labels[np.argmin(counts)]  # nhãn của lớp nhỏ nhất
    y = (target == anomaly_label).astype(np.int8)
    info = {
        "source": "OpenML",
        "url": f"https://www.openml.org/d/{OPENML_MULCROSS_ID}",
        "anomaly_label": str(anomaly_label),
    }
    return np.asarray(bunch.data, dtype=np.float64), y, info


# Tải Arrhythmia từ openML, bỏ các cột có ô trống và gộp các lớp hiếm thành lớp bất thường
def fetch_arrhythmia() -> tuple[np.ndarray, np.ndarray, dict]:
    bunch = _fetch_openml(OPENML_ARRHYTHMIA_ID)
    X = np.asarray(bunch.data, dtype=np.float64)
    complete = ~np.isnan(X).any(axis=0)  # True ở những cột không có ô trống
    X = X[:, complete]  # 279 cột bỏ 5 cột có ô trống còn 274, khớp Bảng 2
    target = np.asarray(bunch.target).astype(str)
    y = np.isin(target, sorted(ARRHYTHMIA_ANOMALY_CLASSES)).astype(np.int8)
    info = {
        "source": "OpenML",
        "url": f"https://www.openml.org/d/{OPENML_ARRHYTHMIA_ID}",
        "removed_attributes_with_missing_values": int((~complete).sum()),
        "anomaly_classes": sorted(ARRHYTHMIA_ANOMALY_CLASSES, key=int),
    }
    return X, y, info


# Chọn nguồn tải cho từng bộ dữ liệu
def fetch(key: str) -> tuple[np.ndarray, np.ndarray, dict]:
    if key in ADBENCH_FILES:
        return fetch_adbench(key)
    if key == "mulcross":
        return fetch_mulcross()
    if key == "arrhythmia":
        return fetch_arrhythmia()
    raise KeyError(key)


# Tải, kiểm tra rồi lưu một bộ vào data/benchmarks/<tên>.npz; bộ đã có thì bỏ qua, trừ khi dùng --force
def prepare(key: str, force: bool, verify: bool = True) -> dict:
    target = benchmark_path(key)
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    if target.exists() and not force and key in metadata:
        print(f"[skip] {key}: {target.name} already exists")
        return metadata[key]

    print(f"[get ] {key}")
    X, y, info = fetch(key)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(np.int8).ravel()

    # kiểm tra trước khi lưu: X và y cùng số dòng, không có ô trống, nhãn chỉ gồm 0 và 1
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"{key}: inconsistent shapes X={X.shape}, y={y.shape}")
    if np.isnan(X).any():
        raise ValueError(f"{key}: X contains missing values")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{key}: labels must be 0 and 1, got {np.unique(y)}")

    # so với bản nhóm đã dùng: khác nhau nghĩa là nguồn đã đổi dữ liệu và kết quả sẽ không khớp báo cáo
    content_sha256 = _content_sha256(X, y)
    if verify:
        if key in ADBENCH_SHA256 and info.get("raw_sha256") != ADBENCH_SHA256[key]:
            raise ValueError(f"{key}: downloaded file differs from the version used in the report (use --no-verify to skip)")
        if content_sha256 != CONTENT_SHA256[key]:
            raise ValueError(f"{key}: data differ from the version used in the report (use --no-verify to skip)")

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, X=X, y=y)  # mọi bộ lưu cùng một dạng X, y dù nguồn khác nhau
    info.update(
        {
            "file": target.name,
            "n": int(X.shape[0]),
            "d": int(X.shape[1]),
            "anomalies": int(y.sum()),
            "anomaly_ratio": float(y.mean()),
            "content_sha256": content_sha256,
        }
    )
    return info


# In bảng so số điểm, số thuộc tính và tỉ lệ bất thường với Bảng 2 của bài báo
def print_summary(metadata: dict) -> None:
    header = f"{'dataset':<12} {'n (ours)':>9} {'n (paper)':>9} {'d':>4} {'d paper':>7} {'ratio':>8} {'paper':>7}"
    print("\n" + header)
    print("-" * len(header))
    for key, paper in PAPER_DATASETS.items():
        if key not in metadata:
            continue
        ours = metadata[key]
        print(
            f"{key:<12} {ours['n']:>9} {paper['n']:>9} {ours['d']:>4} {paper['d']:>7} "
            f"{ours['anomaly_ratio']:>8.2%} {paper['ratio']:>7.2%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the twelve benchmark datasets of Liu et al. (2008).")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(PAPER_DATASETS),
        default=list(PAPER_DATASETS),
        help="datasets to download (default: all twelve)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild files that already exist")
    parser.add_argument("--no-verify", action="store_true", help="skip the SHA-256 checks against the version used in the report")
    args = parser.parse_args()

    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8")) if METADATA_FILE.exists() else {}
    for key in args.datasets:
        metadata[key] = prepare(key, args.force, verify=not args.no_verify)
        # ghi sau mỗi bộ, nếu lỗi mạng giữa chừng thì các bộ đã tải vẫn được ghi nhận
        METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print_summary(metadata)


if __name__ == "__main__":
    main()
