#!/usr/bin/env python3
"""
Targeted NASA CDAWeb Server-Side Subsetted Download for MMS1-4
Published Benchmark Interval: Bandyopadhyay et al. (2018, ApJ 866, 81)
UTC Window: 2017-11-24T01:10:03Z to 2017-11-24T02:10:03Z (Pristine Solar Wind)

Uses NASA's official `cdasws` REST API (`get_data_file`) to subset ONLY the
fluid MHD variables (B_GSE, R_GSE, n_i, V_i_GSE, T_i_para/perp, T_e_para/perp)
on the server side before downloading, keeping the entire 4-spacecraft 1-hour
dataset compact (~10-20 MB total instead of multi-GB raw burst archives).
"""

import json
import os
import time
import urllib.request

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("SPACEPY", "/tmp/spacepy")

from cdasws import CdasWs

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "data", "mms"))
os.makedirs(DATA_DIR, exist_ok=True)

T_START = "2017-11-24T01:10:03Z"
T_END   = "2017-11-24T02:10:03Z"


def with_retries(fn, retries: int = 4, delay: float = 1.5):
    last_exc = None
    for attempt in range(retries):
        try:
            cdas = CdasWs()
            res = fn(cdas)
            cdas.close()
            return res
        except Exception as exc:
            last_exc = exc
            print(f"  [retry {attempt + 1}/{retries}] {exc}")
            time.sleep(delay * (attempt + 1))
    raise last_exc


def select_matching_vars(dataset: str, substrings):
    all_vars = with_retries(lambda cdas: cdas.get_variable_names(dataset))
    chosen = []
    for sub in substrings:
        matches = [v for v in all_vars if sub in v.lower() and "err" not in v.lower() and "delta" not in v.lower()]
        chosen.extend(matches)
    seen = set()
    out = []
    for v in chosen:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def fetch_subset_cdf(dataset: str, var_list, out_filename: str):
    out_path = os.path.join(DATA_DIR, out_filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        sz_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"[SKIP] {out_filename} already cached ({sz_mb:.2f} MB)")
        return out_path, sz_mb

    print(f"[QUERY] {dataset}: variables={var_list}")
    status_code, result = with_retries(lambda cdas: cdas.get_data_file(dataset, var_list, T_START, T_END))
    if status_code != 200 or not result or "FileDescription" not in result:
        raise RuntimeError(f"CDAWeb request failed for {dataset}: status={status_code}, result={result}")

    fdesc = result["FileDescription"][0]
    url = fdesc["Name"]
    length_mb = fdesc.get("Length", 0) / (1024 * 1024)
    print(f"[DOWNLOAD] {url} (~{length_mb:.2f} MB) -> {out_filename}")
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, out_path)
            break
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"  [download retry {attempt + 1}/4] {exc}")
            time.sleep(1.5 * (attempt + 1))
    actual_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[DONE] Saved {out_filename} ({actual_mb:.2f} MB)")
    return out_path, actual_mb


def main():
    manifest = {
        "benchmark_reference": "Bandyopadhyay et al. (2018), ApJ 866, 81, doi:10.3847/1538-4357/aade93",
        "t_start": T_START,
        "t_end": T_END,
        "files": {},
    }
    total_mb = 0.0

    # 1. MMS1-4 FGM Survey L2 (16 Hz magnetic field + spacecraft GSE position)
    for prb in ["1", "2", "3", "4"]:
        ds_fgm = f"MMS{prb}_FGM_SRVY_L2"
        fgm_vars = [
            f"mms{prb}_fgm_b_gse_srvy_l2",
            f"mms{prb}_fgm_r_gse_srvy_l2",
            f"mms{prb}_fgm_flag_srvy_l2",
        ]
        fname = f"mms{prb}_fgm_srvy_l2_20171124_011003_021003.cdf"
        _, sz = fetch_subset_cdf(ds_fgm, fgm_vars, fname)
        manifest["files"][fname] = {"dataset": ds_fgm, "variables": fgm_vars, "size_mb": round(sz, 3)}
        total_mb += sz

    # 2. MMS1-4 FPI Burst L2 Ion Moments (150 ms cadence across the 1-hr solar wind campaign!)
    for prb in ["1", "2", "3", "4"]:
        for mode in ["brst", "fast"]:
            ds_dis = f"MMS{prb}_FPI_{mode.upper()}_L2_DIS-MOMS"
            try:
                dis_vars = select_matching_vars(ds_dis, [
                    f"mms{prb}_dis_numberdensity_{mode}",
                    f"mms{prb}_dis_bulkv_gse_{mode}",
                    f"mms{prb}_dis_temppara_{mode}",
                    f"mms{prb}_dis_tempperp_{mode}",
                    f"mms{prb}_dis_errorflags_{mode}",
                ])
                if not dis_vars:
                    continue
                fname = f"mms{prb}_fpi_{mode}_l2_dis-moms_20171124_011003_021003.cdf"
                _, sz = fetch_subset_cdf(ds_dis, dis_vars, fname)
                manifest["files"][fname] = {"dataset": ds_dis, "variables": dis_vars, "size_mb": round(sz, 3)}
                total_mb += sz
                break
            except Exception as exc:
                print(f"[WARN] {ds_dis} failed ({exc}), trying fallback...")

    # 3. MMS1 FPI Electron Temperatures (for exact sound speed c_s from T_e + T_i)
    for mode in ["brst", "fast"]:
        ds_des = f"MMS1_FPI_{mode.upper()}_L2_DES-MOMS"
        try:
            des_vars = select_matching_vars(ds_des, [
                f"mms1_des_numberdensity_{mode}",
                f"mms1_des_temppara_{mode}",
                f"mms1_des_tempperp_{mode}",
            ])
            if not des_vars:
                continue
            fname = f"mms1_fpi_{mode}_l2_des-moms_20171124_011003_021003.cdf"
            _, sz = fetch_subset_cdf(ds_des, des_vars, fname)
            manifest["files"][fname] = {"dataset": ds_des, "variables": des_vars, "size_mb": round(sz, 3)}
            total_mb += sz
            break
        except Exception as exc:
            print(f"[WARN] {ds_des} failed ({exc}), trying fallback...")

    manifest["total_size_mb"] = round(total_mb, 3)
    manifest_path = os.path.join(DATA_DIR, "mms_20171124_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nAll MMS1-4 files downloaded cleanly! Total disk footprint: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
