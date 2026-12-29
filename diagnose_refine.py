"""Offline, read-only replay of SiteCAD Refine v2 equipment candidates.

Place this file beside refine.py. Uses recorded proposal coordinates and saved
rasters. Only writes a new JSON report, never changes source files or CAD.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import refine
from layout import read, save, overlap


def plane_stop(local):
    """Report the actual failed v2 check, without a separate copy of RANSAC."""
    low = local["low"]
    n = len(local["x"])
    if "values" not in local:
        return f"候选区域只有 {n} 个像素，至少需要 90 个"
    if "idx" not in local:
        count = int(local["near"].sum())
        return f"接近候选高度的有效像素为 {count}/{n}，至少需要 {max(75, int(np.ceil(.34*n)))} 个"
    if "coeff" not in local:
        return f"平面内点占采样点 {len(local['keep']) / len(local['idx']):.2%}，最低 50%"
    if "inside" not in local:
        slope = np.linalg.norm(local["coeff"][:2])
        return f"平面坡度 {slope:.4f}，上限 {0.17 if low else 0.34}"
    return f"平面覆盖率 {local['inside']:.2%}，最低 {0.39 if low else 0.56:.0%}"


class Probe(refine.Refiner):
    def _candidate(
        self, kind, rough, xy, params, region, retry=False, rejects=None, envelope=False, trace=None
    ):
        if rejects is None:  # extra alignment check, not a new contour
            return super()._candidate(kind, rough, xy, params, region, retry, rejects, envelope, trace)
        before = Counter(rejects)
        p, level, margin = params
        fit = (p + region[4]) * self.step + self.origin
        dims = np.asarray(refine.dimensions(fit))
        excess = np.maximum(0, np.r_[-fit.min(0), fit.max(0) - self.wh])
        wall = {k: float(d * 100) for k, d in zip(("左", "下", "右", "上"), excess) if d > 0}
        row = dict(
            search="expanded" if retry else "standard",
            source=region[5],
            envelope=envelope,
            margin_px=margin,
            level_m=level,
            xy=fit,
            size_m=dims,
            size_ratio=dims / refine.dimensions(xy),
            aspect=float(dims[0] / max(dims[1], 1e-9)),
            center_shift_m=float(np.linalg.norm(fit.mean(0) - xy.mean(0))),
            proposal_iou=float(overlap(xy, fit)),
            beyond_wall_cm=wall,
        )

        # Observe only the return of this local v2 plane function. No changes
        # to its inputs, thresholds, random state or return value.
        def observe(frame, event, val):
            if event == "return" and frame.f_code is refine._plane.__code__ and val is None:
                row["plane_stop"] = plane_stop(frame.f_locals)

        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            result = super()._candidate(
                kind, rough, xy, params, region, retry, rejects, envelope, trace
            )
        finally:
            sys.setprofile(previous)
        row["outcome"] = next(iter(Counter(rejects) - before), "通过单候选检查")
        self.candidates.append(row)
        return result

    def examine(self, kind, record, objects):
        self.candidates = []
        old = next((o for o in objects if o["code"] == record["code"]), None)
        _, log = self.fit(kind, record["raw_xy"], objects, old)
        ranked = sorted(self.candidates, key=lambda c: -c["proposal_iou"])
        print(" ", kind, log["reason"], "候选检查次数", len(ranked))
        for check in ("standard", "expanded"):
            group = [c for c in ranked if c["search"] == check]
            if not group:
                continue
            top = group[0]
            print(
                "   ",
                check,
                "重叠最大候选",
                top["outcome"],
                "长宽 %.3f × %.3f m" % tuple(top["size_m"]),
                "IoU %.3f" % top["proposal_iou"],
            )
            if top["beyond_wall_cm"]:
                print("     越界", "，".join(f"{k}侧 {d:.6g} cm" for k, d in top["beyond_wall_cm"].items()))
            for reason in dict.fromkeys(c["plane_stop"] for c in group if "plane_stop" in c):
                print("     平面检查", reason)
        return dict(log=log, candidates=ranked)


def main():
    parser = argparse.ArgumentParser(description="对已有 REVIEW 框做离线诊断，保留站点原始结果")
    parser.add_argument("--result", type=Path, required=True, help="上次 run.py 生成的单站目录")
    parser.add_argument("--codes", nargs="+", help="例如 D1 P1，默认查看全部未通过记录")
    parser.add_argument("--out", type=Path, help="报告目录，默认与站点结果文件夹同级")
    args = parser.parse_args()
    if not hasattr(refine, "RETRY"):
        parser.error("请将此脚本放在精修 v2 的 refine.py 旁边")
    src = args.result.resolve()
    work = src / "initial" / "work"
    if not work.is_dir() or not (src / "refinement.json").is_file():
        parser.error("需要含 initial/work 和 refinement.json 的原站点输出目录")
    records = read(src / "refinement.json")
    selected = {c.upper() for c in args.codes or []}
    records = [
        r for r in records if r["status"] == "fallback" and (not selected or r["code"] in selected)
    ]
    if not records:
        parser.error("没有找到匹配的 fallback 记录")
    frame_file = src / "initial" / "frame.json"
    if not frame_file.is_file():
        frame_file = src / "frame.json"
    probe = Probe(work, read(frame_file))
    rows = []
    for r in records:
        stage = r.get("stage", "")
        print(stage, r["code"], "上次记录", r["reason"])
        # Same-stage edits may affect final conflict checks, not extraction
        # of the candidates or the measured boundary and plane diagnostics.
        snapshot = (
            src / "calls" / stage / "before.json" if stage in ("03_equipment", "06_verify") else None
        )
        if snapshot is None or not snapshot.is_file():
            snapshot = src / "features.json"
        objects = read(snapshot)
        for o in objects:
            o["xy"] = np.asarray(o["xy"], float)
        row = dict(
            code=r["code"],
            stage=stage,
            original_reason=r["reason"],
            context=str(snapshot.relative_to(src)),
            original=probe.examine(r["kind"], r, objects),
        )
        if r["kind"] == "PAD":
            print("  同一原框按设备平台试算，仅用于对照，未改类别")
            row["base_comparison_only"] = probe.examine("BASE", r, objects)
        rows.append(row)
    folder = args.out or src.parent
    folder.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        prefix=src.name + "_diagnosis_", suffix=".json", dir=folder, delete=False
    ) as f:
        path = Path(f.name)
    save(path, rows)
    print("新诊断报告", path)


if __name__ == "__main__":
    main()
