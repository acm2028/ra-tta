"""Artificial input for 30_split_and_dev_data.py: python fake_worn.py FOLDER. Sixty people, of whom 30 are drawn for development. The saved windows of the other 30 are not
readable files, and their pressures in the table are not numbers: a script that opened or used them would fail."""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "scripts" / "lib"
sys.path.insert(0, str(CODE))
import exp2lib as X  # noqa: E402

D = Path(sys.argv[1])
(D / "npz").mkdir(parents=True, exist_ok=True)
(D / "ratta_work/models").mkdir(parents=True, exist_ok=True)
torch, r = X.torch, np.random.default_rng(0)
cfg = {"widths": [8, 16, 16], "kernel": 7, "dropout": 0., "latent": 16}
for s in range(3):                                                   # three networks with random weights, in the format of experiment 1
    torch.manual_seed(s)
    e, h = X.Encoder(cfg), torch.nn.Linear(16, 2)
    torch.save({"model_cfg": cfg, "state": {**{f"encoder.{k}": v for k, v in e.state_dict().items()}, **{f"head.{k}": v for k, v in h.state_dict().items()},
                                            "y_mean": torch.tensor([115., 65.]), "y_sd": torch.tensor([20., 12.])}}, D / f"ratta_work/models/vitaldb_reg_mixup_seed{s}.pt")
pids = [f"o{i:03d}" for i in range(60)]
dev = {pids[i] for i in np.random.default_rng(20261230).permutation(60)[:30]}
names = ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Standing arm down"]
rows = ["pid\tphase\tmeasurement\tdate_time\tsbp\tdbp\tduration\tpressure_quality\toptical_quality\twaveform_file_path\twaveforms_generated"]
ask = ["pid\tn_meas_inlab\tn_meas_ambulatory\taurora_size\tfitzpatrick_scale\tbp_cuff_arm\tin_feature_table\tage\theight\tweight\tgender\tself_report_htn\thigh_blood_pressure\tdiabetes\tcvd_meds"]
for p in pids:
    k, x, lev, rec, y, ph = int(r.integers(14, 36)), [], [], [], [], []
    base, day0 = r.normal(125, 12), np.datetime64("2001-01-01T10:00:00") + np.timedelta64(int(r.integers(0, 200)), "m")
    plan = [("initial", n, 3 * i) for i, n in enumerate(names) if r.random() > .05] + [("ambulatory", f"measurement {i + 1}", 60 + 35 * i + int(r.integers(0, 5))) for i in range(k)] + [("return", "Sitting arm lap", 1600)]
    rate = r.uniform(.9, 1.6)
    for q, (phase, n, at) in enumerate(plan):
        s, d, wave = base + r.normal(0, 10), .6 * base + r.normal(0, 7), r.random() > .06
        when = str(day0 + np.timedelta64(at, "m")).replace("T", " ")
        rows.append("\t".join([p, phase, n, when, f"{s:.0f}" if p in dev else "locked", f"{d:.0f}" if p in dev else "locked", "30", "0.9", "0.9", f"measurements_oscillometric/{p}/{p}.{phase}.{n}.tsv" if wave else "", str(int(wave))]))
        s, d = round(s), round(d)
        if not wave or not (60 <= s <= 220 and 30 <= d <= 130 and s - d >= 10):
            continue
        for _ in range(2):
            t = np.arange(1250) / 125
            w = np.sin(2 * np.pi * rate * t) + .4 * np.sin(4 * np.pi * rate * t + 1) + r.normal(0, .05, 1250)
            x.append(np.stack([r.normal(0, 1, 1250), (w - w.mean()) / w.std()])); lev.append(int(r.random() > .1)); rec.append(len(y))
        y.append((s, d)); ph.append(phase)
    if p in dev:
        np.savez(D / "npz" / f"{p}.npz", x=np.stack(x).astype("f2"), level=np.array(lev, "i1"), level_ppg=np.array(lev, "i1"), rec=np.array(rec, "i4"), y=np.array(y, "f4"), phase=np.array(ph, "U12"), hour=np.zeros(len(y)))
    else:
        (D / "npz" / f"{p}.npz").write_text("locked")
    told = r.choice(["norm", "managed", "unmanaged"])
    ask.append("\t".join([p, "15", str(k), "M", str(int(r.integers(1, 7))) if r.random() > .3 else "", "L", "1", f"{r.uniform(20, 75):.0f}", f"{r.uniform(60, 75):.0f}", f"{r.uniform(110, 240):.0f}", r.choice(["M", "F"]), told, str(int(told != "norm")), "0", str(int(told == "managed"))]))
(D / "measurements.tsv").write_text("\n".join(rows) + "\n")
(D / "participants.tsv").write_text("\n".join(ask) + "\n")
print("written", len(rows) - 1, "lines")
