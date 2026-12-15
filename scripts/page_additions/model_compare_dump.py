"""Run the page builder up to its figures and dump the numbers behind the model-comparison prose."""
import json
import os
import sys
from pathlib import Path

S = Path(__file__).parent
W = Path(__file__).resolve().parents[2]
os.environ["SOM_TRIGGER_OUT"] = str(W / "temp" / "model_compare_build")
(W / "temp" / "model_compare_build" / "figs").mkdir(parents=True, exist_ok=True)
src = (W / "scripts" / "build_multisource_variant.py").read_text(encoding="utf-8")
cut = src.index('draw_model_choice(FIGS / "a_selection.png"')
g = {"__name__": "__dump__", "__file__": str(W / "scripts" / "build_multisource_variant.py")}
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / "scripts"))
exec(compile(src[:cut], "build_multisource_variant.py", "exec"), g)
out = {"tail": {f"{k[0]}|{k[1]}": {str(r): round(float(v), 2) for r, v in vals.items()} for k, vals in g["tail_ratios"]().items()},
       "detection": [{k: (round(float(v), 2) if isinstance(v, float) else v) for k, v in d.items()} for d in g["rp3_detection"]()],
       "detection_gu": [{k: (round(float(v), 2) if isinstance(v, float) else v) for k, v in d.items()} for d in g["rp3_detection"]("gu")],
       "detection_deyr": [{k: (round(float(v), 2) if isinstance(v, float) else v) for k, v in d.items()} for d in g["rp3_detection"]("deyr")],
       "fc_action_spans": {k: [min(v), max(v)] for k, v in g["fc_action_spans"].items()}}
(S / "model_compare.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print("dumped", len(out["tail"]), "tail rows,", len(out["detection"]), "detection rows")
