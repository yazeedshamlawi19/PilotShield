"""Architecture and decision-flow diagrams (needs the graphviz `dot` program)."""
import os
import subprocess
from pathlib import Path

OUT = Path(os.environ.get("FIGURES_DIR", Path(__file__).resolve().parent.parent.parent / "Figures"))
HEAD = '''graph [fontname="DejaVu Sans" fontsize=11 nodesep=.3 ranksep=.42 fontcolor="#5b6b66"]
node [fontname="DejaVu Sans" fontsize=10 shape=box style="filled,rounded" fillcolor="#f4f7f6" color="#5b6b66" fontcolor="#14231f" margin="0.14,0.08"]
edge [fontname="DejaVu Sans" fontsize=9 color="#5b6b66" fontcolor="#5b6b66" arrowsize=.7]'''

ARCH = "digraph{" + HEAD + '''
rankdir=TB nodesep=.25 ranksep=.32
subgraph cluster_r{label="Isolated radio network (no Internet)" style="rounded,dashed" color="#9fb0aa" labeljust=l
 {rank=same; alice[label="Alice: patient monitor\\nECG, coding, 2-antenna OFDM"]
  eve[label="Eve: attacker\\nknows the standard, not the key" fillcolor="#f6ddd9" color="#8f1d2c"]}
 air[label="Air: radio channel\\nmultipath fading + noise, adds Eve to Alice"]
 subgraph cluster_b{label="Bob: nurse station, 4 antennas" style=rounded color="#9fb0aa" labeljust=l
  {rank=same; std[label="Standard receiver\\n(base project estimator)" fillcolor="#f7e3d7" color="#b4531a"]
   ps[label="PilotShield\\ndetect, diagnose, recover" fillcolor="#d8ece7" color="#0b6e5f" penwidth=2]}}}
key[label="Secret pilot key" shape=note style=filled fillcolor="#fdf4d8" color="#a37c10"]
con[label="Dashboard :8080"]
alice->air[label=" IQ samples"]; eve->air[label=" IQ samples"]
air->std; air->ps
key->alice[style=dashed]; key->ps[style=dashed constraint=false]
std->con; ps->con[label=" status"]
}'''

FLOW = "digraph{" + HEAD + '''
a[label="Received frame"]
b[label="Derive this frame's secret pilots\\nHMAC-SHA256(key, frame number)"]
c[label="Least-squares channel fit on the pilots,\\nmeasure the residual energy"]
d[label="Residual above\\nthe alarm limit?" shape=diamond style=filled margin="0.02,0.06"]
ok[label="No attack:\\ndecode normally" fillcolor="#d8ece7" color="#0b6e5f"]
e[label="Null-space probe: check every data element\\nfor energy the user cannot have sent"]
f[label="Where is the interference?" shape=diamond style=filled margin="0.02,0.02"]
k1[label="Public pilot tones\\njamming, spoofing\\nor nulling"]
k2[label="Some other\\ntones\\npartial-band"]
k3[label="Everywhere\\nwideband"]
k4[label="Secret pilots\\nkey leaked:\\nchange it"]
g[label="Learn the interference covariance from hit pilots,\\nre-fit the channel with whitening"]
h[label="Equalise, weight soft bits, decode,\\nexplain the alert" fillcolor="#d8ece7" color="#0b6e5f"]
a->b->c->d; d->ok[label="no"]; d->e[label="yes"]; e->f; f->{k1 k2 k3 k4}->g->h
g->e[label="repeat 3 times" style=dashed constraint=false]
}'''

if __name__ == "__main__":
    for name, src in (("architecture", ARCH), ("flowchart", FLOW)):
        for ext in ("pdf", "png"):
            subprocess.run(["dot", f"-T{ext}", "-Gdpi=200", "-o", OUT / f"{name}.{ext}"], input=src.encode(), check=True)
